/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids

import java.util.function.Consumer

import ai.rapids.cudf._
import com.nvidia.spark.rapids.Arm._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.CaseWhen
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.sql.catalyst.analysis.{TypeCheckResult, TypeCoercion}
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, CaseWhen => CpuCaseWhen,
  ComplexTypeMergingExpression, Expression, If => CpuIf}
import org.apache.spark.sql.rapids.{CudfBinaryComparison, GpuAbs, GpuAdd, GpuAnd, GpuBitwiseAnd,
  GpuBitwiseNot, GpuBitwiseOr, GpuBitwiseXor, GpuDivModLike, GpuEqualNullSafe, GpuMultiply, GpuNot,
  GpuOr, GpuSqrt, GpuSubtract, GpuUnaryMinus}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

object GpuExpressionWithSideEffectUtils {

  // Only speculate on a skipped row if the entire subtree is known to be safe. In
  // particular, absence of a hasSideEffects override is not proof of safety.
  def needsGuard(expr: Expression): Boolean = expr match {
    case _: AttributeReference | _: GpuBoundReference => false
    case lit: GpuLiteral => lit.hasSideEffects
    case _: GpuAlias | _: GpuIsNull | _: GpuIsNotNull | _: GpuNot | _: GpuSqrt |
         _: CudfBinaryComparison | _: GpuAnd | _: GpuOr |
         _: GpuIf | _: GpuCaseWhen | _: GpuCoalesce | _: GpuNaNvl | _: GpuAtLeastNNonNulls |
         _: GpuBitwiseAnd | _: GpuBitwiseOr | _: GpuBitwiseXor | _: GpuBitwiseNot =>
      expr.children.exists(needsGuard)
    case GpuAdd(_, _, false) | GpuSubtract(_, _, false) | GpuMultiply(_, _, false) |
         GpuUnaryMinus(_, false) | GpuAbs(_, false) =>
      expr.children.exists(needsGuard) || (expr.dataType match {
        case ByteType | ShortType | IntegerType | LongType | FloatType | DoubleType => false
        case _ => true // Interval arithmetic can throw even without ANSI.
      })
    case _ => true
  }

  // Opt in only operators that actually use Spark's left-to-right nullSafeEval contract.
  // NullIntolerant alone doesn't imply evaluation order (e.g. DivModLike, EqualNullSafe).
  def guardNullLeft(expr: GpuBinaryExpression): Boolean = expr match {
    case _: GpuEqualNullSafe => false
    case _: CudfBinaryComparison | _: GpuAdd | _: GpuSubtract | _: GpuMultiply |
         _: GpuBitwiseAnd | _: GpuBitwiseOr | _: GpuBitwiseXor =>
      // Intermediate CSE aliases can still be unresolved during scoped planning.
      needsGuard(expr.right) && (!expr.childrenResolved ||
        (expr.left.nullable && !expr.dataType.isInstanceOf[DecimalType]))
    case _ => false
  }

  // Unlike IF/CASE/COALESCE, these scopes aren't necessarily respected by Spark Project CSE.
  def implicitlyGuardedInputs(expr: Expression): Seq[Expression] = expr match {
    case d: GpuDivModLike => Seq(d.left)
    case c: GpuAtLeastNNonNulls => c.children.drop(c.n)
    case _: GpuAnd | _: GpuOr | _: GpuNaNvl => expr.children.tail
    case b: GpuBinaryExpression if guardNullLeft(b) => Seq(b.right)
    case _ => Nil
  }

  def guardsChildren(expr: Expression): Boolean = expr match {
    case _: GpuIf | _: GpuCaseWhen | _: GpuCoalesce => expr.children.tail.exists(needsGuard)
    case _ => implicitlyGuardedInputs(expr).exists(needsGuard)
  }

  /**
   * Evaluate in input order on TRUE rows only. Return a full-length column with nulls
   * everywhere else. In particular, never invoke a throwing scalar on an empty selection.
   * The caller retains both the batch and the selection.
   */
  def evalOnSelectedRows(
      batch: ColumnarBatch,
      selected: ColumnVector,
      expr: Expression): GpuColumnVector = {
    val types = GpuColumnVector.extractTypes(batch)
    withResource(GpuColumnVector.filter(batch, types, selected)) { filtered =>
      if (filtered.numRows() == 0) {
        GpuColumnVector.fromNull(batch.numRows(), expr.dataType)
      } else if (filtered.numRows() == batch.numRows()) {
        expr.columnarEval(batch)
      } else {
        withResource(expr.columnarEval(filtered)) { values =>
          GpuColumnVector.from(gather(selected, values), expr.dataType)
        }
      }
    }
  }

  /**
   * Returns true only if all rows are true. Nulls are considered false.
   */
  def isAllTrue(col: GpuColumnVector): Boolean = {
    assert(BooleanType == col.dataType())
    if (col.getRowCount == 0) {
      return true
    }
    if (col.hasNull) {
      return false
    }
    withResource(col.getBase.all()) { allTrue =>
      // Guaranteed there is at least one row and no nulls so result must be valid
      allTrue.getBoolean
    }
  }

  /**
   * Used to shortcircuit predicates and filter conditions.
   *
   * @param nullsAsFalse when true, null values are considered false.
   * @param col the input being evaluated.
   * @return boolean. When nullsAsFalse is set, it returns True if none of the rows is true;
   *         Otherwise, returns true if at least one row exists and all rows are false.   
   */
  def isAllFalse(col: GpuColumnVector, nullsAsFalse: Boolean = true): Boolean = {
    assert(BooleanType == col.dataType())
    if (nullsAsFalse) {
      if (col.getRowCount == col.numNulls()) {
        return true
      }
    } else if (col.hasNull() || col.getRowCount == 0) {
      return false
    }
    withResource(col.getBase.any()) { anyTrue =>
      // null values are considered false values in the context of nullsAsFalse true
      !anyTrue.getBoolean
    }
  }

  private def boolToInt(cv: ColumnVector): ColumnVector = {
    withResource(GpuScalar.from(1, DataTypes.IntegerType)) { one =>
      withResource(GpuScalar.from(0, DataTypes.IntegerType)) { zero =>
        cv.ifElse(one, zero)
      }
    }
  }

  /**
   * Invert boolean values and convert null values to true
   */
  def boolInverted(cv: ColumnVector): ColumnVector = {
    withResource(GpuScalar.from(true, DataTypes.BooleanType)) { t =>
      withResource(GpuScalar.from(false, DataTypes.BooleanType)) { f =>
        cv.ifElse(f, t)
      }
    }
  }

  def gather(predicate: ColumnVector, t: GpuColumnVector): ColumnVector = {
    // convert the predicate boolean column to numeric where 1 = true
    // and 0 (or null) = false and then use `scan` with `sum` to convert to
    // indices.
    //
    // For example, if the predicate evaluates to [F, null, T, F, T] then this
    // gets translated first to [0, 0, 1, 0, 1] and then the scan operation
    // will perform an exclusive sum on these values and
    // produce [0, 0, 0, 1, 1]. Combining this with the original
    // predicate boolean array results in the two T values mapping to
    // indices 0 and 1, respectively.

    val prefixSumExclusive = withResource(boolToInt(predicate)) { boolsAsInts =>
      boolsAsInts.scan(
        ScanAggregation.sum(),
        ScanType.EXCLUSIVE,
        NullPolicy.INCLUDE)
    }
    val gatherMap = withResource(prefixSumExclusive) { prefixSumExclusive =>
      // for the entries in the gather map that do not represent valid
      // values to be gathered, we change the value to -MAX_INT which
      // will be treated as null values in the gather algorithm
      withResource(Scalar.fromInt(Int.MinValue)) {
        outOfBoundsFlag => predicate.ifElse(prefixSumExclusive, outOfBoundsFlag)
      }
    }
    withResource(gatherMap) { _ =>
      withResource(new Table(t.getBase)) { tbl =>
        withResource(tbl.gather(gatherMap)) { gatherTbl =>
          gatherTbl.getColumn(0).incRefCount()
        }
      }
    }
  }

  def replaceNulls(cv: ColumnVector, bool: Boolean) : ColumnVector = {
    if (!cv.hasNulls) {
      return cv.incRefCount()
    }
    withResource(Scalar.fromBool(bool)) { booleanScalar =>
      cv.replaceNulls(booleanScalar)
    }
  }

  def shortCircuitWithBool(gpuCV: GpuColumnVector, bool: Boolean) : GpuColumnVector = {
    withResource(GpuScalar.from(bool, BooleanType)) { boolScalar =>
      GpuColumnVector.from(boolScalar, gpuCV.getRowCount.toInt, BooleanType)
    }
  }
}

trait GpuConditionalExpression extends ComplexTypeMergingExpression with GpuExpression
  with ShimExpression {

  protected def select(pred: ColumnVector, t: Any, f: Any): GpuColumnVector = {
    val result = (t, f) match {
      case (l: GpuColumnVector, r: GpuColumnVector) => pred.ifElse(l.getBase, r.getBase)
      case (l: GpuScalar, r: GpuColumnVector) => pred.ifElse(l.getBase, r.getBase)
      case (l: GpuColumnVector, r: GpuScalar) => pred.ifElse(l.getBase, r.getBase)
      case (l: GpuScalar, r: GpuScalar) => pred.ifElse(l.getBase, r.getBase)
      case _ => throw new IllegalStateException(s"Unexpected conditional inputs ($t, $f)")
    }
    GpuColumnVector.from(result, dataType)
  }

  protected def computeIfElse(
      batch: ColumnarBatch,
      predExpr: Expression,
      trueExpr: Expression,
      falseValue: Any): GpuColumnVector = {
    withResourceIfAllowed(falseValue) { falseRet =>
      withResource(predExpr.columnarEval(batch)) { pred =>
        withResourceIfAllowed(trueExpr.columnarEvalAny(batch)) { trueRet =>
          select(pred.getBase, trueRet, falseRet)
        }
      }
    }
  }
}

case class GpuIf(
    predicateExpr: Expression,
    trueExpr: Expression,
    falseExpr: Expression) extends GpuConditionalExpression {

  import GpuExpressionWithSideEffectUtils._

  @transient
  override lazy val inputTypesForMerging: Seq[DataType] = {
    Seq(trueExpr.dataType, falseExpr.dataType)
  }

  override def children: Seq[Expression] = predicateExpr :: trueExpr :: falseExpr :: Nil
  override def nullable: Boolean = trueExpr.nullable || falseExpr.nullable

  override def checkInputDataTypes(): TypeCheckResult = {
    if (predicateExpr.dataType != BooleanType) {
      TypeCheckResult.TypeCheckFailure(
        "type of predicate expression in If should be boolean, " +
          s"not ${predicateExpr.dataType.catalogString}")
    } else if (!TypeCoercion.haveSameType(inputTypesForMerging)) {
      TypeCheckResult.TypeCheckFailure(s"differing types in '$sql' " +
        s"(${trueExpr.dataType.catalogString} and ${falseExpr.dataType.catalogString}).")
    } else {
      TypeCheckResult.TypeCheckSuccess
    }
  }

  private lazy val guardTrue = needsGuard(trueExpr)
  private lazy val guardFalse = needsGuard(falseExpr)

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    withResource(predicateExpr.columnarEval(batch)) { pred =>
      // It is unlikely that pred is all true or all false, and in many cases it is as expensive
      // to calculate isAllTrue as it would be to calculate the expression so only do it when
      // it would help with side effect processing, because that is very expensive to do.
      if (batch.numRows() == 0) {
        GpuColumnVector.fromNull(0, dataType)
      } else if (guardFalse && isAllTrue(pred)) {
        trueExpr.columnarEval(batch)
      } else if (guardTrue && isAllFalse(pred)) {
        falseExpr.columnarEval(batch)
      } else {
        val t = if (guardTrue) {
          evalOnSelectedRows(batch, pred.getBase, trueExpr)
        } else {
          trueExpr.columnarEvalAny(batch)
        }
        withResourceIfAllowed(t) { trueRet =>
          val f = if (guardFalse) {
            // NULL predicates take the false branch.
            withResource(boolInverted(pred.getBase))(evalOnSelectedRows(batch, _, falseExpr))
          } else {
            falseExpr.columnarEvalAny(batch)
          }
          withResourceIfAllowed(f) { falseRet =>
            select(pred.getBase, trueRet, falseRet)
          }
        }
      }
    }
  }

  override def toString: String = s"if ($predicateExpr) $trueExpr else $falseExpr"

  override def sql: String = s"(IF(${predicateExpr.sql}, ${trueExpr.sql}, ${falseExpr.sql}))"
}


case class GpuCaseWhen(
    branches: Seq[(Expression, Expression)],
    elseValue: Option[Expression] = None,
    caseWhenFuseEnabled: Boolean = true)
    extends GpuConditionalExpression with Serializable {

  import GpuExpressionWithSideEffectUtils._

  override def children: Seq[Expression] = branches.flatMap(b => b._1 :: b._2 :: Nil) ++ elseValue

  // both then and else expressions should be considered.
  @transient
  override lazy val inputTypesForMerging: Seq[DataType] = {
    branches.map(_._2.dataType) ++ elseValue.map(_.dataType)
  }

  private lazy val guardValues = branches.exists(b => needsGuard(b._2)) ||
    elseValue.exists(needsGuard)
  private lazy val haveSideEffects = guardValues || branches.drop(1).exists(b => needsGuard(b._1))

  override protected def selfSplitRetryable: Boolean =
    !(guardValues && branches.drop(1).exists(b => !b._1.deterministic))

  override def nullable: Boolean = {
    // Result is nullable if any of the branch is nullable, or if the else value is nullable
    branches.exists(_._2.nullable) || elseValue.forall(_.nullable)
  }

  private lazy val useFusion = caseWhenFuseEnabled && branches.size > 2 &&
    isCaseWhenFusionSupportedType(inputTypesForMerging.head) &&
    (branches.map(_._2) ++ elseValue).forall(_.isInstanceOf[GpuLiteral])

  override def checkInputDataTypes(): TypeCheckResult = {
    if (TypeCoercion.haveSameType(inputTypesForMerging)) {
      // Make sure all branch conditions are boolean types.
      if (branches.forall(_._1.dataType == BooleanType)) {
        TypeCheckResult.TypeCheckSuccess
      } else {
        val index = branches.indexWhere(_._1.dataType != BooleanType)
        TypeCheckResult.TypeCheckFailure(
          s"WHEN expressions in CaseWhen should all be boolean type, " +
            s"but the ${index + 1}th when expression's type is ${branches(index)._1}")
      }
    } else {
      val branchesStr = branches.map(_._2.dataType).map(dt => s"WHEN ... THEN ${dt.catalogString}")
        .mkString(" ")
      val elseStr = elseValue.map(expr => s" ELSE ${expr.dataType.catalogString}").getOrElse("")
      TypeCheckResult.TypeCheckFailure(
        "THEN and ELSE expressions should all be same type or coercible to a common type," +
          s" got CASE $branchesStr$elseStr END")
    }
  }

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    if (haveSideEffects) {
      columnarEvalWithSideEffects(batch)
    } else {
      if (useFusion) {
        // when branches size > 2;
        // return type is supported types: Boolean/Byte/Int/String/Decimal ...
        // all the then and else expressions are Scalars.
        // Avoid to use multiple `computeIfElse`s which will create multiple temp columns

        // 1. select first true index from bool columns, if no true, index will be out of bound
        // e.g.:
        //  case when bool result column 0: true,  false, false
        //  case when bool result column 1: false, true,  false
        //  result is: [0, 1, 2]
        val whenBoolCols = branches.safeMap(_._1.columnarEval(batch).getBase).toArray
        val firstTrueIndex: ColumnVector = withResource(whenBoolCols) { _ =>
          CaseWhen.selectFirstTrueIndex(whenBoolCols)
        }

        withResource(firstTrueIndex) { _ =>
          val thenElseScalars = (branches.map(_._2) ++ elseValue).map(_.columnarEvalAny(batch)
              .asInstanceOf[GpuScalar])
          // 2. copy scalar values into an owning column so the scalars can close before gather
          val scalarCol = withResource(thenElseScalars) { _ =>
            createFromScalarList(thenElseScalars)
          }
          withResource(scalarCol) { _ =>
            val finalRet = withResource(new Table(scalarCol)) { oneColumnTable =>
              // 3. execute final select
              // default gather OutOfBoundsPolicy is nullify,
              // If index is out of bound, return null
              withResource(oneColumnTable.gather(firstTrueIndex)) { resultTable =>
                resultTable.getColumn(0).incRefCount()
              }
            }
            // return final column vector
            GpuColumnVector.from(finalRet, dataType)
          }
        }
      } else {
        // execute from tail to front recursively
        // `elseRet` will be closed in `computeIfElse`.
        val elseRet = elseValue
          .map(_.columnarEvalAny(batch))
          .getOrElse(GpuScalar(null, branches.last._2.dataType))
        val any = branches.foldRight[Any](elseRet) {
          case ((predicateExpr, trueExpr), falseRet) =>
            computeIfElse(batch, predicateExpr, trueExpr, falseRet)
        }
        GpuExpressionsUtils.resolveColumnVector(any, batch.numRows())
      }
    }
  }

  // A matching THEN can itself be null. Track matches separately from the result.
  private def columnarEvalWithSideEffects(batch: ColumnarBatch): GpuColumnVector = {
    var matched: Option[GpuColumnVector] = None
    var result: Option[GpuColumnVector] = None

    def evaluateWhen(expr: Expression): GpuColumnVector = matched match {
      case None => expr.columnarEval(batch)
      case Some(prev) =>
        withResource(boolInverted(prev.getBase)) { remaining =>
          if (needsGuard(expr)) {
            evalOnSelectedRows(batch, remaining, expr)
          } else {
            withResource(expr.columnarEval(batch)) { pred =>
              GpuColumnVector.from(remaining.and(pred.getBase), BooleanType)
            }
          }
        }
    }

    def updateValue(selected: ColumnVector, expr: Expression): Unit = {
      val guarded = needsGuard(expr)
      val value = if (guarded) {
        evalOnSelectedRows(batch, selected, expr)
      } else {
        expr.columnarEvalAny(batch)
      }
      val next = withResourceIfAllowed(value) { v =>
        result match {
          case Some(prev) => select(selected, v, prev)
          // Gather already put nulls in all unselected rows.
          case None if guarded => v.asInstanceOf[GpuColumnVector].incRefCount()
          case None => withResource(GpuScalar(null, dataType))(select(selected, v, _))
        }
      }
      // The old result must remain owned by the finally block if the merge throws (#16068).
      withResource(result) { _ => result = Some(next) }
    }

    try {
      val it = branches.iterator
      var done = batch.numRows() == 0
      while (!done && it.hasNext) {
        val (whenExpr, thenExpr) = it.next()
        withResource(evaluateWhen(whenExpr)) { selected =>
          updateValue(selected.getBase, thenExpr)
          val next = matched match {
            case None => selected.incRefCount()
            case Some(prev) =>
              GpuColumnVector.from(prev.getBase.binaryOp(BinaryOp.NULL_LOGICAL_OR,
                selected.getBase, DType.BOOL8), BooleanType)
          }
          withResource(matched) { _ => matched = Some(next) }
          done = isAllTrue(next)
        }
      }
      if (!done) {
        elseValue.foreach { expr =>
          withResource(boolInverted(matched.get.getBase))(updateValue(_, expr))
        }
      }
      result.map(_.incRefCount()).getOrElse(GpuColumnVector.fromNull(0, dataType))
    } finally {
      result.foreach(_.safeClose())
      matched.foreach(_.safeClose())
    }
  }

  override def toString: String = {
    val cases = branches.map { case (c, v) => s" WHEN $c THEN $v" }.mkString
    val elseCase = elseValue.map(" ELSE " + _).getOrElse("")
    "CASE" + cases + elseCase + " END"
  }

  override def sql: String = {
    val cases = branches.map { case (c, v) => s" WHEN ${c.sql} THEN ${v.sql}" }.mkString
    val elseCase = elseValue.map(" ELSE " + _.sql).getOrElse("")
    "CASE" + cases + elseCase + " END"
  }

  private def isCaseWhenFusionSupportedType(dataType: DataType): Boolean = {
    dataType match {
      case BooleanType => true
      case ByteType => true
      case ShortType => true
      case IntegerType => true
      case LongType => true
      case FloatType => true
      case DoubleType => true
      case StringType => true
      case _: DecimalType => true
      case _ => false
    }
  }

  /**
   * Create column vector from scalars
   *
   * @param scalars literals
   * @return column vector for the specified scalars
   */
  private def createFromScalarList(scalars: Seq[GpuScalar]): ColumnVector = {
    scalars.head.dataType match {
      case BooleanType =>
        val booleans = scalars.map(s => s.getValue.asInstanceOf[java.lang.Boolean])
        ColumnVector.fromBoxedBooleans(booleans: _*)
      case ByteType =>
        val bytes = scalars.map(s => s.getValue.asInstanceOf[java.lang.Byte])
        ColumnVector.fromBoxedBytes(bytes: _*)
      case ShortType =>
        val shorts = scalars.map(s => s.getValue.asInstanceOf[java.lang.Short])
        ColumnVector.fromBoxedShorts(shorts: _*)
      case IntegerType =>
        val ints = scalars.map(s => s.getValue.asInstanceOf[java.lang.Integer])
        ColumnVector.fromBoxedInts(ints: _*)
      case LongType =>
        val longs = scalars.map(s => s.getValue.asInstanceOf[java.lang.Long])
        ColumnVector.fromBoxedLongs(longs: _*)
      case FloatType =>
        val floats = scalars.map(s => s.getValue.asInstanceOf[java.lang.Float])
        ColumnVector.fromBoxedFloats(floats: _*)
      case DoubleType =>
        val doubles = scalars.map(s => s.getValue.asInstanceOf[java.lang.Double])
        ColumnVector.fromBoxedDoubles(doubles: _*)
      case StringType =>
        val utf8Bytes = scalars.map(s => {
          val v = s.getValue
          if (v == null) {
            null
          } else {
            v.asInstanceOf[UTF8String].getBytes
          }
        })
        ColumnVector.fromUTF8Strings(utf8Bytes: _*)
      case dt: DecimalType =>
        val decimals = scalars.map(s => {
          val v = s.getValue
          if (v == null) {
            null
          } else {
            v.asInstanceOf[Decimal].toJavaBigDecimal
          }
        })
        fromDecimals(dt, decimals: _*)
      case _ =>
        throw new UnsupportedOperationException(s"Creating column vector from a GpuScalar list" +
            s" is not supported for type ${scalars.head.dataType}.")
    }
  }

  /**
   * Create decimal column vector according to DecimalType.
   * Note: it will create 3 types of column vector according to DecimalType precision
   *  - Decimal 32 bits
   *  - Decimal 64 bits
   *  - Decimal 128 bits
   *    E.g.: If the max of values are decimal 32 bits, but DecimalType is 128 bits,
   *    then return a Decimal 128 bits column vector
   */
  private def fromDecimals(dt: DecimalType, values: java.math.BigDecimal*): ColumnVector = {
    val hcv = HostColumnVector.build(
      DecimalUtil.createCudfDecimal(dt),
      values.length,
      new Consumer[HostColumnVector.Builder]() {
        override def accept(b: HostColumnVector.Builder): Unit = {
          b.appendBoxed(values: _*)
        }
      }
    )
    withResource(hcv) { _ =>
      hcv.copyToDevice()
    }
  }
}

case class GpuCaseWhenMeta(
    caseWhen: CpuCaseWhen,
    override val conf: RapidsConf,
    parentMeta: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends ExprMeta[CpuCaseWhen](caseWhen, conf, parentMeta, rule) {

  override def convertToGpuImpl(): GpuExpression = {
    val branches = childExprs.grouped(2).flatMap {
      case Seq(condition, value) => Some((condition.convertToGpu(), value.convertToGpu()))
      case Seq(_) => None
    }.toArray.toSeq // force materialization to make the sequence serializable
    val elseValue = if (childExprs.size % 2 != 0) {
      Some(childExprs.last.convertToGpu())
    } else {
      None
    }
    GpuCaseWhen(branches, elseValue, conf.caseWhenFuseEnabled)
  }
}

case class GpuIfMeta(
    ifExpr: CpuIf,
    override val conf: RapidsConf,
    parentMeta: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends ExprMeta[CpuIf](ifExpr, conf, parentMeta, rule) {

  override def convertToGpuImpl(): GpuExpression = {
    val Seq(predicate, trueExpr, falseExpr) = childExprs.map(_.convertToGpu())
    GpuIf(predicate, trueExpr, falseExpr)
  }
}
