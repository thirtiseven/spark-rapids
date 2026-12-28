/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.{ast, ColumnVector, DType, Scalar}
import com.nvidia.spark.rapids.Arm.{withResource, withResourceIfAllowed}
import com.nvidia.spark.rapids.GpuExpressionWithSideEffectUtils.{evalOnSelectedRows, needsGuard}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.sql.catalyst.expressions.{ComplexTypeMergingExpression, Expression, Predicate}
import org.apache.spark.sql.types.{DataType, DoubleType, FloatType}
import org.apache.spark.sql.vectorized.ColumnarBatch

object GpuNvl {
  // For non-nested types, use the fused replaceNulls kernel directly.
  // Otherwise fall back to isNotNull+ifElse (backed by copy_if_else which
  // supports nested types).
  def apply(lhs: ColumnVector, rhs: ColumnVector): ColumnVector = {
    if (lhs.getType.isNestedType) {
      withResource(lhs.isNotNull) { isLhsNotNull =>
        isLhsNotNull.ifElse(lhs, rhs)
      }
    } else {
      lhs.replaceNulls(rhs)
    }
  }

  def apply(lhs: ColumnVector, rhs: Scalar): ColumnVector = {
    if (lhs.getType.isNestedType) {
      withResource(lhs.isNotNull) { isLhsNotNull =>
        isLhsNotNull.ifElse(lhs, rhs)
      }
    } else {
      lhs.replaceNulls(rhs)
    }
  }
}

case class GpuCoalesce(children: Seq[Expression]) extends GpuExpression
    with ShimExpression with ComplexTypeMergingExpression {

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    val it = children.iterator
    var result = it.next().columnarEval(batch)
    try {
      while (it.hasNext && result.hasNull) {
        val expr = it.next()
        val fallback = if (needsGuard(expr)) {
          withResource(result.getBase.isNull)(evalOnSelectedRows(batch, _, expr))
        } else {
          expr.columnarEvalAny(batch)
        }
        val merged = withResourceIfAllowed(fallback) {
          case data: GpuColumnVector => GpuNvl(result.getBase, data.getBase)
          case scalar: GpuScalar => GpuNvl(result.getBase, scalar.getBase)
          case other => throw new IllegalStateException(s"Unexpected COALESCE input $other")
        }
        withResource(result) { _ => result = GpuColumnVector.from(merged, dataType) }
      }
      result.incRefCount()
    } finally {
      result.safeClose()
    }
  }

  // Coalesce is nullable if all of its children are nullable, or there are no children
  override def nullable: Boolean = children.forall(_.nullable)

  // Coalesce is foldable if all children are foldable.
  override def foldable: Boolean = children.forall(_.foldable)
}

/*
 * IsNull and IsNotNull should eventually become CpuUnaryExpressions, with corresponding
 * UnaryOp
 */

case class GpuIsNull(child: Expression) extends GpuUnaryExpression with Predicate {
  override def nullable: Boolean = false

  override def sql: String = s"(${child.sql} IS NULL)"

  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.isNull

  override def selfConvertsToAst: Boolean = true

  override def convertToAst(numFirstTableColumns: Int): ast.AstExpression = {
    new ast.UnaryOperation(ast.UnaryOperator.IS_NULL,
      child.asInstanceOf[GpuExpression].convertToAst(numFirstTableColumns))
  }
}

case class GpuIsNotNull(child: Expression) extends GpuUnaryExpression with Predicate {
  override def nullable: Boolean = false

  override def sql: String = s"(${child.sql} IS NOT NULL)"

  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.isNotNull

  override def selfConvertsToAst: Boolean = true

  override def convertToAst(numFirstTableColumns: Int): ast.AstExpression = {
    new ast.UnaryOperation(ast.UnaryOperator.NOT,
      new ast.UnaryOperation(ast.UnaryOperator.IS_NULL,
        child.asInstanceOf[GpuExpression].convertToAst(numFirstTableColumns)))
  }
}

case class GpuIsNan(child: Expression) extends GpuUnaryExpression with Predicate {
  override def nullable: Boolean = false

  override def sql: String = s"(${child.sql} IS NAN)"

  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.isNan
}

/*
 * Replace all `Nan`s in child to `null`s.
 * The data type of child can only be FloatType or DoubleType.
 *
 * This class is used in `GpuFloatMin`.
 */
case class GpuNansToNulls(child: Expression) extends GpuUnaryExpression{

  override def dataType: DataType = child.dataType match {
    case FloatType => FloatType
    case DoubleType => DoubleType
    case t => throw new IllegalStateException(s"child type $t is not FloatType or DoubleType")
  }

  override protected def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.nansToNulls

  override def nullable = true
}

/**
 * A GPU accelerated predicate that is evaluated to be true if there are at least `n` non-null
 * and non-NaN values.
 */
case class GpuAtLeastNNonNulls(
    n: Int,
    exprs: Seq[Expression])
  extends GpuExpression with ShimExpression
  with Predicate {
  override def nullable: Boolean = false
  override def foldable: Boolean = exprs.forall(_.foldable)
  override def toString: String = s"GpuAtLeastNNulls(n, ${children.mkString(",")})"
  override def children: Seq[Expression] = exprs
  /**
   * Returns the result of evaluating this expression on the entire
   * `ColumnarBatch`. The result of calling this may be a single [[GpuColumnVector]] or a scalar
   * value. Scalar values typically happen if they are a part of the expression
   * i.e. col("a") + 100.
   * In this case the 100 is a literal that Add would have to be able to handle.
   *
   * By convention any [[GpuColumnVector]] returned by [[columnarEval]]
   * is owned by the caller and will need to be closed by them. This can happen by putting it into
   * a `ColumnarBatch` and closing the batch or by closing the vector directly if it is a
   * temporary value.
   */
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    withResource(Scalar.fromInt(n)) { threshold =>
      var count = withResource(Scalar.fromInt(0))(ColumnVector.fromScalar(_, batch.numRows()))
      try {
        exprs.iterator.zipWithIndex.filter(_ => n > 0).foreach { case (expr, index) =>
          // No row can have reached the threshold before the first n children.
          val value = if (index >= n && needsGuard(expr)) {
            withResource(count.lessThan(threshold))(evalOnSelectedRows(batch, _, expr))
          } else {
            expr.columnarEval(batch)
          }
          val next = withResource(value) { col =>
            withResource(col.getBase.isNotNull) { valid =>
              col.dataType() match {
                case FloatType | DoubleType =>
                  withResource(col.getBase.isNotNan) { notNan =>
                    withResource(valid.and(notNan))(count.add(_, DType.INT32))
                  }
                case _ => count.add(valid, DType.INT32)
              }
            }
          }
          withResource(count) { _ => count = next }
        }
        GpuColumnVector.from(count.greaterOrEqualTo(threshold), dataType)
      } finally {
        count.safeClose()
      }
    }
  }
}

case class GpuNaNvl(left: Expression, right: Expression) extends GpuBinaryExpression {
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    if (needsGuard(right)) {
      withResource(left.columnarEval(batch)) { lhs =>
        withResource(lhs.getBase.isNan) { selected =>
          withResource(evalOnSelectedRows(batch, selected, right)) { rhs =>
            GpuColumnVector.from(doColumnar(lhs, rhs), dataType)
          }
        }
      }
    } else {
      super.columnarEval(batch)
    }
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuColumnVector): ColumnVector = {
    val lhsBase = lhs.getBase
    // By definition null is not nan
    withResource(lhsBase.isNotNan) { islhsNotNan =>
      islhsNotNan.ifElse(lhsBase, rhs.getBase)
    }
  }

  override def doColumnar(lhs: GpuScalar, rhs: GpuColumnVector): ColumnVector = {
    val isNull = !lhs.isValid
    val isNan = lhs.isNan
    if (isNull || !isNan) {
      ColumnVector.fromScalar(lhs.getBase, rhs.getRowCount.toInt)
    } else {
      rhs.getBase.incRefCount()
    }
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    val lhsBase = lhs.getBase
    // By definition null is not nan
    withResource(lhsBase.isNotNan) { islhsNotNan =>
      islhsNotNan.ifElse(lhsBase, rhs.getBase)
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }

  override def dataType: DataType = left.dataType

  // Access to AbstractDataType is not allowed, and not really needed here
//  override def inputTypes: Seq[AbstractDataType] =
//    Seq(TypeCollection(DoubleType, FloatType), TypeCollection(DoubleType, FloatType))
}
