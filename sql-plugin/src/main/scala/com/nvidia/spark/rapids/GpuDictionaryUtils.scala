/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

import java.util.concurrent.ConcurrentHashMap

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, DType, Table}
import ai.rapids.cudf.ast.AstJitProgram
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.LencNative

import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuEqualTo, GpuGreaterThanOrEqual, GpuLessThanOrEqual,
  GpuOr}
import org.apache.spark.sql.types.{IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

/**
 * Utilities for DICTIONARY32 column flow, Dictionary-Aware AST-JIT rewriting, and
 * executor-level AstJitProgram pooling across Spark tasks.
 */
object GpuDictionaryUtils {
  val DICT32_COLS_CONF = "spark.rapids.sql.dictionary32.columns"
  val DICT32_AUTO_CONF = "spark.rapids.sql.dictionary32.autoEnabled"
  val PROGRAM_POOL_CONF = "spark.rapids.sql.projectAstJit.programPoolEnabled"
  val JIT_MODE_CONF = "spark.rapids.sql.lenc.jitMode" // "on" | "off" | "auto"

  /**
   * Unified 3-mode JIT control (`on` | `off` | `auto`):
   *   - "on"   : always compile & run JIT synchronously (peak Warm throughput / cache pre-warming)
   *   - "off"  : disable runtime NVRTC JIT (keep 0-ms static optimizations: LSHF, FusedStarJoin, BF)
   *   - "auto" : cost-based admission + async background compile for borderline Cold misses
   *              (beats NoJIT on 1-shot Cold while preserving full Warm JIT hit rate!)
   */
  def jitMode(): String = {
    try {
      val sc = org.apache.spark.SparkEnv.get
      val isTest = sc != null && sc.conf.getBoolean("spark.rapids.sql.test.enabled", false)
      val defaultMode = if (isTest) "on" else "auto"
      val fromSql = SQLConf.get.getConfString(JIT_MODE_CONF, "")
      val raw = if (fromSql.nonEmpty) {
        fromSql
      } else if (sc != null) {
        sc.conf.get(JIT_MODE_CONF, defaultMode)
      } else {
        defaultMode
      }
      raw.trim.toLowerCase(java.util.Locale.ROOT) match {
        case "on" | "off" | "auto" => raw.trim.toLowerCase(java.util.Locale.ROOT)
        case _ => defaultMode
      }
    } catch {
      case _: Throwable => "auto"
    }
  }

  @volatile private var driverDict32Cols: Set[String] = Set.empty

  def configuredDict32Cols(conf: SQLConf): Set[String] = {
    val raw = conf.getConfString(DICT32_COLS_CONF, "").trim
    if (raw.nonEmpty) {
      val set = raw.split(",").map(_.trim).filter(_.nonEmpty).toSet
      driverDict32Cols = set
      set
    } else {
      driverDict32Cols
    }
  }

  def updateDriverDict32Cols(conf: SQLConf): Set[String] = {
    val raw = conf.getConfString(DICT32_COLS_CONF, "").trim
    if (raw.nonEmpty) {
      val set = raw.split(",").map(_.trim).filter(_.nonEmpty).toSet
      driverDict32Cols = set
      set
    } else if (!conf.getConfString(DICT32_AUTO_CONF, "false").toBoolean) {
      driverDict32Cols = Set.empty
      Set.empty
    } else {
      driverDict32Cols
    }
  }

  /**
   * Item 4A: Catalyst auto-selective DICTIONARY32 planner analysis.
   * Collects String attributes used in EqualTo / InSet / In predicates while excluding
   * pure HashAggregate grouping keys (preventing multi-batch groupby dictionary regressions).
   */
  def autoSelectDict32Cols(
      plan: org.apache.spark.sql.execution.SparkPlan,
      conf: SQLConf): Set[String] = {
    val raw = conf.getConfString(DICT32_COLS_CONF, "").trim
    if (raw.nonEmpty) {
      val set = raw.split(",").map(_.trim).filter(_.nonEmpty).toSet
      driverDict32Cols = set
      return set
    }
    if (!conf.getConfString(DICT32_AUTO_CONF, "false").toBoolean) {
      driverDict32Cols = Set.empty
      return Set.empty
    }
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
    import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
    import org.apache.spark.sql.execution.exchange.ShuffleExchangeLike
    import org.apache.spark.sql.types.StringType

    val predLits = mutable.HashMap.empty[String, mutable.HashSet[String]]
    val pureGroupCols = mutable.HashSet.empty[String]
    val hashKeyCols = mutable.HashSet.empty[String]
    val shuffleNonKeyGroupCols = mutable.HashSet.empty[String]
    val lencShufOn = conf.getConfString("spark.rapids.sql.lenc.shuffleEnabled", "false").toBoolean
    val jitOn = conf.getConfString("spark.rapids.sql.projectAstJitEnabled", "false").toBoolean ||
      conf.getConfString("spark.rapids.sql.lenc.fusedAggEnabled", "false").toBoolean

    def addLit(colName: String, v: Any): Unit = {
      if (v != null) {
        predLits.getOrElseUpdate(colName, mutable.HashSet.empty[String]) += v.toString
      }
    }

    def inspectExpr(e: Expression): Unit = {
      if (!jitOn) return
      e.foreach {
        case EqualTo(a: Attribute, l: Literal) if a.dataType == StringType && l.value != null =>
          addLit(a.name, l.value)
        case EqualTo(l: Literal, a: Attribute) if a.dataType == StringType && l.value != null =>
          addLit(a.name, l.value)
        case InSet(a: Attribute, hset) if a.dataType == StringType && hset.nonEmpty =>
          hset.foreach(addLit(a.name, _))
        case In(a: Attribute, list) if a.dataType == StringType && list.nonEmpty &&
            list.forall(_.isInstanceOf[Literal]) =>
          list.foreach { case l: Literal => addLit(a.name, l.value); case _ => }
        case _ =>
      }
    }

    // Track hash partitioning keys (never keep as DICTIONARY32 so hash_partition hashes UTF-8!)
    // and String columns carried as non-key shuffle payload below compact low-key Aggregates
    // (<= 2 group keys, e.g. o_orderpriority in TPC-H Q04; never wide high-card / ROLLUP aggs
    // like TPC-DS Q67 i_product_name or Q23 i_item_desc!).
    val hasExpandInPlan = plan.find(_.nodeName.contains("Expand")).isDefined
    plan.foreach {
      case shuf: ShuffleExchangeLike =>
        shuf.outputPartitioning match {
          case HashPartitioning(exprs, _) =>
            exprs.foreach(_.references.foreach { a =>
              if (a.dataType == StringType) hashKeyCols += a.name
            })
          case _ =>
        }
      case agg: BaseAggregateExec =>
        val hasShuffleBelow = agg.children.exists(_.find(_.isInstanceOf[ShuffleExchangeLike]).isDefined)
        val allowShuffleDictGroup =
          lencShufOn && hasShuffleBelow && !hasExpandInPlan && agg.groupingExpressions.length <= 2
        agg.groupingExpressions.foreach {
          case a: Attribute if a.dataType == StringType =>
            if (allowShuffleDictGroup) {
              shuffleNonKeyGroupCols += a.name
            } else {
              pureGroupCols += a.name
            }
          case _ =>
        }
        agg.aggregateExpressions.foreach(inspectExpr)
        agg.resultExpressions.foreach(inspectExpr)
      case p =>
        p.expressions.foreach(inspectExpr)
    }

    // Multi-branch predicate gate: only request Parquet DICTIONARY32 for string columns compared
    // against >= 2 distinct literals (InSet / OR / multi-branch CASE WHEN such as TPC-H Q12/Q19,
    // NF_J0048/NF_J0058, TPC-DS Q13/Q48/Q85). Avoids cudf::dictionary::unify_dictionaries overhead
    // on single-literal predicates across thousands of small Hive-partitioned Parquet files!
    val multiLitPredCols = predLits.collect { case (k, vs) if vs.size >= 2 => k }.toSet
    val chosen = ((multiLitPredCols ++ shuffleNonKeyGroupCols) -- pureGroupCols -- hashKeyCols).toSet
    driverDict32Cols = chosen
    chosen
  }

  def programPoolEnabled(): Boolean =
    SQLConf.get.getConfString(PROGRAM_POOL_CONF, "true").toBoolean

  def hasDict32(cb: ColumnarBatch): Boolean = {
    var i = 0
    val n = cb.numCols()
    while (i < n) {
      cb.column(i) match {
        case gcv: GpuColumnVector if gcv.getBase.getType == DType.DICTIONARY32 => return true
        case _ =>
      }
      i += 1
    }
    false
  }

  /**
   * If `cb` contains any DICTIONARY32 columns, decodes them into temporary STRING columns,
   * runs `f`, and closes all temporary decoded columns. Zero overhead when no DICTIONARY32 exists.
   */
  def withDecodedBatch[T](cb: ColumnarBatch)(f: ColumnarBatch => T): T = {
    if (!hasDict32(cb)) {
      f(cb)
    } else {
      val tempDecoded = mutable.ArrayBuffer.empty[GpuColumnVector]
      try {
        val cols = Array.tabulate[org.apache.spark.sql.vectorized.ColumnVector](cb.numCols()) { i =>
          cb.column(i) match {
            case gcv: GpuColumnVector if gcv.getBase.getType == DType.DICTIONARY32 =>
              val decoded = GpuColumnVector.from(LencNative.decodeDictionary(gcv.getBase), gcv.dataType())
              tempDecoded += decoded
              decoded
            case other => other
          }
        }
        f(new ColumnarBatch(cols, cb.numRows()))
      } finally {
        tempDecoded.safeClose()
      }
    }
  }

  /** Decodes any DICTIONARY32 columns into an owned ColumnarBatch and closes `cb`. */
  def decodeBatchAndClose(cb: ColumnarBatch): ColumnarBatch = {
    if (!hasDict32(cb)) {
      cb
    } else {
      Arm.withResource(cb) { b =>
        val cols: Array[org.apache.spark.sql.vectorized.ColumnVector] =
          (0 until b.numCols()).safeMap { i =>
            b.column(i) match {
              case gcv: GpuColumnVector if gcv.getBase.getType == DType.DICTIONARY32 =>
                GpuColumnVector.from(LencNative.decodeDictionary(gcv.getBase), gcv.dataType())
                  .asInstanceOf[org.apache.spark.sql.vectorized.ColumnVector]
              case gcv: GpuColumnVector =>
                gcv.incRefCount().asInstanceOf[org.apache.spark.sql.vectorized.ColumnVector]
              case other => other
            }
          }.toArray
        new ColumnarBatch(cols, b.numRows())
      }
    }
  }
}

/**
 * Thread-safe executor-level pool of compiled AstJitProgram instances keyed by
 * (canonical expressions, input schema). Eliminates per-task row_ir lowering and
 * AstJitProgram.compile overhead across tasks on warm runs.
 */
object GpuAstJitProgramPool {
  final case class SchemaCol(ordinal: Int, dtype: DType, nullable: Boolean)
  final case class PoolKey(exprs: Vector[Expression], schema: Vector[SchemaCol])

  // AstJitProgram.computeTable is read-only & thread-safe across concurrent GPU tasks as long as
  // close() is only called at JVM shutdown. Sharing a single compiled program via computeIfAbsent
  // eliminates 6-way concurrent NVRTC recompiles (e.g. TPC-DS Q66 24-branch DECIMAL Agg: 9 -> 1)!
  private val MAX_KEYS = 4096
  private val programs = new ConcurrentHashMap[PoolKey, AstJitProgram]()
  private val inFlightPrewarm = java.util.Collections.newSetFromMap(
    new ConcurrentHashMap[PoolKey, java.lang.Boolean]())
  private lazy val prewarmExec = {
    val q = new java.util.concurrent.ArrayBlockingQueue[Runnable](32)
    val tf = new java.util.concurrent.ThreadFactory {
      override def newThread(r: Runnable): Thread = {
        val t = new Thread(r, "rapids-astjit-async-prewarm")
        t.setDaemon(true)
        t
      }
    }
    new java.util.concurrent.ThreadPoolExecutor(
      1, 1, 60L, java.util.concurrent.TimeUnit.SECONDS, q, tf,
      new java.util.concurrent.ThreadPoolExecutor.DiscardPolicy())
  }

  def contains(key: PoolKey): Boolean = programs.containsKey(key)

  private def makeNonNullDummy1Row(dt: DType): Option[ColumnVector] = {
    val scalarOpt: Option[ai.rapids.cudf.Scalar] = dt.getTypeId match {
      case DType.DTypeEnum.BOOL8 => Some(ai.rapids.cudf.Scalar.fromBool(false))
      case DType.DTypeEnum.INT8 => Some(ai.rapids.cudf.Scalar.fromByte(0.toByte))
      case DType.DTypeEnum.INT16 => Some(ai.rapids.cudf.Scalar.fromShort(0.toShort))
      case DType.DTypeEnum.INT32 => Some(ai.rapids.cudf.Scalar.fromInt(0))
      case DType.DTypeEnum.INT64 => Some(ai.rapids.cudf.Scalar.fromLong(0L))
      case DType.DTypeEnum.FLOAT32 => Some(ai.rapids.cudf.Scalar.fromFloat(0.0f))
      case DType.DTypeEnum.FLOAT64 => Some(ai.rapids.cudf.Scalar.fromDouble(0.0d))
      case DType.DTypeEnum.TIMESTAMP_DAYS => Some(ai.rapids.cudf.Scalar.timestampDaysFromInt(0))
      case DType.DTypeEnum.TIMESTAMP_MICROSECONDS =>
        Some(ai.rapids.cudf.Scalar.timestampFromLong(DType.TIMESTAMP_MICROSECONDS, 0L))
      case DType.DTypeEnum.DECIMAL32 => Some(ai.rapids.cudf.Scalar.fromDecimal(dt.getScale, 0))
      case DType.DTypeEnum.DECIMAL64 => Some(ai.rapids.cudf.Scalar.fromDecimal(dt.getScale, 0L))
      case DType.DTypeEnum.DECIMAL128 =>
        Some(ai.rapids.cudf.Scalar.fromDecimal(java.math.BigDecimal.ZERO.setScale(-dt.getScale)))
      case DType.DTypeEnum.STRING => Some(ai.rapids.cudf.Scalar.fromString(""))
      case _ => None
    }
    scalarOpt.map(s => Arm.withResource(s)(ColumnVector.fromScalar(_, 1)))
  }

  /**
   * Asynchronously compiles `key` in a background daemon thread so Cold run #1 avoids blocking
   * on NVRTC while Warm run #2 hits the compiled AstJitProgram in `programs` (zero Warm loss!).
   * Uses 1-row dummy columns whose validity-vector presence matches `key.schemaCols` exactly so
   * `transform_program::run` never hits an input-nullability schema mismatch.
   */
  def prewarmAsync(
      key: PoolKey,
      allColDTypes: Array[DType],
      rewritten: Seq[GpuExpression]): Unit = {
    if (programs.size() >= MAX_KEYS || programs.containsKey(key)) return
    if (!inFlightPrewarm.add(key)) return
    val typesSnap = allColDTypes.clone()
    val nullableByOrd = key.schemaCols.map(sc => sc.ordinal -> sc.hasNulls).toMap
    prewarmExec.execute(new Runnable {
      override def run(): Unit = {
        try {
          if (!programs.containsKey(key) && programs.size() < MAX_KEYS) {
            GpuDeviceManager.getDeviceId().foreach(ai.rapids.cudf.Cuda.setDevice)
            val colsBuf = new scala.collection.mutable.ArrayBuffer[ColumnVector](typesSnap.length)
            var schemaOk = true
            try {
              var i = 0
              while (i < typesSnap.length && schemaOk) {
                val dt = typesSnap(i)
                val wantNullable = nullableByOrd.getOrElse(i, true)
                val cvOpt = if (wantNullable) {
                  Some(Arm.withResource(ai.rapids.cudf.Scalar.fromNull(dt))(
                    ColumnVector.fromScalar(_, 1)))
                } else {
                  makeNonNullDummy1Row(dt)
                }
                cvOpt match {
                  case Some(cv) => colsBuf += cv
                  case None => schemaOk = false
                }
                i += 1
              }
              if (schemaOk && key.schemaCols.forall(sc =>
                  colsBuf(sc.ordinal).hasValidityVector == sc.hasNulls)) {
                Arm.withResource(new Table(colsBuf: _*)) { dummyTbl =>
                  Arm.withResource(rewritten.safeMap(_.convertToAst(Int.MaxValue).compileJit())) { compiled =>
                    val prog = AstJitProgram.compile(dummyTbl, compiled: _*)
                    prog.noWarnLeakExpected()
                    val prev = programs.putIfAbsent(key, prog)
                    if (prev != null) prog.close()
                  }
                }
              }
            } finally {
              colsBuf.safeClose()
            }
          }
        } catch {
          case _: Throwable => // best-effort async prewarm
        } finally {
          inFlightPrewarm.remove(key)
        }
      }
    })
  }

  def clear(): Unit = {
    val it = programs.values().iterator()
    while (it.hasNext) {
      it.next().safeClose()
    }
    programs.clear()
  }

  Runtime.getRuntime.addShutdownHook(new Thread(() => clear()))

  def withProgram[T](
      key: PoolKey,
      build: => AstJitProgram)(body: AstJitProgram => T): (T, Boolean) = {
    val existing = programs.get(key)
    if (existing != null) {
      return (body(existing), true)
    }
    if (programs.size() >= MAX_KEYS) {
      val tmp = build
      try {
        return (body(tmp), false)
      } finally {
        tmp.safeClose()
      }
    }
    var builtHere = false
    val prog = programs.computeIfAbsent(key, _ => {
      builtHere = true
      val p = build
      p.noWarnLeakExpected()
      p
    })
    (body(prog), !builtHere)
  }
}

/**
 * Dictionary-Aware AST-JIT rewriting:
 * When an input column in `table` is DICTIONARY32 (from Parquet #24798 or .lenc) and every
 * reference to it in an AST-JIT expression group is a string literal comparison
 * (EqualTo / InSet / IsNull / IsNotNull), remaps dictionary indices to canonical query-literal
 * INT32 codes on GPU (<0.1ms) and rewrites the AST to compare INT32 codes in registers!
 */
object GpuDictAwareAstJit {
  final case class PreparedEval(
      rewrittenChildren: Vector[GpuExpression],
      evalTable: Table,
      tempCols: Seq[ColumnVector],
      ownsTable: Boolean) extends AutoCloseable {
    override def close(): Unit = {
      if (ownsTable) {
        evalTable.safeClose()
      }
      tempCols.safeClose()
    }
  }

  private def hasDict32Referenced(
      referencedOrdinals: Seq[Int],
      table: Table): Boolean = {
    referencedOrdinals.exists(ord => table.getColumn(ord).getType == DType.DICTIONARY32)
  }

  /**
   * Checks whether every occurrence of `ordinal` in `expr` is strictly inside supported
   * dictionary-predicate forms (EqualTo literal, InSet string literals, IsNull, IsNotNull),
   * and collects all compared String literals into `literalsOut`.
   */
  private[rapids] def collectDictPredicates(
      expr: Expression,
      ordinal: Int,
      literalsOut: mutable.HashSet[String]): Boolean = {
    expr match {
      case GpuEqualTo(ref: GpuBoundReference, GpuLiteral(s: UTF8String, StringType))
          if ref.ordinal == ordinal =>
        literalsOut += s.toString
        true
      case GpuEqualTo(GpuLiteral(s: UTF8String, StringType), ref: GpuBoundReference)
          if ref.ordinal == ordinal =>
        literalsOut += s.toString
        true
      case GpuInSet(ref: GpuBoundReference, list, _) if ref.ordinal == ordinal =>
        val ok = list.forall {
          case null => true
          case _: UTF8String => true
          case _ => false
        }
        if (ok) {
          list.foreach {
            case s: UTF8String => literalsOut += s.toString
            case _ =>
          }
        }
        ok
      case GpuIsNull(ref: GpuBoundReference) if ref.ordinal == ordinal => true
      case GpuIsNotNull(ref: GpuBoundReference) if ref.ordinal == ordinal => true
      case ref: GpuBoundReference if ref.ordinal == ordinal =>
        // Unsupported direct use of the string column (e.g. pass-through, substr, concat)
        false
      case other =>
        other.children.forall(collectDictPredicates(_, ordinal, literalsOut))
    }
  }

  private[rapids] def rewriteExprForDict(
      expr: Expression,
      ordinal: Int,
      litToId: Map[String, Int],
      totalLits: Int): Expression = {
    def makeCodeRef(ref: GpuBoundReference): GpuBoundReference =
      GpuBoundReference(ref.ordinal, IntegerType, ref.nullable)(ExprId(ref.exprId.id), ref.name)

    expr match {
      case GpuEqualTo(ref: GpuBoundReference, GpuLiteral(s: UTF8String, StringType))
          if ref.ordinal == ordinal =>
        GpuEqualTo(makeCodeRef(ref), GpuLiteral(litToId(s.toString), IntegerType))
      case GpuEqualTo(GpuLiteral(s: UTF8String, StringType), ref: GpuBoundReference)
          if ref.ordinal == ordinal =>
        GpuEqualTo(makeCodeRef(ref), GpuLiteral(litToId(s.toString), IntegerType))
      case GpuInSet(ref: GpuBoundReference, list, _) if ref.ordinal == ordinal =>
        val codeRef = makeCodeRef(ref)
        val hasNull = list.contains(null)
        val ids = list.collect { case s: UTF8String => litToId(s.toString) }.distinct.sorted
        val nonNullPred: Expression = if (ids.isEmpty) {
          GpuLiteral(false, org.apache.spark.sql.types.BooleanType)
        } else if (ids.head == 0 && ids.last == ids.length - 1) {
          // Contiguous [0..K-1]: if covering all literals [0..totalLits-1], single check `code >= 0`!
          if (ids.length == totalLits) {
            GpuGreaterThanOrEqual(codeRef, GpuLiteral(0, IntegerType))
          } else {
            org.apache.spark.sql.rapids.GpuAnd(
              GpuGreaterThanOrEqual(codeRef, GpuLiteral(0, IntegerType)),
              GpuLessThanOrEqual(codeRef, GpuLiteral(ids.last, IntegerType)))
          }
        } else {
          ids.map(id => GpuEqualTo(codeRef, GpuLiteral(id, IntegerType)): Expression)
            .reduceLeft((a, b) => GpuOr(a, b))
        }
        if (hasNull) {
          GpuOr(nonNullPred, GpuEqualTo(codeRef, GpuLiteral(null, IntegerType)))
        } else {
          nonNullPred
        }
      case GpuIsNull(ref: GpuBoundReference) if ref.ordinal == ordinal =>
        GpuIsNull(makeCodeRef(ref))
      case GpuIsNotNull(ref: GpuBoundReference) if ref.ordinal == ordinal =>
        GpuIsNotNull(makeCodeRef(ref))
      case other =>
        other.mapChildren(rewriteExprForDict(_, ordinal, litToId, totalLits))
    }
  }

  def prepare(
      expressions: Seq[GpuAstJitExpression],
      referencedOrdinals: Seq[Int],
      table: Table): PreparedEval = {
    if (!hasDict32Referenced(referencedOrdinals, table)) {
      return PreparedEval(expressions.map(_.child).toVector, table, Seq.empty, ownsTable = false)
    }

    var currentChildren = expressions.map(_.child).toVector
    val replacements = mutable.HashMap.empty[Int, ColumnVector]
    val tempCols = mutable.ArrayBuffer.empty[ColumnVector]

    try {
      referencedOrdinals.foreach { ord =>
        val col = table.getColumn(ord)
        if (col.getType == DType.DICTIONARY32) {
          val litSet = mutable.HashSet.empty[String]
          val eligible = currentChildren.forall(collectDictPredicates(_, ord, litSet)) && litSet.nonEmpty
          if (eligible) {
            val sortedLits = litSet.toArray.sorted
            val litToId = sortedLits.zipWithIndex.toMap
            currentChildren = currentChildren.map { c =>
              rewriteExprForDict(c, ord, litToId, sortedLits.length).asInstanceOf[GpuExpression]
            }
            val remapped = LencNative.remapDictionaryToCanonical(col, sortedLits)
            tempCols += remapped
            replacements(ord) = remapped
          } else {
            val decoded = LencNative.decodeDictionary(col)
            tempCols += decoded
            replacements(ord) = decoded
          }
        }
      }

      val numCols = table.getNumberOfColumns
      val tableCols = Array.tabulate[ColumnVector](numCols) { i =>
        replacements.getOrElse(i, table.getColumn(i))
      }
      val newTable = new Table(tableCols: _*)
      PreparedEval(currentChildren, newTable, tempCols.toSeq, ownsTable = true)
    } catch {
      case t: Throwable =>
        tempCols.safeClose()
        throw t
    }
  }
}
