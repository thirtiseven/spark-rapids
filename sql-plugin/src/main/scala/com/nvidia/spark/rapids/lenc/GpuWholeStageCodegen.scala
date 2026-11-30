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

package com.nvidia.spark.rapids.lenc

import java.util.concurrent.ConcurrentHashMap

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, ColumnView, DeviceMemoryBuffer, DType, HostMemoryBuffer, OutOfBoundsPolicy, Scalar, Table => CudfTable}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.{VortexNative, WholeStageNative}

import org.apache.spark.TaskContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, ExprId, Expression, Literal, NamedExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
import org.apache.spark.sql.catalyst.plans.{Inner, JoinType, LeftAnti, LeftSemi}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.datasources.FilePartition
import org.apache.spark.sql.execution.rapids.shims.FilePartitionShims
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuContains, GpuEqualTo, GpuFileSourceScanExec, GpuStartsWith, GpuSubstring}
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExecBase, GpuBroadcastHelper, GpuShuffleExchangeExecBase}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Whole-Stage GPU Codegen physical-plan planner backed by `StageIR` (Produce/Consume pipeline IR)
 * and libcudf's `cudf::whole_stage` execution engine (pluggable Raw/Vortex/CONSTANT/LSHF Sources,
 * L2 LUT/Hash multi-way Broadcast/Shuffled probes, Expand(ROLLUP), native GPU Open-Addressing
 * Hash-Agg Sink, MaterializeSink, and ShufflePartitionSink).
 */
object GpuWholeStageCodegenRewrite {

  import StageIR._

  private val MAX_DIMS = 6
  private val MAX_FACT_COLS = 24
  private val MAX_DIM_COLS = 24
  private val MAX_GROUP_KEYS = 12
  private val MAX_AGGS = 32
  private val MAX_EXPAND_BRANCHES = 16

  private def isJoinKeyType(dt: DataType): Boolean = dt match {
    case IntegerType | LongType | DateType => true
    case _ => false
  }

  private def isFixedGroupKeyType(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType | DateType => true
    case d: DecimalType if d.precision <= 18 => true
    case _ => false
  }

  private def isPartitionConstType(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType | DateType => true
    case _ => false
  }

  private def isCodegenLeafType(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType |
         FloatType | DoubleType | DateType => true
    case d: DecimalType if d.precision <= 18 => true
    case _ => false
  }

  private def isShuffleOutputNode(p: SparkPlan): Boolean = p match {
    case _: GpuShuffleExchangeExecBase |
         _: org.apache.spark.sql.rapids.execution.GpuCustomShuffleReaderExec |
         _: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec => true
    case _ => false
  }

  private def peelCoalesce(p: SparkPlan): SparkPlan = p match {
    // Never peel GpuCoalesceBatches sitting directly above a GPU Shuffle (required to decompress
    // GpuCompressedColumnVector batches under UCX / GPU Shuffle!)
    case c: GpuCoalesceBatches if !isShuffleOutputNode(c.child) => peelCoalesce(c.child)
    case other => other
  }

  private def unwrapJit(e: Expression): Expression = e.transformDown {
    case j: GpuAstJitExpression => j.child
  }

  private def extractProjectMap(projectList: Seq[NamedExpression]): Map[ExprId, Expression] = {
    projectList.collect {
      case a: GpuAlias => a.exprId -> unwrapJit(a.child)
      case a: Alias => a.exprId -> unwrapJit(a.child)
    }.toMap
  }

  private def isPassThroughProject(projectList: Seq[NamedExpression]): Option[Map[ExprId, Attribute]] = {
    val m = mutable.HashMap.empty[ExprId, Attribute]
    projectList.foreach {
      case a: Attribute => m.put(a.exprId, a)
      case a: Alias =>
        a.child match {
          case attr: Attribute => m.put(a.exprId, attr)
          case _ => return None
        }
      case g: GpuAlias =>
        g.child match {
          case attr: Attribute => m.put(g.exprId, attr)
          case _ => return None
        }
      case _ => return None
    }
    Some(m.toMap)
  }

  private def toStageJoinMode(jt: JoinType): Option[StageJoinMode] = jt match {
    case Inner => Some(JoinInner)
    case LeftSemi => Some(JoinLeftSemi)
    case LeftAnti => Some(JoinLeftAnti)
    case _ => None
  }

  def apply(plan: SparkPlan): SparkPlan = {
    if (!SQLConf.get.getConfString(GpuLencFusedAgg.FUSED_AGG_CONF, "false").toBoolean ||
        GpuDictionaryUtils.jitMode() == "off") {
      return plan
    }
    // Pass 1: Fuse full StarJoin -> Agg pipelines FIRST so lower GpuProjectExec nodes don't
    // steal the star-join chain away from GpuWholeStageStarJoinAggExec!
    val afterAgg = plan.transformUp {
      case agg: GpuHashAggregateExec =>
        tryFuseWholeStageAgg(agg).getOrElse(agg)
    }
    // Pass 2: Fuse remaining No-Agg StarJoin+Project, ShuffledJoin+Filter/Project, and Shuffle pipelines!
    afterAgg.transformUp {
      case p: GpuProjectExec =>
        tryFuseStarJoinProjectMaterialize(p)
          .orElse(tryFuseShuffledJoinMaterialize(p))
          .getOrElse(p)
      case f: GpuFilterExec =>
        tryFuseShuffledJoinMaterialize(f).getOrElse(f)
      case shuf: GpuShuffleExchangeExecBase =>
        tryFuseWholeStageShuffle(shuf).getOrElse(shuf)
    }
  }

  /**
   * Checks if `plan` is a V1 GpuFileSourceScanExec backed by GpuReadVortexFileFormat whose
   * compressed segments (FSST / FastLanes BitPacked+FoR / ALP / Dict) + optional scalar Hive
   * partition CONSTANT columns can stream directly into libcudf cudf::whole_stage!
   */
  private[lenc] def isDirectCompressedVortexScan(plan: SparkPlan): Boolean = plan match {
    case fsse: GpuFileSourceScanExec =>
      fsse.relation.fileFormat.isInstanceOf[com.nvidia.spark.rapids.vortex.GpuReadVortexFileFormat] &&
        !fsse.bucketedScan &&
        fsse.relation.partitionSchema.fields.forall(f => isPartitionConstType(f.dataType)) &&
        !fsse.partitionFilters.exists(_.find(_.isInstanceOf[org.apache.spark.sql.catalyst.expressions.PlanExpression[_]]).isDefined)
    case _ => false
  }

  private def hasStringPredicate(e: Expression): Boolean = {
    e.find {
      case _: GpuContains | _: GpuStartsWith => true
      case GpuEqualTo(l, r) if l.dataType == StringType && r.dataType == StringType => true
      case _ => false
    }.isDefined
  }

  /** Unwinds a star-join + optional filter/project chain into clean StageIR operators! */
  private def isTinyPlanForJit(plan: SparkPlan, minBytes: Long): Boolean = {
    try {
      plan match {
        case fsse: GpuFileSourceScanExec =>
          val sz = fsse.relation.location.sizeInBytes
          sz > 0L && sz < minBytes
        case _ => false
      }
    } catch {
      case _: Throwable => false
    }
  }

  /**
   * Unified tiered JIT PTX acquisition for StageIR on the Spark Driver:
   * - jitMode="off"  -> None (skip StageIR)
   * - jitMode="on"   -> synchronous Driver PTX compile (cached in WholeStageNative)
   * - jitMode="auto" -> O(1) cache lookup: HIT returns PTX immediately (0 ms Warm compile),
   *                     MISS triggers background Driver prewarm and returns None so Cold run #1
   *                     pays 0 ms NVRTC stall while Warm run #2 hits full fused StageIR!
   */
  private def resolveStagePtx(
      cudaBody: String,
      kernelName: String,
      preambleFlags: Int): Option[Array[Byte]] = {
    val mode = com.nvidia.spark.rapids.GpuDictionaryUtils.jitMode()
    if (mode == "off") {
      None
    } else if (mode == "auto") {
      val cached = WholeStageNative.getCachedPtx(cudaBody, kernelName, preambleFlags)
      if (cached != null) {
        Some(cached)
      } else {
        WholeStageNative.prewarmPtxAsync(cudaBody, kernelName, preambleFlags)
        None
      }
    } else {
      Option(WholeStageNative.tryCompileToPtxCpuOnly(cudaBody, kernelName, preambleFlags))
    }
  }

  private def tryFuseWholeStageAgg(agg: GpuHashAggregateExec): Option[SparkPlan] = {
    if (agg.aggregateExpressions.isEmpty ||
        !agg.aggregateExpressions.forall(_.mode == Partial) ||
        agg.aggregateExpressions.exists(_.isDistinct) ||
        agg.groupingExpressions.length > MAX_GROUP_KEYS) {
      return None
    }
    if (agg.groupingExpressions.exists(g => !isFixedGroupKeyType(g.dataType) && g.dataType != StringType)) {
      return None
    }

    var cur = peelCoalesce(agg.child)
    var topProjMap = Map.empty[ExprId, Expression]
    cur match {
      case p: GpuProjectExec =>
        topProjMap = extractProjectMap(p.projectList)
        cur = peelCoalesce(p.child)
      case _ =>
    }
    var expandOpt: Option[GpuExpandExec] = None
    var preExpandProjMap = Map.empty[ExprId, Expression]
    cur match {
      case ex: GpuExpandExec
          if ex.projections.length >= 2 && ex.projections.length <= MAX_EXPAND_BRANCHES &&
             ex.output.length <= MAX_FACT_COLS =>
        expandOpt = Some(ex)
        cur = peelCoalesce(ex.child)
        cur match {
          case p: GpuProjectExec =>
            preExpandProjMap = extractProjectMap(p.projectList)
            cur = peelCoalesce(p.child)
          case _ =>
        }
      case _ =>
    }
    var postFilterOpt: Option[Expression] = None
    cur match {
      case f: GpuFilterExec if expandOpt.isEmpty =>
        postFilterOpt = Some(GpuLencFusedAgg.inlineProjectMap(unwrapJit(f.condition), topProjMap))
        cur = peelCoalesce(f.child)
      case f: GpuFilterExec =>
        postFilterOpt = Some(unwrapJit(f.condition))
        cur = peelCoalesce(f.child)
      case _ =>
    }

    val joins = mutable.ArrayBuffer.empty[GpuBroadcastHashJoinExecBase]
    val midAliasMaps = mutable.ArrayBuffer.empty[Map[ExprId, Attribute]]
    var keep = true
    while (keep && joins.length < MAX_DIMS) {
      cur match {
        case bhj: GpuBroadcastHashJoinExecBase
            if toStageJoinMode(bhj.joinType).isDefined &&
               bhj.buildSide == GpuBuildRight &&
               bhj.condition.isEmpty &&
               bhj.leftKeys.length == 1 &&
               bhj.rightKeys.length == 1 &&
               isJoinKeyType(bhj.leftKeys.head.dataType) &&
               bhj.leftKeys.head.dataType == bhj.rightKeys.head.dataType &&
               bhj.leftKeys.head.isInstanceOf[Attribute] &&
               bhj.rightKeys.head.isInstanceOf[Attribute] &&
               GpuFusedStarJoinRewrite.resolveBroadcastExchange(bhj.right).isDefined =>
          joins += bhj
          cur = peelCoalesce(bhj.left)
        case p: GpuProjectExec if joins.nonEmpty =>
          isPassThroughProject(p.projectList) match {
            case Some(am) =>
              midAliasMaps += am
              cur = peelCoalesce(p.child)
            case None => keep = false
          }
        case _ => keep = false
      }
    }

    var factFilterOpt: Option[Expression] = None
    cur match {
      case f: GpuFilterExec =>
        factFilterOpt = Some(unwrapJit(f.condition))
        cur = peelCoalesce(f.child)
      case _ =>
    }
    val factPlan = cur

    val directVortex = isDirectCompressedVortexScan(factPlan)
    val maxGkAllowed = if (expandOpt.isDefined) MAX_GROUP_KEYS else 4
    if (joins.isEmpty) {
      if (agg.groupingExpressions.nonEmpty) return None
      val anyStrPred = factFilterOpt.exists(hasStringPredicate) || postFilterOpt.exists(hasStringPredicate) ||
        agg.aggregateExpressions.exists(hasStringPredicate) ||
        topProjMap.values.exists(hasStringPredicate)
      if (!directVortex && !anyStrPred) return None
    } else if (joins.length < 2 || agg.groupingExpressions.length > maxGkAllowed) {
      return None
    }

    def resolveAttr(a: Attribute): Attribute = {
      var curA = a
      var changed = true
      var guard = 0
      while (changed && guard < 16) {
        changed = false
        guard += 1
        midAliasMaps.foreach { m =>
          m.get(curA.exprId).foreach { nextA =>
            if (nextA.exprId != curA.exprId) { curA = nextA; changed = true }
          }
        }
      }
      curA
    }

    def rewriteAliases(e: Expression): Expression = e.transformUp {
      case a: Attribute => resolveAttr(a)
    }

    val orderedJoins = joins.reverse.toArray
    val k = orderedJoins.length
    val dimPlans = orderedJoins.map(_.right)

    val factIdToOrd = factPlan.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap
    val dimIdToLoc = mutable.HashMap.empty[ExprId, (Int, Int)]
    dimPlans.zipWithIndex.foreach { case (dp, dIdx) =>
      dp.output.zipWithIndex.foreach { case (a, ord) => dimIdToLoc.put(a.exprId, (dIdx, ord)) }
    }

    val probeKeySrcTbl = new Array[Int](k)
    val probeKeySrcOrd = new Array[Int](k)
    val dimKeyOrds = new Array[Int](k)
    for (d <- 0 until k) {
      val lk = resolveAttr(orderedJoins(d).leftKeys.head.asInstanceOf[Attribute])
      val rk = orderedJoins(d).rightKeys.head.asInstanceOf[Attribute]
      factIdToOrd.get(lk.exprId) match {
        case Some(ord) =>
          probeKeySrcTbl(d) = -1
          probeKeySrcOrd(d) = ord
        case None =>
          dimIdToLoc.get(lk.exprId) match {
            case Some((prevD, ord)) if prevD < d =>
              probeKeySrcTbl(d) = prevD
              probeKeySrcOrd(d) = ord
            case _ => return None
          }
      }
      val dOrd = dimPlans(d).output.indexWhere(_.exprId == rk.exprId)
      if (dOrd < 0) return None
      dimKeyOrds(d) = dOrd
    }

    val (rawTerms, outBufToTerm, outBufModes) =
      GpuLencFusedAgg.extractAggTermsAndBufferMap(agg.aggregateExpressions, topProjMap, allowDec128 = true).getOrElse(return None)
    if (rawTerms.isEmpty || rawTerms.length > MAX_AGGS) return None

    val groupExprs = agg.groupingExpressions.map(g => rewriteAliases(GpuLencFusedAgg.inlineProjectMap(g, topProjMap)))
    val factAttrIds = factIdToOrd.keySet
    // P2-B: Allow fixed-width numeric/date fact-table group keys (e.g. ss_customer_sk, ss_item_sk,
    // ss_store_sk, l_orderkey) since whole_stage_jit.cu handles high-card hash-table overflow via
    // automatic flushed_tables + row_progress rehash up to 8M slots (zero OOM, 100% exact!).
    val hasFactGroupKey = groupExprs.exists(ge => ge.references.exists(a => factAttrIds.contains(a.exprId)))
    if (hasFactGroupKey && groupExprs.exists(_.dataType == StringType)) {
      return None
    }

    // If GpuExpandExec is present, map any StringType expand output column whose non-null branch
    // expressions all reference the same broadcast-dim String attribute to its dict-encoded slot!
    val expandOutDimStr = mutable.HashMap.empty[ExprId, (Int, Int, Int, Int)] // expandOutExprId -> (dIdx, ord, ss0, ssl)
    val expandCleanBranches: Option[(Seq[Attribute], Seq[DataType], Seq[Seq[Expression]])] = expandOpt.map { ex =>
      val cleanProjs = ex.projections.map(_.map(e => rewriteAliases(GpuLencFusedAgg.inlineProjectMap(unwrapJit(e), preExpandProjMap))))
      val outNativeTypes = new Array[DataType](ex.output.length)
      for (j <- ex.output.indices) {
        val oa = ex.output(j)
        if (oa.dataType == StringType) {
          var foundRef: Option[(Int, Int, Int, Int)] = None
          var allMatch = true
          cleanProjs.foreach { br =>
            br(j) match {
              case GpuLiteral(null, _) | Literal(null, _) =>
              case a: Attribute =>
                dimIdToLoc.get(a.exprId) match {
                  case Some((dIdx, ord)) =>
                    val ref = (dIdx, ord, 0, -1)
                    if (foundRef.isEmpty) foundRef = Some(ref)
                    else if (!foundRef.contains(ref)) allMatch = false
                  case None => allMatch = false
                }
              case _ => allMatch = false
            }
          }
          if (!allMatch || foundRef.isEmpty) return None
          expandOutDimStr.put(oa.exprId, foundRef.get)
          outNativeTypes(j) = IntegerType
        } else if (isCodegenLeafType(oa.dataType)) {
          outNativeTypes(j) = oa.dataType
        } else {
          return None
        }
      }
      // Also guard: Expand group keys cannot pull in fact-table high-card keys!
      ex.output.zipWithIndex.foreach { case (oa, j) =>
        if (groupExprs.exists(_.references.exists(_.exprId == oa.exprId))) {
          if (cleanProjs.exists(br => br(j).references.exists(a => factAttrIds.contains(a.exprId)))) {
            return None
          }
        }
      }
      (ex.output, outNativeTypes.toSeq, cleanProjs)
    }

    // Identify Broadcast-Dim String / Substring(String, pos, len) group keys (both direct & via Expand!)
    val groupKeyIsDimStr = new Array[Boolean](groupExprs.length)
    val groupKeyDimStrRef = new Array[(Int, Int, Int, Int)](groupExprs.length)
    val nativeKeyTypes = new Array[DataType](groupExprs.length)
    for (gi <- groupExprs.indices) {
      val ge = groupExprs(gi)
      if (ge.dataType == StringType) {
        ge match {
          case a: Attribute =>
            expandOutDimStr.get(a.exprId).orElse(dimIdToLoc.get(a.exprId).map { case (d, o) => (d, o, 0, -1) }) match {
              case Some(ref) =>
                groupKeyIsDimStr(gi) = true
                groupKeyDimStrRef(gi) = ref
                nativeKeyTypes(gi) = IntegerType
              case None => return None
            }
          case GpuSubstring(a: Attribute, GpuLiteral(posObj, IntegerType), GpuLiteral(lenObj, IntegerType))
              if posObj != null && lenObj != null =>
            val pos1 = posObj.asInstanceOf[Int]
            val slen = lenObj.asInstanceOf[Int]
            if (pos1 < 1 || slen < 0) return None
            dimIdToLoc.get(a.exprId) match {
              case Some((dIdx, ord)) =>
                groupKeyIsDimStr(gi) = true
                groupKeyDimStrRef(gi) = (dIdx, ord, pos1 - 1, slen)
                nativeKeyTypes(gi) = IntegerType
              case None => return None
            }
          case _ => return None
        }
      } else {
        nativeKeyTypes(gi) = ge.dataType
      }
    }

    val factSlotMap = mutable.LinkedHashMap.empty[Int, Int]
    val dimSlotMap = mutable.LinkedHashMap.empty[(Int, Int, Boolean, Int, Int), Int]
    def allocFactSlot(ord: Int): Int = factSlotMap.getOrElseUpdate(ord, factSlotMap.size)
    def allocDimSlot(dIdx: Int, ord: Int, isStrDict: Boolean, ss0: Int = 0, ssl: Int = -1): Int =
      dimSlotMap.getOrElseUpdate((dIdx, ord, isStrDict, ss0, ssl), dimSlotMap.size)

    for (d <- 0 until k) {
      if (probeKeySrcTbl(d) == -1) allocFactSlot(probeKeySrcOrd(d))
      else allocDimSlot(probeKeySrcTbl(d), probeKeySrcOrd(d), isStrDict = false)
    }

    val expandOutIds: Set[ExprId] = expandOpt.map(_.output.map(_.exprId).toSet).getOrElse(Set.empty)
    val dimStrOrigAttrSet: Map[ExprId, (Int, Int, Int, Int)] = expandOutDimStr.values.map { case ref @ (dIdx, ord, _, _) =>
      dimPlans(dIdx).output(ord).exprId -> ref
    }.toMap

    def collectExprCols(e: Expression, allowDim: Boolean, allowExpandOut: Boolean = false): Boolean = {
      var ok = true
      e.foreach {
        case a: Attribute =>
          if (allowExpandOut && expandOutIds.contains(a.exprId)) {
            // Produced by ExpandOp as RegVal
          } else {
            val ra = resolveAttr(a)
            factIdToOrd.get(ra.exprId) match {
              case Some(ord) =>
                if (!isCodegenLeafType(ra.dataType) && ra.dataType != StringType) ok = false
                else allocFactSlot(ord)
              case None if allowDim =>
                dimStrOrigAttrSet.get(ra.exprId) match {
                  case Some((dIdx, ord, ss0, ssl)) =>
                    allocDimSlot(dIdx, ord, isStrDict = true, ss0, ssl)
                  case None =>
                    dimIdToLoc.get(ra.exprId) match {
                      case Some((dIdx, ord)) =>
                        if (!isCodegenLeafType(ra.dataType) && ra.dataType != StringType) ok = false
                        else allocDimSlot(dIdx, ord, isStrDict = false)
                      case None => ok = false
                    }
                }
              case None => ok = false
            }
          }
        case _ =>
      }
      ok
    }

    val factFilterClean = factFilterOpt.map(rewriteAliases)
    val postFilterClean = postFilterOpt.map(rewriteAliases)
    val cleanTerms = rawTerms.map(t => t.copy(inputExpr = t.inputExpr.map(rewriteAliases)))

    if (factFilterClean.exists(e => !collectExprCols(e, allowDim = false))) return None
    if (postFilterClean.exists(e => !collectExprCols(e, allowDim = true))) return None
    expandCleanBranches.foreach { case (_, _, branches) =>
      branches.foreach { br =>
        br.foreach { be =>
          if (!collectExprCols(be, allowDim = true)) return None
        }
      }
    }
    groupExprs.zipWithIndex.foreach { case (ge, gi) =>
      if (groupKeyIsDimStr(gi)) {
        val (dIdx, ord, ss0, ssl) = groupKeyDimStrRef(gi)
        allocDimSlot(dIdx, ord, isStrDict = true, ss0, ssl)
      } else if (!collectExprCols(ge, allowDim = true, allowExpandOut = expandOpt.isDefined)) {
        return None
      }
    }
    cleanTerms.foreach { t =>
      if (t.inputExpr.exists(e => !collectExprCols(e, allowDim = true, allowExpandOut = expandOpt.isDefined))) return None
    }
    if (factSlotMap.size > MAX_FACT_COLS || dimSlotMap.size > MAX_DIM_COLS) return None

    // Build initial VarEnv (fact columns) + clean Produce/Consume StageOp chain!
    val initialEnv: VarEnv = factSlotMap.map { case (ord, slot) =>
      val attr = factPlan.output(ord)
      attr.exprId -> FactCol(slot, attr.dataType)
    }.toMap

    val ops = mutable.ArrayBuffer.empty[StageOp]
    factFilterClean.foreach(fe => ops += FilterOp(fe))
    for (d <- 0 until k) {
      val keyAttr = resolveAttr(orderedJoins(d).leftKeys.head.asInstanceOf[Attribute])
      val jMode = toStageJoinMode(orderedJoins(d).joinType).get
      val dBindings = if (jMode == JoinInner) {
        dimSlotMap.collect {
          case ((dIdx, ord, isStr, _, _), slot) if dIdx == d =>
            val a = dimPlans(d).output(ord)
            val bindDt = if (isStr) IntegerType else a.dataType
            (a.exprId, slot, bindDt)
        }.toSeq
      } else Seq.empty
      ops += HashProbeOp(d, keyAttr, dBindings, jMode)
    }
    postFilterClean.foreach(pe => ops += FilterOp(pe))
    expandCleanBranches.foreach { case (outAttrs, outNativeTypes, branches) =>
      ops += ExpandOp(outAttrs, outNativeTypes, branches)
    }

    val gkDimStrSlot = Array.tabulate(groupExprs.length) { gi =>
      if (groupKeyIsDimStr(gi)) {
        val (dIdx, ord, ss0, ssl) = groupKeyDimStrRef(gi)
        dimSlotMap((dIdx, ord, true, ss0, ssl))
      } else -1
    }
    val gkDimIdx = Array.tabulate(groupExprs.length) { gi =>
      if (groupKeyIsDimStr(gi)) groupKeyDimStrRef(gi)._1 else -1
    }

    val directVortexScan = isDirectCompressedVortexScan(factPlan)
    val jitMode = GpuDictionaryUtils.jitMode()
    // "on" uses 16 MiB gate for max Warm coverage; "auto" uses 256 MiB (non-Vortex) / 64 MiB (Vortex)
    val minStageBytes = if (jitMode == "on") {
      16L * 1024L * 1024L
    } else if (directVortexScan) {
      64L * 1024L * 1024L
    } else {
      256L * 1024L * 1024L
    }
    if (isTinyPlanForJit(factPlan, minStageBytes)) {
      return None
    }
    var extraPFlags = 0
    if (directVortexScan) extraPFlags |= WholeStageNative.PREAMBLE_VORTEX_BP
    if (factPlan.isInstanceOf[GpuShuffleCoalesceExec]) extraPFlags |= WholeStageNative.PREAMBLE_FOR256

    // Activate Step 2 Block Shared-Mem 256-slot hot-key cache on Expand(ROLLUP) & 1-agg grouped stages!
    val enableSmemCache = groupExprs.nonEmpty && cleanTerms.length == 1
    // Skip multi-agg Expand(ROLLUP/CUBE) stages without SMEM hot-key caching (e.g. TPC-DS Q27
    // 4-avg ROLLUP) where un-cached global atomics on hot (NULL, NULL) keys contend heavily on SF3000.
    val hasExpandOp = ops.exists(_.isInstanceOf[ExpandOp])
    if (hasExpandOp && !enableSmemCache) {
      return None
    }
    val aggSink = HashAggSink(groupExprs, gkDimStrSlot, gkDimIdx, cleanTerms, useSmemHotCache = enableSmemCache)
    val (cudaBody, kernelName, constBits, preambleFlags) =
      StageCompiler.compileAgg(initialEnv, ops.toSeq, aggSink, extraPFlags).getOrElse(return None)
    val precompiledPtx = resolveStagePtx(cudaBody, kernelName, preambleFlags).getOrElse(return None)

    val outAttrs = agg.output
    val outTypes = outAttrs.map(_.dataType).toArray
    val dimSpecs = dimSlotMap.keys.toArray

    val dimIsAnti = orderedJoins.map(_.joinType == LeftAnti)

    Some(GpuWholeStageStarJoinAggExec(
      output = outAttrs,
      factPlan = factPlan,
      dimPlans = dimPlans.toSeq,
      factOrds = factSlotMap.keys.toArray,
      dimKeyOrds = dimKeyOrds,
      dimIsAnti = dimIsAnti,
      dimColTableIdx = dimSpecs.map(_._1),
      dimColOrd = dimSpecs.map(_._2),
      dimColIsStrDict = dimSpecs.map(_._3),
      dimColSubstrStart0 = dimSpecs.map(_._4),
      dimColSubstrLen = dimSpecs.map(_._5),
      nativeKeyTypes = nativeKeyTypes,
      groupKeyDimStrSlotIdx = gkDimStrSlot,
      aggKinds = cleanTerms.map(_.kind).toArray,
      outBufToTerm = outBufToTerm,
      outBufModes = outBufModes,
      outTypes = outTypes,
      cudaBody = cudaBody,
      kernelName = kernelName,
      constBits = constBits,
      preambleFlags = preambleFlags,
      precompiledPtx = precompiledPtx))
  }

  /**
   * Opt-in Fused Stage -> Spark Murmur3 HashPartition Scatter compiled via `StageIR`.
   */
  private def tryFuseWholeStageShuffle(shuf: GpuShuffleExchangeExecBase): Option[SparkPlan] = {
    if (!SQLConf.get.getConfString("spark.rapids.sql.lenc.fusedShuffleWriteEnabled", "false").toBoolean) {
      return None
    }
    val hp = shuf.outputPartitioning match {
      case h: GpuHashPartitioningBase if h.numPartitions > 1 && h.children.nonEmpty &&
          h.children.length <= 4 &&
          h.children.forall(e => e.isInstanceOf[Attribute] && isJoinKeyType(e.dataType)) => h
      case _ => return None
    }
    if (shuf.output.isEmpty || shuf.output.length > MAX_FACT_COLS ||
        !shuf.output.forall(a => isCodegenLeafType(a.dataType))) {
      return None
    }
    if (shuf.child.isInstanceOf[GpuWholeStageFusedPartitionExec]) return None

    var cur = peelCoalesce(shuf.child)
    var topProjMap = Map.empty[ExprId, Expression]
    cur match {
      case p: GpuProjectExec =>
        topProjMap = extractProjectMap(p.projectList)
        cur = peelCoalesce(p.child)
      case _ =>
    }
    var factFilterOpt: Option[Expression] = None
    cur match {
      case f: GpuFilterExec =>
        factFilterOpt = Some(unwrapJit(f.condition))
        cur = peelCoalesce(f.child)
      case _ =>
    }
    // Keep K == 0 only so AQE dynamic broadcast-join optimization is never disturbed!
    if (factFilterOpt.isEmpty) return None
    val factPlan = cur
    val factIdToOrd = factPlan.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap
    val factSlotMap = mutable.LinkedHashMap.empty[Int, Int]
    def allocFact(ord: Int): Int = factSlotMap.getOrElseUpdate(ord, factSlotMap.size)

    val outExprs = shuf.output.map(a => GpuLencFusedAgg.inlineProjectMap(a, topProjMap))
    val partExprs = hp.children.map(e => GpuLencFusedAgg.inlineProjectMap(e, topProjMap))

    def collectCols(e: Expression): Boolean = {
      var ok = true
      e.foreach {
        case a: Attribute =>
          factIdToOrd.get(a.exprId) match {
            case Some(ord) if isCodegenLeafType(a.dataType) || a.dataType == StringType => allocFact(ord)
            case _ => ok = false
          }
        case _ =>
      }
      ok
    }
    if (!collectCols(factFilterOpt.get)) return None
    if (outExprs.exists(e => !collectCols(e))) return None
    if (partExprs.exists(e => !collectCols(e))) return None
    if (factSlotMap.size > MAX_FACT_COLS) return None

    val initialEnv: VarEnv = factSlotMap.map { case (ord, slot) =>
      val a = factPlan.output(ord)
      a.exprId -> FactCol(slot, a.dataType)
    }.toMap
    val ops = Seq(FilterOp(factFilterOpt.get))
    val (countBody, scatterBody, constBits, preambleFlags) = StageCompiler.compileTwoPass(
      initialEnv, ops, Some(partExprs), outExprs).getOrElse(return None)
    val countPtxOpt = resolveStagePtx(countBody, "ws_part_count", preambleFlags)
    val scatterPtxOpt = resolveStagePtx(scatterBody, "ws_part_scatter", preambleFlags)
    if (countPtxOpt.isEmpty || scatterPtxOpt.isEmpty) {
      return None
    }
    val countPtx = countPtxOpt.get
    val scatterPtx = scatterPtxOpt.get

    val fusedChild = GpuWholeStageFusedPartitionExec(
      output = shuf.output,
      factPlan = factPlan,
      dimPlans = Seq.empty,
      factOrds = factSlotMap.keys.toArray,
      dimKeyOrds = Array.empty,
      dimColTableIdx = Array.empty,
      dimColOrd = Array.empty,
      outTypes = shuf.output.map(_.dataType).toArray,
      numPartitions = hp.numPartitions,
      countCudaBody = countBody,
      scatterCudaBody = scatterBody,
      constBits = constBits,
      preambleFlags = preambleFlags,
      countPtx = countPtx,
      scatterPtx = scatterPtx)

    Some(shuf.withNewChildren(Seq(fusedChild)))
  }

  /**
   * P2-C: Fuses No-Agg `GpuProjectExec -> k >= 1 GpuBroadcastHashJoinExec(Inner|LeftSemi|LeftAnti, BuildRight)
   * -> optional GpuFilterExec -> factPlan` into ONE StageIR two-pass MaterializeSink kernel
   * (`GpuWholeStageStarJoinMaterializeExec`), covering Q4/Q11/Q23/Q78/Q93/Q50/Q14/Q64 & TPC-H Q03..Q21!
   */
  private def tryFuseStarJoinProjectMaterialize(top: GpuProjectExec): Option[SparkPlan] = {
    if (top.output.isEmpty || top.output.length > MAX_FACT_COLS ||
        !top.output.forall(a => isCodegenLeafType(a.dataType))) {
      return None
    }
    val topProjMap = extractProjectMap(top.projectList)

    var cur = peelCoalesce(top.child)
    val joins = mutable.ArrayBuffer.empty[GpuBroadcastHashJoinExecBase]
    val projMaps = mutable.ArrayBuffer.empty[Map[ExprId, Attribute]]

    var keepWalking = true
    while (keepWalking && joins.length < MAX_DIMS) {
      cur match {
        case bhj: GpuBroadcastHashJoinExecBase
            if bhj.buildSide == GpuBuildRight &&
              toStageJoinMode(bhj.joinType).isDefined &&
              bhj.condition.isEmpty &&
              bhj.leftKeys.length == 1 && bhj.rightKeys.length == 1 &&
              isJoinKeyType(bhj.leftKeys.head.dataType) &&
              bhj.leftKeys.head.dataType == bhj.rightKeys.head.dataType &&
              bhj.leftKeys.head.isInstanceOf[Attribute] &&
              bhj.rightKeys.head.isInstanceOf[Attribute] &&
              GpuFusedStarJoinRewrite.resolveBroadcastExchange(bhj.right).isDefined =>
          joins += bhj
          cur = peelCoalesce(bhj.left)
        case p: GpuProjectExec if joins.nonEmpty =>
          isPassThroughProject(p.projectList) match {
            case Some(pm) =>
              projMaps += pm
              cur = peelCoalesce(p.child)
            case None => keepWalking = false
          }
        case _ => keepWalking = false
      }
    }
    val k = joins.length
    if (k == 0) return None

    var factFilterOpt: Option[Expression] = None
    cur match {
      case f: GpuFilterExec =>
        factFilterOpt = Some(unwrapJit(f.condition))
        cur = peelCoalesce(f.child)
      case _ =>
    }
    // Fix Regression #3: Only use 2-pass StageIR_Mat when a genuinely selective (non-IsNotNull!)
    // fact Filter is present (eliminates rows before scatter so 2-pass wins; skips Q75 etc.!).
    def isNonTrivialGpuFilter(e: Expression): Boolean = e match {
      case _: GpuIsNotNull | _: org.apache.spark.sql.catalyst.expressions.IsNotNull => false
      case org.apache.spark.sql.rapids.GpuAnd(l, r) => isNonTrivialGpuFilter(l) || isNonTrivialGpuFilter(r)
      case _ => true
    }
    if (!factFilterOpt.exists(isNonTrivialGpuFilter)) return None
    val factPlan = cur
    if (isTinyPlanForJit(factPlan, 64L * 1024L * 1024L)) return None

    def rewriteAliases(e: Expression): Expression = {
      var res = e
      projMaps.foreach { pm =>
        res = res.transformDown {
          case a: Attribute if pm.contains(a.exprId) => pm(a.exprId)
        }
      }
      res
    }

    val orderedJoins = joins.reverse.toArray
    val dimPlans = orderedJoins.map(_.right)
    val factIdToOrd = factPlan.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap
    val dimIdToLoc = mutable.HashMap.empty[ExprId, (Int, Int)]
    for (d <- 0 until k) {
      if (orderedJoins(d).joinType == Inner) {
        dimPlans(d).output.zipWithIndex.foreach { case (a, ord) =>
          dimIdToLoc.put(a.exprId, (d, ord))
        }
      }
    }

    val probeKeySrcTbl = new Array[Int](k)
    val probeKeySrcOrd = new Array[Int](k)
    val dimKeyOrds = new Array[Int](k)
    for (d <- 0 until k) {
      val bhj = orderedJoins(d)
      val lk = rewriteAliases(bhj.leftKeys.head).asInstanceOf[Attribute]
      factIdToOrd.get(lk.exprId) match {
        case Some(ord) =>
          probeKeySrcTbl(d) = -1; probeKeySrcOrd(d) = ord
        case None =>
          dimIdToLoc.get(lk.exprId) match {
            case Some((prevD, ord)) if prevD < d =>
              probeKeySrcTbl(d) = prevD; probeKeySrcOrd(d) = ord
            case _ => return None
          }
      }
      val rk = bhj.rightKeys.head.asInstanceOf[Attribute]
      val dOrd = dimPlans(d).output.indexWhere(_.exprId == rk.exprId)
      if (dOrd < 0) return None
      dimKeyOrds(d) = dOrd
    }

    val factSlotMap = mutable.LinkedHashMap.empty[Int, Int]
    val dimSlotMap = mutable.LinkedHashMap.empty[(Int, Int), Int]
    def allocFact(ord: Int): Int = factSlotMap.getOrElseUpdate(ord, factSlotMap.size)
    def allocDim(dIdx: Int, ord: Int): Int = dimSlotMap.getOrElseUpdate((dIdx, ord), dimSlotMap.size)
    for (d <- 0 until k) {
      if (probeKeySrcTbl(d) == -1) allocFact(probeKeySrcOrd(d))
      else allocDim(probeKeySrcTbl(d), probeKeySrcOrd(d))
    }

    val outExprs = top.output.map(a => rewriteAliases(GpuLencFusedAgg.inlineProjectMap(a, topProjMap)))
    val cleanFactFilter = factFilterOpt.map(rewriteAliases)

    def collectCols(e: Expression): Boolean = {
      var ok = true
      e.foreach {
        case a: Attribute =>
          factIdToOrd.get(a.exprId) match {
            case Some(ord) if isCodegenLeafType(a.dataType) || a.dataType == StringType => allocFact(ord)
            case Some(_) => ok = false
            case None =>
              dimIdToLoc.get(a.exprId) match {
                case Some((dIdx, ord)) if isCodegenLeafType(a.dataType) => allocDim(dIdx, ord)
                case _ => ok = false
              }
          }
        case _ =>
      }
      ok
    }
    if (cleanFactFilter.exists(e => !collectCols(e))) return None
    if (outExprs.exists(e => !collectCols(e))) return None
    if (factSlotMap.size > MAX_FACT_COLS || dimSlotMap.size > MAX_DIM_COLS) return None

    val initialEnv: VarEnv = factSlotMap.map { case (ord, slot) =>
      val a = factPlan.output(ord)
      a.exprId -> FactCol(slot, a.dataType)
    }.toMap

    val ops = mutable.ArrayBuffer.empty[StageOp]
    cleanFactFilter.foreach(fe => ops += FilterOp(fe))
    for (d <- 0 until k) {
      val jMode = toStageJoinMode(orderedJoins(d).joinType).get
      val keyAttr = if (probeKeySrcTbl(d) == -1) factPlan.output(probeKeySrcOrd(d))
                    else dimPlans(probeKeySrcTbl(d)).output(probeKeySrcOrd(d))
      val dBindings = if (jMode == JoinInner) {
        dimSlotMap.collect {
          case ((dIdx, ord), slot) if dIdx == d =>
            val a = dimPlans(d).output(ord)
            (a.exprId, slot, a.dataType)
        }.toSeq
      } else Seq.empty
      ops += HashProbeOp(d, keyAttr, dBindings, jMode)
    }

    val (countBody, scatterBody, constBits, preambleFlags) = StageCompiler.compileTwoPass(
      initialEnv, ops.toSeq, None, outExprs).getOrElse(return None)
    val countPtxOpt = resolveStagePtx(countBody, "ws_part_count", preambleFlags)
    val scatterPtxOpt = resolveStagePtx(scatterBody, "ws_part_scatter", preambleFlags)
    if (countPtxOpt.isEmpty || scatterPtxOpt.isEmpty) {
      return None
    }
    val countPtx = countPtxOpt.get
    val scatterPtx = scatterPtxOpt.get
    val dimSpecs = dimSlotMap.keys.toArray

    Some(GpuWholeStageStarJoinMaterializeExec(
      output = top.output,
      factPlan = factPlan,
      dimPlans = dimPlans.toSeq,
      factOrds = factSlotMap.keys.toSeq,
      dimKeyOrds = dimKeyOrds.toSeq,
      dimIsAnti = orderedJoins.map(_.joinType == LeftAnti).toSeq,
      dimColTableIdx = dimSpecs.map(_._1).toSeq,
      dimColOrd = dimSpecs.map(_._2).toSeq,
      outTypes = top.output.map(_.dataType),
      countBody = countBody,
      scatterBody = scatterBody,
      constBits = constBits.toSeq,
      preambleFlags = preambleFlags,
      countPtx = countPtx,
      scatterPtx = scatterPtx))
  }

  /**
   * Stage 3: Fuses (optional GpuProjectExec -> optional GpuFilterExec ->
   * GpuShuffledHashJoinExec | GpuShuffledSymmetricHashJoinExec [Inner|LeftSemi|LeftAnti])
   * into ONE single-pass StageIR MaterializeSink kernel (`GpuWholeStageShuffledJoinExec`),
   * eliminating intermediate join gather_map, cudf::gather wide-table write, and Filter/Project HBM!
   */
  private def tryFuseShuffledJoinMaterialize(top: SparkPlan): Option[SparkPlan] = {
    if (top.output.isEmpty || top.output.length > MAX_FACT_COLS ||
        !top.output.forall(a => isCodegenLeafType(a.dataType))) {
      return None
    }
    var cur = top
    var topProjMap = Map.empty[ExprId, Expression]
    var hadPostOp = false
    cur match {
      case p: GpuProjectExec =>
        topProjMap = extractProjectMap(p.projectList)
        cur = peelCoalesce(p.child)
        hadPostOp = true
      case _ =>
    }
    var postFilterOpt: Option[Expression] = None
    cur match {
      case f: GpuFilterExec =>
        postFilterOpt = Some(GpuLencFusedAgg.inlineProjectMap(unwrapJit(f.condition), topProjMap))
        cur = peelCoalesce(f.child)
        hadPostOp = true
      case _ =>
    }
    if (!hadPostOp) return None

    // Match GpuShuffledHashJoinExec (BuildRight, where Spark already selected the small build side;
    // LeftSemi/LeftAnti never have 1:N blowup, and Inner requires a selective postFilter so 2-pass
    // materialize beats cudf::gather; skip GpuShuffledSymmetricHashJoinExec which handles large-to-large
    // many-to-many joins like Q95 self-join with dynamic smaller-side selection!).
    val shjInfoOpt: Option[(SparkPlan, SparkPlan, Attribute, Attribute, JoinType, Partitioning)] = cur match {
      case shj: GpuShuffledHashJoinExec
          if !shj.isSkewJoin &&
             shj.buildSide == GpuBuildRight &&
             (shj.joinType == LeftSemi || shj.joinType == LeftAnti ||
               (shj.joinType == Inner && postFilterOpt.isDefined)) &&
             shj.condition.isEmpty &&
             shj.leftKeys.length == 1 && shj.rightKeys.length == 1 &&
             isJoinKeyType(shj.leftKeys.head.dataType) &&
             shj.leftKeys.head.dataType == shj.rightKeys.head.dataType &&
             shj.leftKeys.head.isInstanceOf[Attribute] &&
             shj.rightKeys.head.isInstanceOf[Attribute] =>
        Some((shj.left, shj.right, shj.leftKeys.head.asInstanceOf[Attribute],
          shj.rightKeys.head.asInstanceOf[Attribute], shj.joinType, shj.outputPartitioning))

      case _ => None
    }
    if (shjInfoOpt.isEmpty) return None
    val (leftPlan, rightPlan, leftKey, rightKey, joinType, joinPart) = shjInfoOpt.get
    val jMode = toStageJoinMode(joinType).get

    val leftIdToOrd = leftPlan.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap
    val rightIdToOrd = rightPlan.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap
    val leftKeyOrd = leftIdToOrd.getOrElse(leftKey.exprId, return None)
    val rightKeyOrd = rightIdToOrd.getOrElse(rightKey.exprId, return None)

    val leftSlotMap = mutable.LinkedHashMap.empty[Int, Int]
    val rightSlotMap = mutable.LinkedHashMap.empty[Int, Int]
    def allocLeft(ord: Int): Int = leftSlotMap.getOrElseUpdate(ord, leftSlotMap.size)
    def allocRight(ord: Int): Int = rightSlotMap.getOrElseUpdate(ord, rightSlotMap.size)
    allocLeft(leftKeyOrd)

    val outExprs = top.output.map(a => GpuLencFusedAgg.inlineProjectMap(a, topProjMap))
    def collectCols(e: Expression): Boolean = {
      var ok = true
      e.foreach {
        case a: Attribute =>
          leftIdToOrd.get(a.exprId) match {
            case Some(ord) if isCodegenLeafType(a.dataType) || a.dataType == StringType => allocLeft(ord)
            case Some(_) => ok = false
            case None if jMode == JoinInner =>
              rightIdToOrd.get(a.exprId) match {
                case Some(ord) if isCodegenLeafType(a.dataType) || a.dataType == StringType => allocRight(ord)
                case _ => ok = false
              }
            case None => ok = false
          }
        case _ =>
      }
      ok
    }
    if (postFilterOpt.exists(e => !collectCols(e))) return None
    if (outExprs.exists(e => !collectCols(e))) return None
    if (leftSlotMap.size > MAX_FACT_COLS || rightSlotMap.size > MAX_DIM_COLS) return None

    val initialEnv: VarEnv = leftSlotMap.map { case (ord, slot) =>
      val a = leftPlan.output(ord)
      a.exprId -> FactCol(slot, a.dataType)
    }.toMap
    val rightBindings = if (jMode == JoinInner) {
      rightSlotMap.map { case (ord, slot) =>
        val a = rightPlan.output(ord)
        (a.exprId, slot, a.dataType)
      }.toSeq
    } else Seq.empty

    val ops = mutable.ArrayBuffer[StageOp](HashProbeOp(0, leftKey, rightBindings, jMode))
    postFilterOpt.foreach(pe => ops += FilterOp(pe))

    val (countBody, scatterBody, constBits, preambleFlags) = StageCompiler.compileTwoPass(
      initialEnv, ops.toSeq, partExprsOpt = None, outExprs).getOrElse(return None)

    def isRawShuffleOutput(p: SparkPlan): Boolean = p match {
      case _: GpuShuffleExchangeExecBase => true
      case _: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec => true
      case _: org.apache.spark.sql.execution.adaptive.AQEShuffleReadExec => true
      case _: org.apache.spark.sql.rapids.execution.GpuCustomShuffleReaderExec => true
      case _ => false
    }
    // Preserve RAPIDS pipelined shuffle-join streaming and AQE dynamic broadcast conversion
    // when either side is a raw serialized shuffle output.
    if (isRawShuffleOutput(leftPlan) || isRawShuffleOutput(rightPlan)) {
      return None
    }
    val countPtxOpt = resolveStagePtx(countBody, "ws_part_count", preambleFlags)
    val scatterPtxOpt = resolveStagePtx(scatterBody, "ws_part_scatter", preambleFlags)
    if (countPtxOpt.isEmpty || scatterPtxOpt.isEmpty) {
      return None
    }
    val countPtx = countPtxOpt.get
    val scatterPtx = scatterPtxOpt.get

    Some(GpuWholeStageShuffledJoinExec(
      output = top.output,
      left = leftPlan,
      right = rightPlan,
      leftOrds = leftSlotMap.keys.toArray,
      rightKeyOrd = rightKeyOrd,
      rightPayloadOrds = rightSlotMap.keys.toArray,
      isAnti = joinType == LeftAnti,
      outTypes = top.output.map(_.dataType).toArray,
      preservedPartitioning = joinPart,
      countCudaBody = countBody,
      scatterCudaBody = scatterBody,
      constBits = constBits,
      preambleFlags = preambleFlags,
      countPtx = countPtx,
      scatterPtx = scatterPtx))
  }
}

private object WholeStageProgramPool {
  private val cache = new ConcurrentHashMap[String, WholeStageNative.Program]()

  def getProgram(
      cudaBody: String,
      kernelName: String,
      preambleFlags: Int = WholeStageNative.PREAMBLE_ALL,
      precompiledPtx: Array[Byte] = null): WholeStageNative.Program = {
    val key = preambleFlags.toString + ":" + kernelName + ":" + cudaBody
    var p = cache.get(key)
    if (p == null) {
      val created = if (precompiledPtx != null && precompiledPtx.nonEmpty) {
        WholeStageNative.loadProgramFromPtx(precompiledPtx, kernelName)
      } else {
        WholeStageNative.compileProgram(cudaBody, kernelName, preambleFlags)
      }
      val existing = cache.putIfAbsent(key, created)
      if (existing != null) {
        created.close()
        p = existing
      } else {
        p = created
      }
    }
    p
  }
}

/**
 * Serializable per-task compressed Vortex file split specification including optional
 * zero-HBM Hive partition CONSTANT column values (`source_kind::CONSTANT`).
 */
final case class CompressedVortexSplitSpec(
    paths: Array[String],
    partConstVals: Array[Long],
    partConstNulls: Array[Byte])

/**
 * Whole-Stage GPU Star-Join + Native Open-Addressing Hash-Agg Exec backed by libcudf
 * `cudf::whole_stage` and compiled via `StageIR`. Supports both standard columnar inputs
 * and direct zero-HBM compressed Vortex (non-partitioned & Hive-partitioned!) streaming.
 */
case class GpuWholeStageStarJoinAggExec(
    output: Seq[Attribute],
    factPlan: SparkPlan,
    dimPlans: Seq[SparkPlan],
    factOrds: Array[Int],
    dimKeyOrds: Array[Int],
    dimIsAnti: Array[Boolean],
    dimColTableIdx: Array[Int],
    dimColOrd: Array[Int],
    dimColIsStrDict: Array[Boolean],
    dimColSubstrStart0: Array[Int],
    dimColSubstrLen: Array[Int],
    nativeKeyTypes: Array[DataType],
    groupKeyDimStrSlotIdx: Array[Int],
    aggKinds: Array[Byte],
    outBufToTerm: Array[Int],
    outBufModes: Array[Byte],
    outTypes: Array[DataType],
    cudaBody: String,
    kernelName: String,
    constBits: Array[Long] = Array.empty,
    preambleFlags: Int = WholeStageNative.PREAMBLE_ALL,
    precompiledPtx: Array[Byte] = null) extends SparkPlan with GpuExec {

  override def children: Seq[SparkPlan] = factPlan +: dimPlans

  override protected def withNewChildrenInternal(newChildren: IndexedSeq[SparkPlan]): SparkPlan =
    copy(factPlan = newChildren.head, dimPlans = newChildren.tail)

  override def supportsColumnar: Boolean = true

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("GpuWholeStageStarJoinAggExec executes columnar on GPU only")

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_OP_TIME_LEGACY)
  )

  private def gatherDictStrings(keysCv: ColumnVector, codesCv: ColumnView): ColumnVector = {
    val nKeys = keysCv.getRowCount.toInt
    val gatherMap = withResource(Scalar.fromInt(nKeys)) { oob =>
      if (codesCv.getType == DType.INT32) {
        codesCv.replaceNulls(oob)
      } else {
        withResource(codesCv.castTo(DType.INT32)) { c32 =>
          c32.replaceNulls(oob)
        }
      }
    }
    withResource(gatherMap) { gm =>
      withResource(new CudfTable(keysCv)) { keyTbl =>
        withResource(keyTbl.gather(gm, OutOfBoundsPolicy.NULLIFY)) { gathered =>
          gathered.getColumn(0).incRefCount()
        }
      }
    }
  }

  private def buildBatchFromWholeStageTable(
      rawTbl: CudfTable,
      dimStrDictKeys: Array[ColumnVector],
      numKeys: Int,
      gkDimStrSlots: Array[Int],
      obm: Array[Int],
      obModes: Array[Byte],
      oTypes: Array[DataType]): ColumnarBatch = {
    val totalOut = numKeys + obm.length
    val cols = (0 until totalOut).safeMap { i =>
      if (i < numKeys && gkDimStrSlots(i) >= 0) {
        val keysCv = dimStrDictKeys(gkDimStrSlots(i))
        val codeCv = rawTbl.getColumn(i)
        GpuColumnVector.from(gatherDictStrings(keysCv, codeCv), StringType)
      } else {
        GenericReduceBatchBuilder.projectSingleColumn(rawTbl, i, numKeys, obm, obModes, oTypes)
      }
    }.toArray
    new ColumnarBatch(cols.asInstanceOf[Array[org.apache.spark.sql.vectorized.ColumnVector]], rawTbl.getRowCount.toInt)
  }

  private def extractScalarPartValue(row: InternalRow, ord: Int, dt: DataType): (Long, Byte) = {
    if (row.isNullAt(ord)) (0L, 1.toByte)
    else dt match {
      case BooleanType => (if (row.getBoolean(ord)) 1L else 0L, 0.toByte)
      case ByteType => (row.getByte(ord).toLong, 0.toByte)
      case ShortType => (row.getShort(ord).toLong, 0.toByte)
      case IntegerType | DateType => (row.getInt(ord).toLong, 0.toByte)
      case LongType => (row.getLong(ord), 0.toByte)
      case _ => (0L, 1.toByte)
    }
  }

  private def elemWidthOf(dt: DataType): Int = dt match {
    case BooleanType | ByteType => 1
    case ShortType => 2
    case IntegerType | DateType => 4
    case LongType => 8
    case _ => 4
  }

  private def buildCompressedVortexPlan(
      fsse: GpuFileSourceScanExec,
      fOrds: Array[Int]): Option[(Array[CompressedVortexSplitSpec], Array[String], Array[Int], Array[Int], Array[Int])] = {
    val partSchema = fsse.relation.partitionSchema
    val partNameToIdx = partSchema.fields.zipWithIndex.map { case (f, i) => f.name -> i }.toMap

    val fileColNamesBuf = mutable.ArrayBuffer.empty[String]
    val fileColSlotsBuf = mutable.ArrayBuffer.empty[Int]
    val partConstSlotsBuf = mutable.ArrayBuffer.empty[Int]
    val partConstWidthsBuf = mutable.ArrayBuffer.empty[Int]
    val partOrdInRowBuf = mutable.ArrayBuffer.empty[(Int, DataType)]

    fOrds.zipWithIndex.foreach { case (ord, slotIdx) =>
      val attr = fsse.output(ord)
      partNameToIdx.get(attr.name) match {
        case Some(pIdx) =>
          partConstSlotsBuf += slotIdx
          partConstWidthsBuf += elemWidthOf(attr.dataType)
          partOrdInRowBuf += ((pIdx, attr.dataType))
        case None =>
          fileColNamesBuf += attr.name
          fileColSlotsBuf += slotIdx
      }
    }
    // Need at least 1 Vortex file column so Vortex yields exact batch row counts
    if (fileColNamesBuf.isEmpty) return None

    val nPart = partOrdInRowBuf.length
    val splits = fsse.inputRDD.partitions.collect {
      case fp: FilePartition =>
        val pfs = FilePartitionShims.getFiles(fp)
        val paths = new Array[String](pfs.length)
        val pVals = new Array[Long](pfs.length * nPart)
        val pNulls = new Array[Byte](pfs.length * nPart)
        var fi = 0
        while (fi < pfs.length) {
          val pf = pfs(fi)
          paths(fi) = new java.net.URI(pf.filePath.toString).getPath
          var pi = 0
          while (pi < nPart) {
            val (pOrd, pDt) = partOrdInRowBuf(pi)
            val (v, isNull) = extractScalarPartValue(pf.partitionValues, pOrd, pDt)
            pVals(fi * nPart + pi) = v
            pNulls(fi * nPart + pi) = isNull
            pi += 1
          }
          fi += 1
        }
        CompressedVortexSplitSpec(paths, pVals, pNulls)
    }.filter(_.paths.nonEmpty)

    // Cost guard: for >256 tiny Hive daily partition files (e.g. Q9 1,823 daily partitions),
    // Route A-Deep 8-stream multi-file merge beats per-file compressed streaming + sync!
    val totalFiles = splits.map(_.paths.length).sum
    if (partSchema.nonEmpty && totalFiles > 256) return None

    if (splits.isEmpty) None
    else Some((
      splits,
      fileColNamesBuf.toArray,
      fileColSlotsBuf.toArray,
      partConstSlotsBuf.toArray,
      partConstWidthsBuf.toArray))
  }

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val opTime = allMetrics.getOrElse(OP_TIME_LEGACY, NoopMetric)
    val numOutputRows = allMetrics.getOrElse(NUM_OUTPUT_ROWS, NoopMetric)
    val numOutputBatches = allMetrics.getOrElse(NUM_OUTPUT_BATCHES, NoopMetric)
    val k = dimPlans.length
    val bcasts = dimPlans.map { dp =>
      GpuFusedStarJoinRewrite.resolveBroadcastExchange(dp)
        .getOrElse(throw new IllegalStateException(s"Expected GpuBroadcastExchangeExec in $dp"))
        .executeColumnarBroadcast[Any]()
    }.toArray
    val dimSchemas = dimPlans.map(_.schema).toArray
    val fOrds = factOrds
    val dKeyOrds = dimKeyOrds
    val dIsAnti = dimIsAnti
    val dColTbl = dimColTableIdx
    val dColOrd = dimColOrd
    val dColIsStr = dimColIsStrDict
    val dColSs0 = dimColSubstrStart0
    val dColSsl = dimColSubstrLen
    val nKeyTypes = nativeKeyTypes
    val gkDimStrSlots = groupKeyDimStrSlotIdx
    val aKinds = aggKinds
    val obm = outBufToTerm
    val obModes = outBufModes
    val oTypes = outTypes
    val srcBody = cudaBody
    val kName = kernelName
    val cBits = constBits
    val pFlags = preambleFlags
    val prePtx = precompiledPtx
    val numKeys = nativeKeyTypes.length

    val directVortexOpt =
      if (GpuWholeStageCodegenRewrite.isDirectCompressedVortexScan(factPlan)) {
        buildCompressedVortexPlan(factPlan.asInstanceOf[GpuFileSourceScanExec], fOrds)
      } else None

    // Stage 4 (LshfShuffleSource): When factPlan is GpuShuffleCoalesceExec and LSHF shuffle is on,
    // consume raw KudoSerializedTableColumn ("LSHF" magic) frames directly in registers via
    // WholeStageNative.tryAddLshfFrameToAgg (zero HBM shuffle unpack!), falling back transparently
    // to KudoGpuTableOperator for non-LSHF/LZ4/String frames!
    val factOutTypes = factPlan.output.map(_.dataType).toArray
    val directLshfChildOpt: Option[SparkPlan] =
      if (directVortexOpt.isEmpty &&
          SQLConf.get.getConfString("spark.rapids.sql.lenc.shuffleEnabled", "false").toBoolean &&
          fOrds.forall(o => factOutTypes(o) != StringType)) {
        factPlan match {
          case sce: GpuShuffleCoalesceExec => Some(sce.child)
          case _ => None
        }
      } else None

    def runTask(
        vortexSplitOpt: Option[(CompressedVortexSplitSpec, Array[String], Array[Int], Array[Int], Array[Int])],
        batchIter: Iterator[ColumnarBatch]): Option[ColumnarBatch] = {
      val nKeyDTypes = nKeyTypes.map(GpuColumnVector.getNonNestedRapidsType)
      val dimBatches = new Array[ColumnarBatch](k)
      val probeTables = new Array[WholeStageNative.ProbeTable](k)
      val dimEncodedCols = new Array[ColumnVector](dColTbl.length)
      val dimStrDictKeys = new Array[ColumnVector](dColTbl.length)
      var taskState: WholeStageNative.HashAggTask = null
      var outBatch: Option[ColumnarBatch] = None
      try {
        GpuSemaphore.acquireIfNecessary(TaskContext.get())
        var anyDimEmpty = false
        if (k > 0) {
          opTime.ns {
            var d = 0
            while (d < k && !anyDimEmpty) {
              val db = GpuBroadcastHelper.getBroadcastBatch(bcasts(d), dimSchemas(d))
              dimBatches(d) = db
              if (db.numRows() == 0 && !dIsAnti(d)) anyDimEmpty = true
              else {
                val keyCv = db.column(dKeyOrds(d)).asInstanceOf[GpuColumnVector].getBase
                probeTables(d) = WholeStageNative.buildProbeTable(keyCv)
              }
              d += 1
            }
          }
        }
        val prog = WholeStageProgramPool.getProgram(srcBody, kName, pFlags, prePtx)
        if (anyDimEmpty) {
          while (batchIter.hasNext) { withResource(batchIter.next()) { _ => } }
          if (numKeys == 0) {
            taskState = prog.openHashAggTask(nKeyDTypes, aKinds, 1)
            withResource(taskState.finish()) { r =>
              if (r.getRowCount > 0) {
                numOutputRows += r.getRowCount
                numOutputBatches += 1
                outBatch = Some(GenericReduceBatchBuilder.projectBuffers(r, 0, obm, obModes, oTypes))
              }
            }
          }
        } else {
          val dimViews = new Array[ColumnView](dColTbl.length)
          if (dColTbl.nonEmpty) {
            opTime.ns {
              for (i <- dColTbl.indices) {
                val baseCv = dimBatches(dColTbl(i)).column(dColOrd(i)).asInstanceOf[GpuColumnVector].getBase
                if (dColIsStr(i)) {
                  val pair = WholeStageNative.encodeDimStringDict(baseCv, dColSs0(i), dColSsl(i))
                  dimEncodedCols(i) = pair(0)
                  dimStrDictKeys(i) = pair(1)
                  dimViews(i) = dimEncodedCols(i)
                } else dimViews(i) = baseCv
              }
            }
          }
          val probeHandles = probeTables.map(_.getNativeHandle)
          val initCap = if (numKeys == 0) 1 else if (numKeys >= 5) 1048576 else 262144
          vortexSplitOpt match {
            case Some((sp, fColNames, fColSlots, pConstSlots, pConstWidths)) =>
              opTime.ns {
                taskState = prog.openHashAggTask(nKeyDTypes, aKinds, initCap, cBits)
                VortexNative.streamCompressedPathsToWholeStageAgg(
                  sp.paths, fColNames, fOrds.length, fColSlots, pConstSlots, pConstWidths,
                  sp.partConstVals, sp.partConstNulls, taskState, probeHandles, dimViews)
                withResource(taskState.finish()) { r =>
                  if (r.getRowCount > 0) {
                    numOutputRows += r.getRowCount
                    numOutputBatches += 1
                    outBatch = Some(buildBatchFromWholeStageTable(
                      r, dimStrDictKeys, numKeys, gkDimStrSlots, obm, obModes, oTypes))
                  }
                }
              }
            case None =>
              lazy val fallbackKudoOp = new KudoGpuTableOperator(factOutTypes)
              while (batchIter.hasNext) {
                withResource(batchIter.next()) { b =>
                  if (b.numRows() > 0) {
                    opTime.ns {
                      if (taskState == null) {
                        taskState = prog.openHashAggTask(nKeyDTypes, aKinds, initCap, cBits)
                      }
                      if (b.numCols() == 1 && b.column(0).isInstanceOf[KudoSerializedTableColumn]) {
                        val kudoCol = b.column(0).asInstanceOf[KudoSerializedTableColumn]
                        val skt = kudoCol.spillableKudoTable
                        var consumedZeroUnpack = false
                        if (skt.header.getTotalDataLen >= 16L && skt.peekMagicInt() == 0x4648534C) {
                          val len = skt.header.getTotalDataLen
                          withResource(HostMemoryBuffer.allocate(math.max(len, 8L))) { hBuf =>
                            skt.materializeInto(hBuf, 0L)
                            withResource(DeviceMemoryBuffer.allocate(hBuf.getLength)) { dBuf =>
                              dBuf.copyFromHostBuffer(hBuf)
                              consumedZeroUnpack = WholeStageNative.tryAddLshfFrameToAgg(
                                taskState, hBuf.getAddress, len, dBuf.getAddress, len,
                                fOrds, probeHandles, dimViews)
                            }
                          }
                        }
                        if (!consumedZeroUnpack) {
                          withResource(fallbackKudoOp.concat(Array(kudoCol))) { decoded =>
                            if (decoded.numRows() > 0) {
                              val fv = fOrds.map(o => decoded.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
                              taskState.addBatch(fv, decoded.numRows(), probeHandles, dimViews)
                            }
                          }
                        }
                      } else {
                        val factViews = fOrds.map(o => b.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
                        taskState.addBatch(factViews, b.numRows(), probeHandles, dimViews)
                      }
                    }
                  }
                }
              }
              if (taskState == null && numKeys == 0) {
                taskState = prog.openHashAggTask(nKeyDTypes, aKinds, 1, cBits)
              }
              if (taskState != null) {
                opTime.ns {
                  withResource(taskState.finish()) { r =>
                    if (r.getRowCount > 0) {
                      numOutputRows += r.getRowCount
                      numOutputBatches += 1
                      outBatch = Some(buildBatchFromWholeStageTable(
                        r, dimStrDictKeys, numKeys, gkDimStrSlots, obm, obModes, oTypes))
                    }
                  }
                }
              }
          }
        }
      } finally {
        if (taskState != null) taskState.close()
        dimEncodedCols.foreach(c => if (c != null) c.safeClose())
        dimStrDictKeys.foreach(c => if (c != null) c.safeClose())
        probeTables.foreach(p => if (p != null) p.safeClose())
        dimBatches.foreach(db => if (db != null) db.safeClose())
      }
      outBatch
    }

    directVortexOpt match {
      case Some((splits, fColNames, fColSlots, pConstSlots, pConstWidths)) =>
        sparkContext.parallelize(splits.toSeq, splits.length).mapPartitions { spIter =>
          new Iterator[ColumnarBatch] {
            private var pending: ColumnarBatch = _
            Option(TaskContext.get()).foreach { tc =>
              tc.addTaskCompletionListener[Unit](_ => if (pending != null) { pending.safeClose(); pending = null })
            }
            override def hasNext: Boolean = {
              while (pending == null && spIter.hasNext) {
                val sp = spIter.next()
                runTask(Some((sp, fColNames, fColSlots, pConstSlots, pConstWidths)), Iterator.empty)
                  .foreach(b => pending = b)
              }
              pending != null
            }
            override def next(): ColumnarBatch = {
              if (!hasNext) throw new NoSuchElementException("empty whole-stage vortex result")
              val out = pending
              pending = null
              out
            }
          }
        }

      case None =>
        val inputRdd = directLshfChildOpt.map(_.executeColumnar()).getOrElse(factPlan.executeColumnar())
        inputRdd.mapPartitions { iter =>
          new Iterator[ColumnarBatch] {
            private var finished = false
            private var pending: ColumnarBatch = _
            Option(TaskContext.get()).foreach { tc =>
              tc.addTaskCompletionListener[Unit](_ => if (pending != null) { pending.safeClose(); pending = null })
            }
            override def hasNext: Boolean = {
              if (!finished) {
                finished = true
                runTask(None, iter).foreach(b => pending = b)
              }
              pending != null
            }
            override def next(): ColumnarBatch = {
              if (!hasNext) throw new NoSuchElementException("empty whole-stage agg result")
              val out = pending
              pending = null
              out
            }
          }
        }
    }
  }

  override def simpleString(maxFields: Int): String =
    s"GpuWholeStageStarJoinAgg(dims=${dimPlans.length}, keys=${nativeKeyTypes.length}, aggs=${aggKinds.length})"
}

/**
 * Opt-in Fused Stage -> Spark Murmur3 HashPartition Scatter right underneath GpuShuffleExchangeExec.
 */
case class GpuWholeStageFusedPartitionExec(
    output: Seq[Attribute],
    factPlan: SparkPlan,
    dimPlans: Seq[SparkPlan],
    factOrds: Array[Int],
    dimKeyOrds: Array[Int],
    dimColTableIdx: Array[Int],
    dimColOrd: Array[Int],
    outTypes: Array[DataType],
    numPartitions: Int,
    countCudaBody: String,
    scatterCudaBody: String,
    constBits: Array[Long] = Array.empty,
    preambleFlags: Int = WholeStageNative.PREAMBLE_ALL,
    countPtx: Array[Byte] = null,
    scatterPtx: Array[Byte] = null) extends SparkPlan with GpuExec {

  override def children: Seq[SparkPlan] = factPlan +: dimPlans

  override protected def withNewChildrenInternal(newChildren: IndexedSeq[SparkPlan]): SparkPlan =
    copy(factPlan = newChildren.head, dimPlans = newChildren.tail)

  override def supportsColumnar: Boolean = true

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("GpuWholeStageFusedPartitionExec executes columnar on GPU only")

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_OP_TIME_LEGACY)
  )

  def executePrePartitioned(): RDD[(ColumnarBatch, Array[Int])] = {
    val opTime = allMetrics.getOrElse(OP_TIME_LEGACY, NoopMetric)
    val numOutputRows = allMetrics.getOrElse(NUM_OUTPUT_ROWS, NoopMetric)
    val numOutputBatches = allMetrics.getOrElse(NUM_OUTPUT_BATCHES, NoopMetric)
    val k = dimPlans.length
    val bcasts = dimPlans.map { dp =>
      GpuFusedStarJoinRewrite.resolveBroadcastExchange(dp)
        .getOrElse(throw new IllegalStateException(s"Expected GpuBroadcastExchangeExec in $dp"))
        .executeColumnarBroadcast[Any]()
    }.toArray
    val dimSchemas = dimPlans.map(_.schema).toArray
    val fOrds = factOrds
    val dKeyOrds = dimKeyOrds
    val dColTbl = dimColTableIdx
    val dColOrd = dimColOrd
    val oTypes = outTypes
    val nParts = numPartitions
    val cBody = countCudaBody
    val sBody = scatterCudaBody
    val cBits = constBits
    val pFlags = preambleFlags
    val cPtx = countPtx
    val sPtx = scatterPtx

    factPlan.executeColumnar().mapPartitions { iter =>
      new Iterator[(ColumnarBatch, Array[Int])] {
        private val dimBatches = new Array[ColumnarBatch](k)
        private val probeTables = new Array[WholeStageNative.ProbeTable](k)
        private var dimViews: Array[ColumnView] = Array.empty
        private var probeHandles: Array[Long] = Array.empty
        private var initialized = false
        private var anyEmpty = false
        private var closed = false
        private var nextItem: (ColumnarBatch, Array[Int]) = _

        Option(TaskContext.get()).foreach { tc =>
          tc.addTaskCompletionListener[Unit](_ => {
            if (nextItem != null) { nextItem._1.safeClose(); nextItem = null }
            cleanup()
          })
        }

        private def cleanup(): Unit = {
          if (!closed) {
            closed = true
            probeTables.foreach(p => if (p != null) p.safeClose())
            dimBatches.foreach(db => if (db != null) db.safeClose())
          }
        }

        private def initDims(): Unit = {
          initialized = true
          if (k > 0) {
            GpuSemaphore.acquireIfNecessary(TaskContext.get())
            opTime.ns {
              var d = 0
              while (d < k && !anyEmpty) {
                val db = GpuBroadcastHelper.getBroadcastBatch(bcasts(d), dimSchemas(d))
                dimBatches(d) = db
                if (db.numRows() == 0) anyEmpty = true
                else {
                  val keyCv = db.column(dKeyOrds(d)).asInstanceOf[GpuColumnVector].getBase
                  probeTables(d) = WholeStageNative.buildProbeTable(keyCv)
                }
                d += 1
              }
              if (!anyEmpty) {
                probeHandles = probeTables.map(_.getNativeHandle)
                dimViews = dColTbl.indices.map { i =>
                  dimBatches(dColTbl(i)).column(dColOrd(i)).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView]
                }.toArray
              }
            }
          }
          if (anyEmpty) {
            while (iter.hasNext) { withResource(iter.next()) { _ => } }
            cleanup()
          }
        }

        private def advance(): Unit = {
          if (!initialized) initDims()
          if (anyEmpty || closed) return
          val outDTypes = oTypes.map(GpuColumnVector.getNonNestedRapidsType)
          val cProg = WholeStageProgramPool.getProgram(cBody, "ws_part_count", pFlags, cPtx)
          val sProg = WholeStageProgramPool.getProgram(sBody, "ws_part_scatter", pFlags, sPtx)
          while (nextItem == null && iter.hasNext) {
            withResource(iter.next()) { b =>
              if (b.numRows() > 0) {
                opTime.ns {
                  val fViews = fOrds.map(o => b.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
                  val splits = new Array[Int](nParts)
                  withResource(WholeStageNative.runStagePartitionScatter(
                    cProg, sProg, fViews, b.numRows(), probeHandles, dimViews, outDTypes, nParts, splits, cBits)) { tbl =>
                    if (tbl.getRowCount > 0) {
                      numOutputRows += tbl.getRowCount
                      numOutputBatches += 1
                      val outBatch = GpuColumnVector.from(tbl, oTypes)
                      val starts = new Array[Int](nParts)
                      var p = 1
                      while (p < nParts) { starts(p) = splits(p - 1); p += 1 }
                      nextItem = (outBatch, starts)
                    }
                  }
                }
              }
            }
          }
          if (nextItem == null) cleanup()
        }

        override def hasNext: Boolean = {
          if (nextItem == null && !closed) advance()
          nextItem != null
        }

        override def next(): (ColumnarBatch, Array[Int]) = {
          if (!hasNext) throw new NoSuchElementException("empty fused partition")
          val r = nextItem
          nextItem = null
          r
        }
      }
    }
  }

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] =
    executePrePartitioned().map(_._1)

  override def simpleString(maxFields: Int): String =
    s"GpuWholeStageFusedPartition(dims=${dimPlans.length}, parts=$numPartitions)"
}

/**
 * Stage 3: Fused ShuffledHashJoin / ShuffledSymmetricHashJoin (Inner|LeftSemi|LeftAnti) +
 * Filter + Project MaterializeSink compiled via `StageIR` and executed via libcudf
 * `run_whole_stage_materialize` (zero intermediate gather_map / cudf::gather / Filter / Project HBM!).
 */
case class GpuWholeStageShuffledJoinExec(
    output: Seq[Attribute],
    left: SparkPlan,
    right: SparkPlan,
    leftOrds: Array[Int],
    rightKeyOrd: Int,
    rightPayloadOrds: Array[Int],
    isAnti: Boolean,
    outTypes: Array[DataType],
    preservedPartitioning: Partitioning,
    countCudaBody: String,
    scatterCudaBody: String,
    constBits: Array[Long] = Array.empty,
    preambleFlags: Int = WholeStageNative.PREAMBLE_ALL,
    countPtx: Array[Byte] = null,
    scatterPtx: Array[Byte] = null) extends SparkPlan with GpuExec {

  override def children: Seq[SparkPlan] = Seq(left, right)

  override protected def withNewChildrenInternal(newChildren: IndexedSeq[SparkPlan]): SparkPlan =
    copy(left = newChildren(0), right = newChildren(1))

  override def outputPartitioning: Partitioning = preservedPartitioning

  override def supportsColumnar: Boolean = true

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("GpuWholeStageShuffledJoinExec executes columnar on GPU only")

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_OP_TIME_LEGACY)
  )

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val opTime = allMetrics.getOrElse(OP_TIME_LEGACY, NoopMetric)
    val numOutputRows = allMetrics.getOrElse(NUM_OUTPUT_ROWS, NoopMetric)
    val numOutputBatches = allMetrics.getOrElse(NUM_OUTPUT_BATCHES, NoopMetric)
    val lOrds = leftOrds
    val rKeyOrd = rightKeyOrd
    val rPayOrds = rightPayloadOrds
    val anti = isAnti
    val oTypes = outTypes
    val rightTypes = right.output.map(_.dataType).toArray
    val cBody = countCudaBody
    val sBody = scatterCudaBody
    val cBits = constBits
    val pFlags = preambleFlags
    val cPtx = countPtx
    val sPtx = scatterPtx

    left.executeColumnar().zipPartitions(right.executeColumnar()) { (leftIter, rightIter) =>
      new Iterator[ColumnarBatch] {
        private var initialized = false
        private var closed = false
        private var shortCircuitEmpty = false
        private var buildBatch: ColumnarBatch = _
        private var probeTable: WholeStageNative.ProbeTable = _
        private var probeHandles: Array[Long] = Array.empty
        private var rightViews: Array[ColumnView] = Array.empty
        private var nextBatch: ColumnarBatch = _

        Option(TaskContext.get()).foreach { tc =>
          tc.addTaskCompletionListener[Unit](_ => {
            if (nextBatch != null) { nextBatch.safeClose(); nextBatch = null }
            cleanup()
          })
        }

        private def cleanup(): Unit = {
          if (!closed) {
            closed = true
            if (probeTable != null) { probeTable.safeClose(); probeTable = null }
            if (buildBatch != null) { buildBatch.safeClose(); buildBatch = null }
          }
        }

        private def initBuildSide(): Unit = {
          initialized = true
          GpuSemaphore.acquireIfNecessary(TaskContext.get())
          opTime.ns {
            val collected = mutable.ArrayBuffer.empty[ColumnarBatch]
            try {
              while (rightIter.hasNext) {
                val rb = rightIter.next()
                if (rb.numRows() > 0) collected += rb else rb.close()
              }
              if (collected.isEmpty) {
                if (!anti) {
                  shortCircuitEmpty = true
                } else {
                  buildBatch = GpuColumnVector.emptyBatchFromTypes(rightTypes)
                  val keyCv = buildBatch.column(rKeyOrd).asInstanceOf[GpuColumnVector].getBase
                  probeTable = WholeStageNative.buildProbeTable(keyCv)
                  probeHandles = Array(probeTable.getNativeHandle)
                  rightViews = Array.empty
                }
              } else {
                buildBatch = if (collected.length == 1) {
                  val single = collected.head
                  collected.clear()
                  single
                } else {
                  val tables = collected.map(GpuColumnVector.from)
                  try {
                    withResource(CudfTable.concatenate(tables: _*)) { cat =>
                      GpuColumnVector.from(cat, rightTypes)
                    }
                  } finally {
                    tables.foreach(_.safeClose())
                    collected.foreach(_.safeClose())
                    collected.clear()
                  }
                }
                val keyCv = buildBatch.column(rKeyOrd).asInstanceOf[GpuColumnVector].getBase
                probeTable = WholeStageNative.buildProbeTable(keyCv)
                probeHandles = Array(probeTable.getNativeHandle)
                rightViews = rPayOrds.map(o =>
                  buildBatch.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
              }
            } finally {
              collected.foreach(_.safeClose())
            }
          }
          if (shortCircuitEmpty) {
            while (leftIter.hasNext) { withResource(leftIter.next()) { _ => } }
            cleanup()
          }
        }

        private def advance(): Unit = {
          if (!initialized) initBuildSide()
          if (shortCircuitEmpty || closed) return
          val outDTypes = oTypes.map(GpuColumnVector.getNonNestedRapidsType)
          val cProg = WholeStageProgramPool.getProgram(cBody, "ws_part_count", pFlags, cPtx)
          val sProg = WholeStageProgramPool.getProgram(sBody, "ws_part_scatter", pFlags, sPtx)
          while (nextBatch == null && leftIter.hasNext) {
            withResource(leftIter.next()) { lb =>
              if (lb.numRows() > 0) {
                opTime.ns {
                  val lViews = lOrds.map(o =>
                    lb.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
                  withResource(WholeStageNative.runStageMaterialize(
                    cProg, sProg, lViews, lb.numRows(), probeHandles, rightViews, outDTypes, cBits)) { tbl =>
                    if (tbl.getRowCount > 0) {
                      numOutputRows += tbl.getRowCount
                      numOutputBatches += 1
                      nextBatch = GpuColumnVector.from(tbl, oTypes)
                    }
                  }
                }
              }
            }
          }
          if (nextBatch == null) cleanup()
        }

        override def hasNext: Boolean = {
          if (nextBatch == null && !closed) advance()
          nextBatch != null
        }

        override def next(): ColumnarBatch = {
          if (!hasNext) throw new NoSuchElementException("empty whole-stage shuffled join")
          val out = nextBatch
          nextBatch = null
          out
        }
      }
    }
  }

  override def simpleString(maxFields: Int): String =
    s"GpuWholeStageShuffledJoin(anti=$isAnti, outCols=${output.length})"
}

/**
 * P2-C: Fused No-Agg Star Broadcast Join + Filter + Project Materialization via StageIR two-pass!
 * Eliminates intermediate join gather maps, cudf::gather wide-table writes, and Project AstJit HBM.
 */
case class GpuWholeStageStarJoinMaterializeExec(
    output: Seq[Attribute],
    factPlan: SparkPlan,
    dimPlans: Seq[SparkPlan],
    factOrds: Seq[Int],
    dimKeyOrds: Seq[Int],
    dimIsAnti: Seq[Boolean],
    dimColTableIdx: Seq[Int],
    dimColOrd: Seq[Int],
    outTypes: Seq[DataType],
    countBody: String,
    scatterBody: String,
    constBits: Seq[Long],
    preambleFlags: Int,
    countPtx: Array[Byte] = null,
    scatterPtx: Array[Byte] = null) extends SparkPlan with GpuExec {

  override def doCanonicalize(): SparkPlan = {
    copy(
      output = output.zipWithIndex.map { case (a, i) =>
        org.apache.spark.sql.catalyst.expressions.AttributeReference(s"c$i", a.dataType, a.nullable)(org.apache.spark.sql.catalyst.expressions.ExprId(i))
      },
      factPlan = factPlan.canonicalized,
      dimPlans = dimPlans.map(_.canonicalized),
      countPtx = null,
      scatterPtx = null)
  }

  override def children: Seq[SparkPlan] = Seq(factPlan) ++ dimPlans
  override def outputPartitioning: Partitioning = factPlan.outputPartitioning
  override def supportsColumnar: Boolean = true
  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_OP_TIME_LEGACY))
  override def simpleString(maxFields: Int): String =
    s"GpuWholeStageStarJoinMaterialize(dims=${dimPlans.length}, cols=${output.length})"

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException("GpuWholeStageStarJoinMaterializeExec requires columnar execution")

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)

    val k = dimPlans.length
    val bcasts = dimPlans.map(p => p.executeBroadcast[Any]())
    val dimSchemas = dimPlans.map(_.schema).toArray
    val fOrds = factOrds.toArray
    val dKeyOrds = dimKeyOrds.toArray
    val dIsAnti = dimIsAnti.toArray
    val dColTbl = dimColTableIdx.toArray
    val dColOrd = dimColOrd.toArray
    val oTypes = outTypes.toArray
    val cBody = countBody
    val sBody = scatterBody
    val cBits = constBits.toArray
    val pFlags = preambleFlags
    val cPtx = countPtx
    val sPtx = scatterPtx

    factPlan.executeColumnar().mapPartitions { batchIter =>
      new Iterator[ColumnarBatch] {
        private var initialized = false
        private var closed = false
        private var anyDimEmpty = false
        private val dimBatches = new Array[ColumnarBatch](k)
        private val probeTables = new Array[WholeStageNative.ProbeTable](k)
        private var probeHandles: Array[Long] = Array.empty
        private var dimViews: Array[ColumnView] = Array.empty
        private var nextBatch: ColumnarBatch = _

        Option(TaskContext.get()).foreach { tc =>
          tc.addTaskCompletionListener[Unit](_ => {
            if (nextBatch != null) { nextBatch.safeClose(); nextBatch = null }
            cleanup()
          })
        }

        private def cleanup(): Unit = {
          if (!closed) {
            closed = true
            probeTables.indices.foreach { i =>
              if (probeTables(i) != null) { probeTables(i).safeClose(); probeTables(i) = null }
            }
            dimBatches.indices.foreach { i =>
              if (dimBatches(i) != null) { dimBatches(i).safeClose(); dimBatches(i) = null }
            }
          }
        }

        private def initDims(): Unit = {
          initialized = true
          GpuSemaphore.acquireIfNecessary(TaskContext.get())
          opTime.ns {
            var d = 0
            while (d < k && !anyDimEmpty) {
              val db = GpuBroadcastHelper.getBroadcastBatch(bcasts(d), dimSchemas(d))
              dimBatches(d) = db
              if (db.numRows() == 0 && !dIsAnti(d)) {
                anyDimEmpty = true
              } else {
                val keyCv = db.column(dKeyOrds(d)).asInstanceOf[GpuColumnVector].getBase
                probeTables(d) = WholeStageNative.buildProbeTable(keyCv)
              }
              d += 1
            }
            if (!anyDimEmpty) {
              probeHandles = probeTables.map(_.getNativeHandle)
              dimViews = dColTbl.indices.map { i =>
                dimBatches(dColTbl(i)).column(dColOrd(i)).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView]
              }.toArray
            }
          }
          if (anyDimEmpty) {
            while (batchIter.hasNext) { withResource(batchIter.next()) { _ => } }
            cleanup()
          }
        }

        private def advance(): Unit = {
          if (!initialized) initDims()
          if (anyDimEmpty || closed) return
          val outDTypes = oTypes.map(GpuColumnVector.getNonNestedRapidsType)
          val cProg = WholeStageProgramPool.getProgram(cBody, "ws_part_count", pFlags, cPtx)
          val sProg = WholeStageProgramPool.getProgram(sBody, "ws_part_scatter", pFlags, sPtx)
          while (nextBatch == null && batchIter.hasNext) {
            withResource(batchIter.next()) { b =>
              val nr = b.numRows()
              if (nr > 0) {
                opTime.ns {
                  val fViews = fOrds.map(o =>
                    b.column(o).asInstanceOf[GpuColumnVector].getBase.asInstanceOf[ColumnView])
                  withResource(WholeStageNative.runStageMaterialize(
                    cProg, sProg, fViews, nr, probeHandles, dimViews, outDTypes, cBits)) { outTbl =>
                    if (outTbl.getRowCount > 0) {
                      numOutputRows += outTbl.getRowCount
                      numOutputBatches += 1
                      nextBatch = GpuColumnVector.from(outTbl, oTypes)
                    }
                  }
                }
              }
            }
          }
          if (nextBatch == null) cleanup()
        }

        override def hasNext: Boolean = {
          if (nextBatch == null && !closed) advance()
          nextBatch != null
        }

        override def next(): ColumnarBatch = {
          if (!hasNext) throw new NoSuchElementException("empty whole-stage star join materialize")
          val ret = nextBatch
          nextBatch = null
          ret
        }
      }
    }
  }

  override protected def withNewChildrenInternal(
      newChildren: IndexedSeq[SparkPlan]): GpuWholeStageStarJoinMaterializeExec =
    copy(factPlan = newChildren.head, dimPlans = newChildren.tail)
}
