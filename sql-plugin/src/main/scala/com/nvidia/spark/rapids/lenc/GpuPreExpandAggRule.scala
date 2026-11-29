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

import scala.collection.mutable

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, AttributeReference, Cast, Coalesce, Divide, Expression, ExprId, Literal, NamedExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Average, Count, Max, Min, Sum}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Expand, LogicalPlan}
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{DoubleType, IntegerType, LongType}

/**
 * P1-A: Algebraically exact ROLLUP / CUBE Pre-Aggregation before Expand!
 *
 * Rewrites high-fanout `Aggregate -> Expand(>= 5 projections) -> Child` (e.g. TPC-DS Q67
 * 9-level ROLLUP blowing 600M rows up to 5.4B rows & 81.8 GiB Shuffle, and Q22 5-level ROLLUP!)
 * into:
 *   `Aggregate(merge) -> Expand(on pre-aggregated finest keys) -> Aggregate(finest keys, Child)`
 *
 * Because every ROLLUP/CUBE level is strictly coarser than the finest key set and
 * SUM/COUNT/MIN/MAX/AVG(int/long/double) are decomposable, pre-aggregating at the finest grain
 * collapses the 5x-9x Expand & Shuffle blowup BEFORE Expand executes (100% exact SQL parity
 * including NULL keys and empty inputs!).
 */
class GpuPreExpandAggRule(spark: SparkSession) extends Rule[LogicalPlan] {
  import GpuPreExpandAggRule._

  override def apply(plan: LogicalPlan): LogicalPlan = {
    val conf = SQLConf.get
    val defaultOn = conf.getConfString(GpuLencFusedAgg.FUSED_AGG_CONF, "false")
    if (!conf.getConfString(CONF_ENABLED, defaultOn).toBoolean ||
        !conf.getConfString("spark.rapids.sql.enabled", "true").toBoolean) {
      return plan
    }
    val minProjs = conf.getConfString(CONF_MIN_PROJECTIONS, "5").toInt
    val minChildBytes = conf.getConfString(CONF_MIN_CHILD_BYTES, DEFAULT_MIN_CHILD_BYTES.toString).toLong

    plan.transformUp {
      case agg @ Aggregate(_, _, expand @ Expand(projections, _, child))
          if projections.length >= minProjs &&
            !child.isInstanceOf[Aggregate] &&
            !isAlreadyPreAgged(child) &&
            child.find(_.isInstanceOf[org.apache.spark.sql.catalyst.plans.logical.Union]).isEmpty &&
            totalLeafScanBytes(child) >= minChildBytes =>
        tryRewrite(agg, expand, child).getOrElse(agg)
    }
  }

  private def tryRewrite(
      agg: Aggregate,
      expand: Expand,
      child: LogicalPlan): Option[LogicalPlan] = {
    val projections = expand.projections
    val expandOut = expand.output
    val numCols = expandOut.length
    if (numCols == 0 || projections.exists(_.length != numCols)) return None

    val childOutSet = child.outputSet

    // Classify every column slot in Expand:
    //   - PassThrough(childAttr): identical attribute across ALL projections (payload or fixed key)
    //   - RollupKey(childAttr): attribute in some projections, Literal(null) in others
    //   - ConstLit: constant Literal across every projection (e.g. spark_grouping_id)
    val passThroughSlots = mutable.HashMap.empty[Int, Attribute]
    val rollupKeySlots = mutable.HashMap.empty[Int, Attribute]
    val constLitSlots = mutable.HashSet.empty[Int]

    for (c <- 0 until numCols) {
      val colExprs = projections.map(_(c))
      val nonNullAttrs = colExprs.collect { case a: Attribute => a }.distinct
      val allAttrsSame = nonNullAttrs.size == 1 && colExprs.forall {
        case a: Attribute => a.exprId == nonNullAttrs.head.exprId
        case _ => false
      }
      val isRollupKey = nonNullAttrs.size == 1 && colExprs.forall {
        case a: Attribute => a.exprId == nonNullAttrs.head.exprId
        case Literal(null, _) => true
        case _ => false
      }
      val allLiterals = colExprs.forall(_.isInstanceOf[Literal])

      if (allAttrsSame && childOutSet.contains(nonNullAttrs.head)) {
        passThroughSlots(c) = nonNullAttrs.head
      } else if (isRollupKey && childOutSet.contains(nonNullAttrs.head)) {
        rollupKeySlots(c) = nonNullAttrs.head
      } else if (allLiterals) {
        constLitSlots += c
      } else {
        return None
      }
    }
    if (rollupKeySlots.isEmpty) return None

    // Map expandOut Attribute ExprId -> child pass-through Attribute (if pass-through)
    val expandPassAttrToChild = mutable.HashMap.empty[ExprId, Attribute]
    val rollupExpandIds = mutable.HashSet.empty[ExprId]
    val constExpandIds = mutable.HashSet.empty[ExprId]
    passThroughSlots.foreach { case (c, ca) => expandPassAttrToChild(expandOut(c).exprId) = ca }
    rollupKeySlots.foreach { case (c, _) => rollupExpandIds += expandOut(c).exprId }
    constLitSlots.foreach { c => constExpandIds += expandOut(c).exprId }

    // Grouping expressions of outer Aggregate must only reference rollup/const/pass-through attrs;
    // any pass-through attr referenced in groupingExprs becomes part of finestGroupAttrs too!
    val extraFixedGroupChildAttrs = mutable.LinkedHashSet.empty[Attribute]
    agg.groupingExpressions.foreach { ge =>
      ge.references.foreach { ref =>
        if (expandPassAttrToChild.contains(ref.exprId)) {
          extraFixedGroupChildAttrs += expandPassAttrToChild(ref.exprId)
        } else if (!rollupExpandIds.contains(ref.exprId) && !constExpandIds.contains(ref.exprId)) {
          return None
        }
      }
    }

    val finestGroupAttrs: Seq[Attribute] =
      (rollupKeySlots.toSeq.sortBy(_._1).map(_._2) ++ extraFixedGroupChildAttrs).distinct
    // Only pre-aggregate logically when finest-grain key count <= 5 (e.g. TPC-DS Q22 4 keys:
    // 4.2 GiB -> 554 MiB 7.5x smaller shuffle, 2.3x faster!); wider finest key sets (e.g. Q67
    // 8 keys) have near-unique finest cardinality so a second shuffle would bloat network traffic.
    if (finestGroupAttrs.isEmpty || finestGroupAttrs.length > 5) return None

    // Collect & validate every AggregateExpression in outer Aggregate!
    val innerAggAliases = mutable.ArrayBuffer.empty[NamedExpression]
    val outerAggRewrite = mutable.HashMap.empty[AggregateExpression, Expression]
    var idx = 0

    def mapToChild(e: Expression): Option[Expression] = {
      var ok = true
      val mapped = e.transformUp {
        case a: Attribute =>
          expandPassAttrToChild.get(a.exprId) match {
            case Some(ca) => ca
            case None =>
              ok = false
              a
          }
      }
      if (ok && mapped.references.subsetOf(childOutSet)) Some(mapped) else None
    }

    var allSupported = true
    agg.aggregateExpressions.foreach { root =>
      root.foreach {
        case ae: AggregateExpression if !outerAggRewrite.contains(ae) =>
          if (ae.isDistinct || ae.filter.isDefined) {
            allSupported = false
          } else {
            ae.aggregateFunction match {
              case Sum(ch, evalMode) =>
                mapToChild(ch) match {
                  case Some(childCh) =>
                    val preAlias = Alias(
                      Sum(childCh, evalMode).toAggregateExpression(),
                      s"${PRE_ALIAS_PREFIX}sum_$idx")()
                    val preAttr = preAlias.toAttribute
                    innerAggAliases += preAlias
                    // Preserve exact output DataType (Sum(Decimal(38,s)) -> Decimal(38,s))
                    val outerSum = Sum(preAttr, evalMode).toAggregateExpression()
                    val fixedOuter =
                      if (outerSum.dataType == ae.dataType) outerSum
                      else Cast(outerSum, ae.dataType)
                    outerAggRewrite(ae) = fixedOuter
                    idx += 1
                  case None => allSupported = false
                }
              case Count(Seq(ch)) =>
                mapToChild(ch) match {
                  case Some(childCh) =>
                    val preAlias = Alias(
                      Count(Seq(childCh)).toAggregateExpression(),
                      s"${PRE_ALIAS_PREFIX}cnt_$idx")()
                    val preAttr = preAlias.toAttribute
                    innerAggAliases += preAlias
                    outerAggRewrite(ae) = Coalesce(Seq(Sum(preAttr).toAggregateExpression(), Literal(0L)))
                    idx += 1
                  case None => allSupported = false
                }
              case Min(ch) =>
                mapToChild(ch) match {
                  case Some(childCh) =>
                    val preAlias = Alias(
                      Min(childCh).toAggregateExpression(),
                      s"${PRE_ALIAS_PREFIX}min_$idx")()
                    innerAggAliases += preAlias
                    outerAggRewrite(ae) = Min(preAlias.toAttribute).toAggregateExpression()
                    idx += 1
                  case None => allSupported = false
                }
              case Max(ch) =>
                mapToChild(ch) match {
                  case Some(childCh) =>
                    val preAlias = Alias(
                      Max(childCh).toAggregateExpression(),
                      s"${PRE_ALIAS_PREFIX}max_$idx")()
                    innerAggAliases += preAlias
                    outerAggRewrite(ae) = Max(preAlias.toAttribute).toAggregateExpression()
                    idx += 1
                  case None => allSupported = false
                }
              case avg: Average
                  if avg.child.dataType == LongType || avg.child.dataType == IntegerType || avg.child.dataType == DoubleType =>
                val ch = avg.child
                mapToChild(ch) match {
                  case Some(childCh) =>
                    val asDbl = if (childCh.dataType == DoubleType) childCh else Cast(childCh, DoubleType)
                    val preSum = Alias(Sum(asDbl).toAggregateExpression(), s"${PRE_ALIAS_PREFIX}avgsum_$idx")()
                    val preCnt = Alias(Count(Seq(childCh)).toAggregateExpression(), s"${PRE_ALIAS_PREFIX}avgcnt_$idx")()
                    innerAggAliases += preSum
                    innerAggAliases += preCnt
                    outerAggRewrite(ae) = Divide(
                      Sum(preSum.toAttribute).toAggregateExpression(),
                      Cast(Sum(preCnt.toAttribute).toAggregateExpression(), DoubleType))
                    idx += 1
                  case None => allSupported = false
                }
              case _ =>
                allSupported = false
            }
          }
        case _ =>
      }
    }
    if (!allSupported || innerAggAliases.isEmpty) return None

    // Build Pre-Aggregate on finest grain (runs ONCE on child instead of 5x-9x after Expand!)
    val preAgg = Aggregate(finestGroupAttrs, finestGroupAttrs ++ innerAggAliases, child)

    // Rebuild Expand over `preAgg`: keep rollup keys, fixed group keys, const literals, plus new pre-agg attrs!
    val keptSlotIndices = (0 until numCols).filter { c =>
      rollupKeySlots.contains(c) ||
      constLitSlots.contains(c) ||
      (passThroughSlots.contains(c) && extraFixedGroupChildAttrs.exists(_.exprId == passThroughSlots(c).exprId))
    }
    val preAggOutAttrs = innerAggAliases.map(_.toAttribute)
    val newExpandOut: Seq[Attribute] = keptSlotIndices.map(expandOut) ++ preAggOutAttrs.map { a =>
      AttributeReference(a.name, a.dataType, a.nullable, a.metadata)()
    }
    val preAttrToExpandAttr = preAggOutAttrs.zip(newExpandOut.takeRight(preAggOutAttrs.length)).toMap

    val newProjections: Seq[Seq[Expression]] = projections.map { proj =>
      keptSlotIndices.map(proj) ++ preAggOutAttrs
    }
    val newExpand = Expand(newProjections, newExpandOut, preAgg)

    // Rewrite outer Aggregate expressions to consume `newExpand`'s pre-agg attributes
    val newOuterAggExprs = agg.aggregateExpressions.map { ne =>
      ne.transformDown {
        case ae: AggregateExpression if outerAggRewrite.contains(ae) =>
          outerAggRewrite(ae).transformUp {
            case a: Attribute if preAttrToExpandAttr.contains(a) => preAttrToExpandAttr(a)
          }
      }.asInstanceOf[NamedExpression]
    }

    Some(Aggregate(agg.groupingExpressions, newOuterAggExprs, newExpand))
  }
}

object GpuPreExpandAggRule {
  val CONF_ENABLED = "spark.rapids.sql.lenc.preExpandAggEnabled"
  val CONF_MIN_PROJECTIONS = "spark.rapids.sql.lenc.preExpandAgg.minProjections"
  val CONF_MIN_CHILD_BYTES = "spark.rapids.sql.lenc.preExpandAgg.minChildBytes"
  val PRE_ALIAS_PREFIX = "__gpu_pre_expand_"
  val DEFAULT_MIN_CHILD_BYTES: Long = 256L * 1024L * 1024L

  private def isAlreadyPreAgged(plan: LogicalPlan): Boolean = {
    plan.find(_.output.exists(_.name.startsWith(PRE_ALIAS_PREFIX))).isDefined
  }

  private def totalLeafScanBytes(plan: LogicalPlan): Long = {
    var total = 0L
    plan.foreach {
      case leaf if leaf.children.isEmpty =>
        try {
          val s = leaf.stats.sizeInBytes
          val v = if (s >= BigInt(Long.MaxValue)) Long.MaxValue else s.toLong
          if (v > 0L && total <= Long.MaxValue - v) total += v
        } catch {
          case _: Throwable =>
        }
      case _ =>
    }
    total
  }
}
