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

import java.util.concurrent.atomic.AtomicInteger

import ai.rapids.cudf.{CudfEvaluationException, Table}
import ai.rapids.cudf.ast.{AstExpression, JitOperation, JitOperator, Literal, UnaryOperation,
  UnaryOperator}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.rapids.{GpuAdd, GpuIntegralDivide, GpuMultiply, GpuSubtract}
import org.apache.spark.sql.rapids.shims.{OriginContextShim, RapidsErrorUtils}
import org.apache.spark.sql.types.{DataType, Decimal, DecimalType, IntegerType, LongType}

/** Associates a checked operation with the bound Spark expression, not its semantic hash. */
trait GpuCheckedAstJit extends GpuExpression {
  // Outputs compile independently and can subsequently share a multi-output program.
  @transient private[rapids] lazy val jitExpressionId: Int =
    GpuCheckedAstJit.nextId.getAndIncrement()

  protected final def checkedAst(op: JitOperator, args: AstExpression*): AstExpression =
    new JitOperation(op, args: _*).withExpressionId(jitExpressionId)
}

object GpuCheckedAstJit {
  private val nextId = new AtomicInteger()

  private[rapids] def translate(
      error: CudfEvaluationException,
      outputs: Seq[GpuAstJitExpression],
      table: Table): Throwable = {
    val failed = Option(error.getExpressionId).flatMap { id =>
      outputs.iterator.map(_.child.find {
        case e: GpuCheckedAstJit => e.jitExpressionId == id.intValue()
        case _ => false
      }).collectFirst { case Some(e) => e }
    }
    val translated = failed.flatMap { e =>
      error.getErrorCode match {
        case CudfEvaluationException.DIVISION_BY_ZERO =>
          Some(RapidsErrorUtils.divByZeroError(e.origin))
        case CudfEvaluationException.ARITHMETIC_OVERFLOW if e.isInstanceOf[GpuIntegralDivide] =>
          Some(RapidsErrorUtils.divOverflowError(e.origin))
        case CudfEvaluationException.ARITHMETIC_OVERFLOW if e.isInstanceOf[GpuCast] =>
          // A precision failure must name the bad value, not one from an inactive row.
          val row = error.getRowIndex
          (e.children.head, e.dataType) match {
            case (ref: GpuBoundReference, dt: DecimalType) if row >= 0 && row < table.getRowCount =>
              val value = withResource(table.getColumn(ref.ordinal).getScalarElement(row)) { s =>
                if (ref.dataType == IntegerType) Decimal(s.getInt) else Decimal(s.getLong)
              }
              Some(RapidsErrorUtils.cannotChangeDecimalPrecisionError(
                value, dt, OriginContextShim.queryContext(e.origin)))
            case _ => None
          }
        case CudfEvaluationException.ARITHMETIC_OVERFLOW =>
          val hint = e match {
            case _: GpuAdd => "try_add"
            case _: GpuSubtract => "try_subtract"
            case _: GpuMultiply => "try_multiply"
            case _ => ""
          }
          val message = if (e.dataType == LongType) "long overflow" else "integer overflow"
          Some(RapidsErrorUtils.arithmeticOverflowError(
            message, hint, OriginContextShim.queryContext(e.origin)))
        case _ => None
      }
    }
    translated.foreach(_.addSuppressed(error))
    translated.getOrElse(error)
  }

  private def needsGuard(first: Expression, second: Expression): Boolean =
    first.nullable && (second match {
      case gpu: GpuExpression => gpu.hasSideEffects
      case _ => false
    })

  // The Java AST serializes a tree, not a DAG. Bound the duplication of the first operand
  // in the null test so deeply nested nullable arithmetic cannot grow exponentially.
  def canGuard(first: Expression, second: Expression): Boolean =
    !needsGuard(first, second) || first.children.forall(_.children.forall(_.children.isEmpty))

  /** Spark's nullSafeEval skips the second child entirely. DivModLike visits the divisor first. */
  def binary(
      first: Expression,
      second: Expression,
      resultType: DataType,
      numFirstTableColumns: Int)(
      operation: (AstExpression, AstExpression) => AstExpression): AstExpression = {
    val a = first.asInstanceOf[GpuExpression].convertToAst(numFirstTableColumns)
    val b = second.asInstanceOf[GpuExpression].convertToAst(numFirstTableColumns)
    val result = operation(a, b)
    if (needsGuard(first, second)) {
      new JitOperation(JitOperator.IF_ELSE,
        Literal.ofNull(GpuColumnVector.getNonNestedRapidsType(resultType)), result,
        new UnaryOperation(UnaryOperator.IS_NULL, a))
    } else {
      result
    }
  }
}
