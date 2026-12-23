# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regressions for conditional evaluation in NVIDIA/cudf-spark#17336."""

import re
from decimal import Decimal

import pytest
import pyspark.sql.functions as f
from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType

from asserts import (assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error,
                     collect_plan_nodes, plan_metric)
from data_gen import ansi_disabled_conf, ansi_enabled_conf
from spark_session import is_before_spark_340, is_spark_400_or_later


def _issue(number):
    return f'https://github.com/NVIDIA/cudf-spark/issues/{number}'


def _rows(spark, schema, rows):
    # Keep skipped and selected rows in one batch, out of Catalyst's local-relation folding.
    return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)


def _jit_modes(issue):
    return [pytest.param(False, marks=pytest.mark.xfail(strict=True, reason=_issue(issue)), id='regular'),
            pytest.param(True, id='jit')]


def _compare(build, jit, conf=ansi_enabled_conf, operator='GpuProjectExec'):
    settings = {**conf, 'spark.rapids.sql.projectAstJitEnabled': str(jit).lower()}
    if not jit:
        return assert_gpu_and_cpu_are_equal_collect(build, conf=settings)

    def check_jit(_, gpu_plan):
        nodes = collect_plan_nodes(gpu_plan, include_wrapped=True)
        # Filter masks are wrapped during binding, not in the displayed plan.
        assert any(n.getClass().getSimpleName() == operator and
                   (plan_metric(n, 'astJitEvalRows') or 0) > 0 for n in nodes), gpu_plan.toString()

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        build, exist_classes='AST_JIT' if operator == 'GpuProjectExec' else operator,
        non_exist_classes='GpuCpuBridgeExpression', require_non_empty=True,
        conf={**settings, 'spark.rapids.sql.metrics.level': 'DEBUG'}, gpu_plan_assertion=check_jit)


@pytest.mark.parametrize('expr,jit', [
    pytest.param(sql, jit, marks=() if jit else pytest.mark.xfail(strict=True, reason=_issue(issue)),
                 id=f"{name}-{'jit' if jit else 'regular'}")
    for name, sql, issue in [
        ('coalesce', 'coalesce(x, x * x)', 16508),
        ('coalesce-mixed', 'coalesce(c, x * x)', 16508),
        ('later-when', 'CASE WHEN p THEN 1 WHEN x * x > 1 THEN 2 ELSE 3 END', 16920),
        ('null-lhs-add', 'a + x * x', 16921),
        ('null-lhs-comparison', 'a < x * x', 16921),
    ] for jit in (False, True)
])
def test_skipped_ansi_overflow(expr, jit):
    rows = [(True, 48000, 48000, None), (False, 3, None, 1), (None, 1, None, 2),
            (None, None, None, None)]
    _compare(lambda spark: _rows(spark, 'p boolean, x int, c int, a int', rows).selectExpr(expr), jit)


@pytest.mark.xfail(strict=True, reason=_issue(16920))
def test_skipped_later_assertion():
    expr = "CASE WHEN x = 0 THEN 'zero' WHEN assert_true(x > 0) IS NULL THEN 'pos' END"
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x int', [(0,), (5,), (20,)]).selectExpr(expr),
        conf=ansi_disabled_conf)


@pytest.mark.parametrize('jit', _jit_modes(16920))
def test_skipped_later_predicate(jit):
    expr = 'CASE WHEN x = 0 THEN -1 WHEN 10 / x > 1 THEN 1 ELSE 2 END'
    _compare(lambda spark: _rows(spark, 'x int', [(0,), (5,), (20,)]).selectExpr(expr), jit)


@pytest.mark.xfail(strict=True, reason=_issue(16921))
def test_null_lhs_skips_ansi_cast():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, s string', [(None, 'bad'), (1, '2')])
        .selectExpr('a + CAST(s AS INT)'), conf=ansi_enabled_conf)


@pytest.mark.parametrize('jit', _jit_modes(16989))
@pytest.mark.parametrize('condition', [
    'd <> 0 AND n / d > 1 AND n / d < 20',
    'd = 0 OR (n / d > 1 AND n / d < 20)',
])
def test_filter_repeated_guarded_division(condition, jit):
    _compare(
        lambda spark: _rows(spark, 'n long, d long', [(1, 0), (20, 2), (1, 2)]).where(condition),
        jit, {**ansi_enabled_conf, 'spark.rapids.sql.tiered.project.enabled': 'true'}, 'GpuFilterExec')


@pytest.mark.parametrize('multi_output', ['true', 'false'])
def test_jit_branch_scoped_cse(multi_output):
    # The same product is absent, used by only the first output, then only the second.
    rows = [(False, None, 48000), (True, False, 3), (None, True, 4), (True, True, None)]
    _compare(lambda spark: _rows(spark, 'p boolean, q boolean, x int', rows).selectExpr(
        'IF(p, x * x, x)', 'CASE WHEN q THEN x * x END'), True,
        {**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitMultiOutputEnabled': multi_output})


@pytest.mark.parametrize('tiered', ['true', 'false'])
def test_jit_project_shared_nullable_operand(tiered):
    # Unlike IF branches, both right operands participate in Spark's Project CSE.
    # When CSE is enabled Spark computes x*x before checking whether a is null.
    def project(spark):
        return _rows(spark, 'a int, x int', [(None, 48000), (3, 4)]).selectExpr(
            'a + x * x', 'a - x * x')

    conf = {**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'true',
            'spark.rapids.sql.tiered.project.enabled': tiered}
    _compare(project, True, {**conf, 'spark.sql.subexpressionElimination.enabled': 'false'})
    assert_gpu_and_cpu_error(lambda spark: project(spark).collect(),
                             {**conf, 'spark.sql.subexpressionElimination.enabled': 'true'},
                             'ArithmeticException' if is_before_spark_340() else '[ARITHMETIC_OVERFLOW]')


def test_jit_dynamic_in_preserves_list_order():
    # #15730: NULL search values skip the list. A NULL candidate does not end the search.
    rows = [(2, 2, 48000), (None, 1, 48000), (4, 1, 48000),
            (9, None, 3), (8, None, 3), (8, 2, 3)]
    _compare(lambda spark: _rows(spark, 'a int, b int, x int', rows)
             .selectExpr('a IN (b, 4, x * x)'), True)


def _assert_jit_error(build, error):
    # The first bad value must be skipped, the last must still raise a Spark exception.
    rows = [(False, False, 48000, 0, 0), (True, False, 3, None, 2), (False, True, 50000, None, 0)]
    errors = []

    def collect(spark):
        df = _rows(spark, 'p boolean, q boolean, x int, c int, d int', rows)
        try:
            return build(df).collect()
        except Exception as exc:
            errors.append(str(exc))
            raise

    assert_gpu_and_cpu_error(collect,
                             {**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'true',
                              'spark.sql.pyspark.jvmStacktrace.enabled': 'true'},
                             'ArithmeticException' if is_before_spark_340() else f'[{error}]')
    # Failed tasks do not publish SQL metrics. The suppressed native exception proves the
    # failure came from JIT, not a regular GPU or CPU expression with the same error class.
    assert 'CudfEvaluationException' in errors[1]
    if not is_before_spark_340():
        # Include the expression and the caret span, not just the line and column.
        context = re.compile(r'== SQL ?\(.*?\) ==\n.*\n *\^+')
        cpu, gpu = (context.search(text) for text in errors)
        assert cpu and gpu and cpu.group() == gpu.group(), errors


@pytest.mark.parametrize('exprs,error', [
    (['IF(p, x * x, x)', 'IF(q, x * x, x)'], 'ARITHMETIC_OVERFLOW'),
    (['coalesce(c, x * x)'], 'ARITHMETIC_OVERFLOW'),
    (['CASE WHEN NOT q THEN 0 WHEN 1 / d > 0 THEN 1 ELSE 2 END'], 'DIVIDE_BY_ZERO'),
    (['q AND 10 DIV d > 0'], 'DIVIDE_BY_ZERO'),
    (['q AND x * x > 0'], 'ARITHMETIC_OVERFLOW'),
    (['IF(q, CAST(x AS DECIMAL(2,0)), NULL)'], 'NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION'
     if is_spark_400_or_later() else 'NUMERIC_VALUE_OUT_OF_RANGE'),
    # A later literal match cannot move before a candidate that must be evaluated.
    (['d IN (c, x * x, 0)'], 'ARITHMETIC_OVERFLOW'),
])
def test_jit_selected_error(exprs, error):
    _assert_jit_error(lambda df: df.selectExpr(*exprs), error)


def test_jit_selected_filter_error():
    _assert_jit_error(lambda df: df.where('q AND 10 / d > 1 AND 10 / d < 20'), 'DIVIDE_BY_ZERO')


def test_jit_dropna_evaluates_required_operand():
    _assert_jit_error(lambda df: df.selectExpr('c', 'x * x AS b').dropna(thresh=1).select('c'),
                      'ARITHMETIC_OVERFLOW')


class _UnexpectedSideEffectTag(AssertionError):
    pass


@pytest.mark.parametrize('sql,expected', [
    ('x & y', False),
    ('x + y', True),
    *[pytest.param(sql, False, marks=pytest.mark.xfail(
        strict=True, raises=_UnexpectedSideEffectTag, reason=_issue(issue)))
      for sql, issue in [('d + e', 11171), ('floor(d)', 16981), ('ceil(d)', 16981),
                         ('a + b', 16981), ('a - b', 16981)]],
])
def test_ansi_side_effect_tag(sql, expected):
    # #11171 and #16981 are planning regressions, not wrong query results. Check the tag
    # that drives IF's filter/gather decision, without making a timing assertion in CI.
    if is_before_spark_340() and sql in ('a + b', 'a - b'):
        pytest.skip('Spark 3.3 handles decimal overflow in a separate CheckOverflow')
    schema = 'x int, y int, d double, e double, a decimal(9,2), b decimal(9,2)'
    rows = [(3, 2, 1.2, 3.4, Decimal('1.25'), Decimal('2.50')), (None,) * 6]
    tags = []

    def record_tag(_, plan):
        for node in collect_plan_nodes(plan, include_wrapped=True):
            if node.getClass().getSimpleName() == 'GpuProjectExec':
                tags.append(node.projectList().apply(0).child().hasSideEffects())

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _rows(spark, schema, rows).selectExpr(f'{sql} AS result'),
        exist_classes='GpuProjectExec', non_exist_classes='GpuCpuBridgeExpression',
        conf={**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'false'},
        gpu_plan_assertion=record_tag)
    assert len(tags) == 1, tags
    if tags[0] != expected:
        raise _UnexpectedSideEffectTag(f'{sql}: expected hasSideEffects={expected}, got {tags[0]}')


@pytest.mark.xfail(strict=True, reason=_issue(16531))
@pytest.mark.parametrize('function', ['to_timestamp', 'unix_timestamp', 'to_unix_timestamp'])
def test_skipped_time_parser_disagreement(function):
    # Legacy accepts the trailing characters; CORRECTED rejects them even without ANSI.
    rows = [(True, '2024-05-06'), (False, '2024-05-06xxx'), (None, '2024-05-06xxx')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, s string', rows)
        .selectExpr(f"IF(p, {function}(s, 'yyyy-MM-dd'), NULL)"),
        conf={**ansi_disabled_conf, 'spark.sql.legacy.timeParserPolicy': 'EXCEPTION'})


@pytest.mark.xfail(strict=True, reason=_issue(16952))
@pytest.mark.parametrize('expr', [
    "IF(x <> 0, INTERVAL '1' DAY / x, NULL)",
    "IF(x = 0, map_from_arrays(array(x, 1), array('a', 'b')), NULL)",
    "IF(x = 0, map_from_entries(array(struct(x AS k, 'a'), struct(1 AS k, 'b'))), NULL)",
    "IF(x = 0, str_to_map(s), NULL)",
])
def test_skipped_errors_without_ansi(expr):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x int, s string', [(0, 'a:1,b:2'), (1, 'a:1,a:2')])
        .selectExpr(expr), conf={**ansi_disabled_conf, 'spark.sql.mapKeyDedupPolicy': 'EXCEPTION'})


@pytest.mark.parametrize('jit', [False, True], ids=['regular', 'jit'])
def test_skipped_ansi_decimal_cast(jit):
    # #16953: tagging the cast as fallible also fixes the regular filter/gather path.
    rows = [(False, 2147483647), (True, 5), (True, -99), (True, None), (None, 100)]
    _compare(lambda spark: _rows(spark, 'p boolean, x int', rows)
             .selectExpr('IF(p, CAST(x AS DECIMAL(2,0)), NULL)'), jit)


@pytest.mark.xfail(strict=True, reason=_issue(16953))
@pytest.mark.parametrize('expr', [
    'CAST(array(s) AS ARRAY<INT>)',
    "CAST(named_struct('a', s) AS STRUCT<a:INT>)",
    'round(x, -1)',
    'conv(h, 16, 10)',
    pytest.param("parse_url(u, 'HOST')", marks=pytest.mark.skipif(
        is_before_spark_340(), reason='ANSI parse_url requires Spark 3.4')),
])
def test_skipped_ansi_conversion(expr):
    rows = [(False, 2147483647, 'bad', 'FFFFFFFFFFFFFFFFFFFFFF', 'bad url'),
            (True, 5, '7', 'FF', 'https://example.com')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, x int, s string, h string, u string', rows)
        .selectExpr(f'IF(p, {expr}, NULL)'), conf=ansi_enabled_conf)


@pytest.mark.xfail(strict=True, reason=_issue(17660))
def test_nanvl_skips_ansi_cast():
    rows = [(0.0, 'bad'), (float('nan'), '2.0'), (None, 'bad')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x double, s string', rows)
        .selectExpr('nanvl(x, CAST(s AS DOUBLE))'),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.castStringToFloat.enabled': 'true'})


@pytest.mark.parametrize('jit', _jit_modes(17336))
def test_dropna_stops_at_threshold(jit):
    _compare(
        lambda spark: _rows(spark, 'a int, x int', [(1, 48000), (None, 3), (None, None)])
        .selectExpr('a', 'x * x AS b').dropna(thresh=1).select('a'), jit, operator='GpuFilterExec')


@pytest.mark.xfail(strict=True, reason=_issue(16923))
@pytest.mark.parametrize('expr', [
    'IF(id % 2 = 0, monotonically_increasing_id(), -1L)',
    'CASE WHEN id % 2 = 0 THEN rand(42) ELSE -1D END',
])
def test_state_advances_only_for_selected_rows(expr):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(0, 6, 1, 1).selectExpr('id', expr), conf=ansi_disabled_conf)


@pytest.mark.parametrize('expr,rows', [
    pytest.param('exists(xs, x -> 10 DIV x > 1)', [([5, 0],), ([20],)],
                 marks=pytest.mark.xfail(strict=True, reason=_issue(16916)), id='exists'),
    pytest.param('aggregate(xs, false, (acc, x) -> acc OR x * x > 100)',
                 [([11, 48000],), ([3],)],
                 marks=pytest.mark.xfail(strict=True, reason=_issue(16954)), id='aggregate-or'),
    pytest.param('aggregate(xs, true, (acc, x) -> acc AND x * x < 100)',
                 [([11, 48000],), ([3],)],
                 marks=pytest.mark.xfail(strict=True, reason=_issue(16954)), id='aggregate-and'),
    pytest.param('aggregate(xs, 0D, (acc, x) -> acc + x * x)',
                 [([None, 48000],), ([3],)],
                 marks=pytest.mark.xfail(strict=True, reason=_issue(16954)), id='aggregate-null'),
])
def test_lambda_skips_later_elements(expr, rows):
    # A nullable element type makes boolean array aggregates fall back to the CPU.
    contains_null = any(None in xs for xs, in rows)
    schema = StructType([StructField('xs', ArrayType(IntegerType(), contains_null))])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, schema, rows).selectExpr(expr),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.variableFloatAgg.enabled': 'true'})


@pytest.mark.xfail(strict=True, reason=_issue(16955))
@pytest.mark.parametrize('expr,partitions', [
    ('first(id) FILTER (WHERE id > 3), last(id) FILTER (WHERE id < 90)', 1),
    ('sum(CAST(id AS DECIMAL(10,2))) FILTER (WHERE id >= 50)', 2),
    ('percentile(id, 0.5, IF(id < 50, -1L, 1L)) FILTER (WHERE id >= 50)', 2),
])
def test_filter_excludes_rows_from_aggregate(expr, partitions):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f'SELECT {expr} FROM range(0, 100, 1, {partitions})'),
        conf=ansi_disabled_conf)


@pytest.mark.xfail(strict=True, reason=_issue(16742))
def test_empty_build_side_skips_join_condition():
    def join(spark):
        left = _rows(spark, 'a int', [(10,)])
        right = _rows(spark, 'b int', [])
        condition = f.size(f.sequence(left.a, f.lit(9), f.lit(1))) > left.a
        return left.join(f.broadcast(right), condition, 'left_anti')

    assert_gpu_and_cpu_are_equal_collect(
        join, conf={'spark.sql.adaptive.enabled': 'false',
                    'spark.sql.constraintPropagation.enabled': 'false'})
