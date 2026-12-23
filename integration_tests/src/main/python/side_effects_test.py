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

import pytest
import pyspark.sql.functions as f
from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType

from asserts import assert_gpu_and_cpu_are_equal_collect
from data_gen import ansi_disabled_conf, ansi_enabled_conf
from spark_session import is_before_spark_340


def _issue(number):
    return pytest.mark.xfail(strict=True, reason=f'https://github.com/NVIDIA/cudf-spark/issues/{number}')


def _rows(spark, schema, rows):
    # Keep skipped and selected rows in one batch, out of Catalyst's local-relation folding.
    return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)


@pytest.mark.parametrize('expr', [
    pytest.param('coalesce(x, x * x)', marks=_issue(16508), id='coalesce'),
    pytest.param('coalesce(c, x * x)', marks=_issue(16508), id='coalesce-mixed'),
    pytest.param('CASE WHEN p THEN 1 WHEN x * x > 1 THEN 2 ELSE 3 END',
                 marks=_issue(16920), id='later-when'),
    pytest.param('a + x * x', marks=_issue(16921), id='null-lhs-add'),
    pytest.param('a < x * x', marks=_issue(16921), id='null-lhs-comparison'),
])
def test_skipped_ansi_overflow(expr):
    rows = [(True, 48000, 48000, None), (False, 3, None, 1), (None, 1, None, 2),
            (None, None, None, None)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, x int, c int, a int', rows).selectExpr(expr),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'false'})


@_issue(16920)
@pytest.mark.parametrize('expr,conf', [
    ("CASE WHEN x = 0 THEN 'zero' WHEN assert_true(x > 0) IS NULL THEN 'pos' END",
     ansi_disabled_conf),
    ('CASE WHEN x = 0 THEN -1 WHEN 10 / x > 1 THEN 1 ELSE 2 END', ansi_enabled_conf),
])
def test_skipped_later_predicate(expr, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x int', [(0,), (5,), (20,)]).selectExpr(expr), conf=conf)


@_issue(16921)
def test_null_lhs_skips_ansi_cast():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, s string', [(None, 'bad'), (1, '2')])
        .selectExpr('a + CAST(s AS INT)'), conf=ansi_enabled_conf)


@_issue(16989)
@pytest.mark.parametrize('condition', [
    'd <> 0 AND n / d > 1 AND n / d < 20',
    'd = 0 OR (n / d > 1 AND n / d < 20)',
])
def test_filter_repeated_guarded_division(condition):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'n long, d long', [(1, 0), (20, 2), (1, 2)]).where(condition),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.tiered.project.enabled': 'true'})


@_issue(16531)
@pytest.mark.parametrize('function', ['to_timestamp', 'unix_timestamp', 'to_unix_timestamp'])
def test_skipped_time_parser_disagreement(function):
    # Legacy accepts the trailing characters; CORRECTED rejects them even without ANSI.
    rows = [(True, '2024-05-06'), (False, '2024-05-06xxx'), (None, '2024-05-06xxx')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, s string', rows)
        .selectExpr(f"IF(p, {function}(s, 'yyyy-MM-dd'), NULL)"),
        conf={**ansi_disabled_conf, 'spark.sql.legacy.timeParserPolicy': 'EXCEPTION'})


@_issue(16952)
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


@_issue(16953)
@pytest.mark.parametrize('expr', [
    'CAST(x AS DECIMAL(2,0))',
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


@_issue(17660)
def test_nanvl_skips_ansi_cast():
    rows = [(0.0, 'bad'), (float('nan'), '2.0'), (None, 'bad')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x double, s string', rows)
        .selectExpr('nanvl(x, CAST(s AS DOUBLE))'),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.castStringToFloat.enabled': 'true'})


@_issue(17336)
def test_dropna_stops_at_threshold():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, x int', [(1, 48000), (None, 3), (None, None)])
        .selectExpr('a', 'x * x AS b').dropna(thresh=1).select('a'), conf=ansi_enabled_conf)


@_issue(16923)
@pytest.mark.parametrize('expr', [
    'IF(id % 2 = 0, monotonically_increasing_id(), -1L)',
    'CASE WHEN id % 2 = 0 THEN rand(42) ELSE -1D END',
])
def test_state_advances_only_for_selected_rows(expr):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(0, 6, 1, 1).selectExpr('id', expr), conf=ansi_disabled_conf)


@pytest.mark.parametrize('expr,rows', [
    pytest.param('exists(xs, x -> 10 DIV x > 1)', [([5, 0],), ([20],)],
                 marks=_issue(16916), id='exists'),
    pytest.param('aggregate(xs, false, (acc, x) -> acc OR x * x > 100)',
                 [([11, 48000],), ([3],)], marks=_issue(16954), id='aggregate-or'),
    pytest.param('aggregate(xs, true, (acc, x) -> acc AND x * x < 100)',
                 [([11, 48000],), ([3],)], marks=_issue(16954), id='aggregate-and'),
    pytest.param('aggregate(xs, 0D, (acc, x) -> acc + x * x)',
                 [([None, 48000],), ([3],)], marks=_issue(16954), id='aggregate-null'),
])
def test_lambda_skips_later_elements(expr, rows):
    # A nullable element type makes boolean array aggregates fall back to the CPU.
    contains_null = any(None in xs for xs, in rows)
    schema = StructType([StructField('xs', ArrayType(IntegerType(), contains_null))])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, schema, rows).selectExpr(expr),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.variableFloatAgg.enabled': 'true'})


@_issue(16955)
@pytest.mark.parametrize('expr,partitions', [
    ('first(id) FILTER (WHERE id > 3), last(id) FILTER (WHERE id < 90)', 1),
    ('sum(CAST(id AS DECIMAL(10,2))) FILTER (WHERE id >= 50)', 2),
    ('percentile(id, 0.5, IF(id < 50, -1L, 1L)) FILTER (WHERE id >= 50)', 2),
])
def test_filter_excludes_rows_from_aggregate(expr, partitions):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f'SELECT {expr} FROM range(0, 100, 1, {partitions})'),
        conf=ansi_disabled_conf)


@_issue(16742)
def test_empty_build_side_skips_join_condition():
    def join(spark):
        left = _rows(spark, 'a int', [(10,)])
        right = _rows(spark, 'b int', [])
        condition = f.size(f.sequence(left.a, f.lit(9), f.lit(1))) > left.a
        return left.join(f.broadcast(right), condition, 'left_anti')

    assert_gpu_and_cpu_are_equal_collect(
        join, conf={'spark.sql.adaptive.enabled': 'false',
                    'spark.sql.constraintPropagation.enabled': 'false'})
