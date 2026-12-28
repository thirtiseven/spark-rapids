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

from asserts import assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error
from data_gen import ansi_disabled_conf, ansi_enabled_conf
from spark_session import is_before_spark_340


def _rows(spark, schema, rows):
    # Keep skipped and selected rows in one batch, out of Catalyst's local-relation folding.
    return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)


@pytest.mark.parametrize('expr', [
    pytest.param('coalesce(x, x * x)', id='coalesce'),
    pytest.param('coalesce(c, x * x)', id='coalesce-mixed'),
    pytest.param('CASE WHEN p THEN 1 WHEN x * x > 1 THEN 2 ELSE 3 END',
                 id='later-when'),
    pytest.param('CASE WHEN p THEN NULL WHEN x * x > 1 THEN 2 ELSE 3 END',
                 id='matched-null'),
    'a + x * x', 'a - x * x', 'a * (x * x)', 'a < x * x', 'a & (x * x)',
    'x * x DIV a', 'x * x / a', 'x * x % a', 'pmod(x * x, a)',
])
def test_skipped_ansi_overflow(expr):
    rows = [(True, 48000, 48000, None), (False, 3, None, 1), (None, 1, None, 2),
            (None, None, None, None)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, x int, c int, a int', rows).selectExpr(expr),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'false'})


@pytest.mark.parametrize('expr,conf', [
    ("CASE WHEN x = 0 THEN 'zero' WHEN assert_true(x > 0) IS NULL THEN 'pos' END",
     ansi_disabled_conf),
    ('CASE WHEN x = 0 THEN -1 WHEN 10 / x > 1 THEN 1 ELSE 2 END', ansi_enabled_conf),
])
def test_skipped_later_predicate(expr, conf):
    # Spark 3.5 embeds expression IDs in the default column name for assert_true.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x int', [(0,), (5,), (20,)]).selectExpr(expr + ' AS result'),
        conf=conf)


def test_null_lhs_skips_ansi_cast():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, s string', [(None, 'bad'), (1, '2')])
        .selectExpr('a + CAST(s AS INT)'), conf=ansi_enabled_conf)


@pytest.mark.parametrize('expr', [
    'IF(a IS NULL, x * x, 0)', 'coalesce(a, x * x)', 'a <=> x * x', 'x * x + a',
    'CASE WHEN a = 1 THEN 1 WHEN x * x > 0 THEN 2 ELSE 3 END',
    'x * x DIV coalesce(a, 0)',
])
def test_selected_ansi_overflow(expr):
    def collect(spark):
        return _rows(spark, 'a int, x int', [(1, 2), (None, 48000)]).selectExpr(expr).collect()

    assert_gpu_and_cpu_error(collect, ansi_enabled_conf,
                             'ArithmeticException' if is_before_spark_340() else '[ARITHMETIC_OVERFLOW]')


def test_legacy_zero_skips_dividend():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, x int', [(0, 2), (2, 8)])
        .selectExpr("IF(a = 0, raise_error('bad'), x) DIV a"), conf=ansi_disabled_conf)


@pytest.mark.parametrize('tiered', ['true', 'false'])
@pytest.mark.parametrize('native', ['true', 'false'])
@pytest.mark.parametrize('outputs', [
    ['a + x * x', 'a - x * x'],
    ['a IS NOT NULL AND x * x > 0 AND x * x < 10'],
])
def test_project_eager_cse(tiered, native, outputs):
    def project(spark):
        return _rows(spark, 'a int, x int', [(None, 48000), (2, 3)]).selectExpr(*outputs)

    conf = {**ansi_enabled_conf, 'spark.rapids.sql.tiered.project.enabled': tiered,
            'spark.rapids.sql.expression.native.enabled': native,
            'spark.sql.subexpressionElimination.skipForShortcutExpr': 'false'}
    assert_gpu_and_cpu_are_equal_collect(
        project, conf={**conf, 'spark.sql.subexpressionElimination.enabled': 'false'})
    # Spark Project (unlike Filter) can compute the common x*x before the null check.
    assert_gpu_and_cpu_error(
        lambda spark: project(spark).collect(),
        {**conf, 'spark.sql.subexpressionElimination.enabled': 'true'},
        'ArithmeticException' if is_before_spark_340() else '[ARITHMETIC_OVERFLOW]')


@pytest.mark.parametrize('function', ['to_timestamp', 'unix_timestamp', 'to_unix_timestamp'])
def test_skipped_time_parser_disagreement(function):
    # Legacy accepts the trailing characters; CORRECTED rejects them even without ANSI.
    rows = [(True, '2024-05-06'), (False, '2024-05-06xxx'), (None, '2024-05-06xxx')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'p boolean, s string', rows)
        .selectExpr(f"IF(p, {function}(s, 'yyyy-MM-dd'), NULL)"),
        conf={**ansi_disabled_conf, 'spark.sql.legacy.timeParserPolicy': 'EXCEPTION'})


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


def test_nanvl_skips_ansi_cast():
    rows = [(0.0, 'bad'), (float('nan'), '2.0'), (None, 'bad')]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'x double, s string', rows)
        .selectExpr('nanvl(x, CAST(s AS DOUBLE))'),
        conf={**ansi_enabled_conf, 'spark.rapids.sql.castStringToFloat.enabled': 'true'})


def test_dropna_stops_at_threshold():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, x int', [(1, 48000), (None, 3), (None, None)])
        .selectExpr('a', 'x * x AS b').dropna(thresh=1).select('a'), conf=ansi_enabled_conf)


@pytest.mark.parametrize('expr', [
    'IF(id % 2 = 0, monotonically_increasing_id(), -1L)',
    'CASE WHEN id % 2 = 0 THEN rand(42) ELSE -1D END',
])
def test_state_advances_only_for_selected_rows(expr):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(0, 6, 1, 1).selectExpr('id', expr), conf=ansi_disabled_conf)


def test_dropna_threshold_does_not_count_nan_or_null():
    rows = [(1, 2.0, 48000), (1, float('nan'), 2), (None, 1.0, 3), (None, None, 4)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _rows(spark, 'a int, b double, x int', rows)
        .selectExpr('a', 'b', 'x * x AS c').dropna(thresh=2).select('a', 'b'),
        conf=ansi_enabled_conf)


def test_percentile_filter_skips_negative_frequencies():
    expr = 'percentile(id, 0.5, IF(id < 50, -1L, 1L)) FILTER (WHERE id >= 50)'
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f'SELECT {expr} FROM range(0, 100, 1, 2)'),
        conf=ansi_disabled_conf)
