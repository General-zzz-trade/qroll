"""Tests for C++ cross-sectional features: momentum_rank, rolling_beta, relative_strength."""
from __future__ import annotations

import math
import random

import pytest

NAN = float("nan")

try:
    from qroll._qroll import (
        cpp_momentum_rank,
        cpp_rolling_beta,
        cpp_relative_strength,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


def _isnan(v):
    return isinstance(v, float) and math.isnan(v)


# ---------------------------------------------------------------------------
# Momentum Rank
# ---------------------------------------------------------------------------
class TestCppMomentumRank:
    def test_basic_ranking(self):
        T = 5
        matrix = [
            [0.01] * T,
            [0.02] * T,
            [0.03] * T,
        ]
        result = cpp_momentum_rank(matrix, lookback=3)
        assert len(result) == 3
        assert len(result[0]) == T
        for m in range(3):
            for t in range(3):
                assert _isnan(result[m][t])
        for t in [3, 4]:
            assert result[0][t] == pytest.approx(0.0)
            assert result[1][t] == pytest.approx(0.5)
            assert result[2][t] == pytest.approx(1.0)

    def test_two_symbols(self):
        matrix = [
            [0.05, 0.05, 0.05],
            [-0.01, -0.01, -0.01],
        ]
        result = cpp_momentum_rank(matrix, lookback=2)
        assert result[0][2] == pytest.approx(1.0)
        assert result[1][2] == pytest.approx(0.0)

    def test_with_nan_values(self):
        matrix = [
            [0.01, NAN, 0.01, 0.01, 0.01],
            [0.02, 0.02, 0.02, 0.02, 0.02],
        ]
        result = cpp_momentum_rank(matrix, lookback=3)
        assert not _isnan(result[0][3])
        assert not _isnan(result[1][3])

    def test_too_many_nans(self):
        matrix = [
            [NAN, NAN, NAN, 0.01, 0.01],
            [0.02, 0.02, 0.02, 0.02, 0.02],
        ]
        result = cpp_momentum_rank(matrix, lookback=4)
        assert not _isnan(result[0][4])

    def test_single_valid_symbol(self):
        matrix = [
            [NAN] * 5,
            [0.01] * 5,
        ]
        result = cpp_momentum_rank(matrix, lookback=3)
        assert _isnan(result[0][3])
        assert _isnan(result[1][3])

    def test_empty_input(self):
        result = cpp_momentum_rank([], lookback=3)
        assert result == []

    def test_invalid_lookback(self):
        with pytest.raises(Exception):
            cpp_momentum_rank([[0.01]], lookback=0)
        with pytest.raises(Exception):
            cpp_momentum_rank([[0.01]], lookback=-1)


# ---------------------------------------------------------------------------
# Rolling Beta
# ---------------------------------------------------------------------------
class TestCppRollingBeta:
    def test_perfect_correlation(self):
        n = 100
        market = [0.01 * (i % 5 - 2) for i in range(n)]
        asset = [2 * m for m in market]
        result = cpp_rolling_beta(asset, market, window=20)
        assert _isnan(result[18])
        for i in range(30, n):
            assert not _isnan(result[i])
            assert result[i] == pytest.approx(2.0, abs=0.01), f"mismatch at {i}"

    def test_negative_beta(self):
        n = 100
        market = [0.01 * (i % 7 - 3) for i in range(n)]
        asset = [-m for m in market]
        result = cpp_rolling_beta(asset, market, window=20)
        for i in range(30, n):
            assert result[i] == pytest.approx(-1.0, abs=0.01)

    def test_zero_market_variance(self):
        asset = [0.01] * 50
        market = [0.0] * 50
        result = cpp_rolling_beta(asset, market, window=10)
        for v in result:
            assert _isnan(v)

    def test_with_nans(self):
        n = 60
        market = [0.01 * (i % 5 - 2) for i in range(n)]
        asset = [1.5 * m for m in market]
        asset_opt = [NAN if i % 10 == 0 else a for i, a in enumerate(asset)]
        result = cpp_rolling_beta(asset_opt, market, window=20)
        non_nan = [v for v in result if not _isnan(v)]
        assert len(non_nan) > 0

    def test_invalid_window(self):
        with pytest.raises(Exception):
            cpp_rolling_beta([0.01], [0.01], 0)


# ---------------------------------------------------------------------------
# Relative Strength
# ---------------------------------------------------------------------------
class TestCppRelativeStrength:
    def test_equal_returns(self):
        rets = [0.01, 0.02, -0.01, 0.015, 0.005]
        result = cpp_relative_strength(rets, rets, window=3)
        assert _isnan(result[0])
        assert _isnan(result[1])
        assert result[2] == pytest.approx(1.0)
        assert result[3] == pytest.approx(1.0)
        assert result[4] == pytest.approx(1.0)

    def test_outperformance(self):
        target = [0.02, 0.02, 0.02, 0.02]
        benchmark = [0.01, 0.01, 0.01, 0.01]
        result = cpp_relative_strength(target, benchmark, window=3)
        assert not _isnan(result[2])
        assert result[2] > 1.0

    def test_underperformance(self):
        target = [-0.01, -0.01, -0.01, -0.01]
        benchmark = [0.01, 0.01, 0.01, 0.01]
        result = cpp_relative_strength(target, benchmark, window=3)
        assert not _isnan(result[2])
        assert result[2] < 1.0

    def test_nan_in_window(self):
        target = [0.01, NAN, 0.01, 0.01]
        benchmark = [0.01, 0.01, 0.01, 0.01]
        result = cpp_relative_strength(target, benchmark, window=3)
        assert _isnan(result[2])
        assert _isnan(result[3])

    def test_zero_benchmark_cumret(self):
        target = [0.01, 0.01, 0.01]
        benchmark = [-1.0, 0.01, 0.01]
        result = cpp_relative_strength(target, benchmark, window=3)
        assert _isnan(result[2])

    def test_invalid_window(self):
        with pytest.raises(Exception):
            cpp_relative_strength([0.01], [0.01], 0)
