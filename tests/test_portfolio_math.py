"""Tests for C++ portfolio math: covariance, correlation, portfolio variance."""
from __future__ import annotations

import math
import random

import pytest

try:
    from qroll._qroll import (
        cpp_sample_covariance,
        cpp_ewma_covariance,
        cpp_rolling_correlation,
        cpp_portfolio_variance,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


# ---------------------------------------------------------------------------
# Sample Covariance
# ---------------------------------------------------------------------------
class TestCppSampleCovariance:
    def test_identity(self):
        random.seed(42)
        n = 10000
        matrix = [
            [random.gauss(0, 1) for _ in range(n)],
            [random.gauss(0, 1) for _ in range(n)],
        ]
        cov = cpp_sample_covariance(matrix)
        assert cov[0][0] == pytest.approx(1.0, abs=0.05)
        assert cov[1][1] == pytest.approx(1.0, abs=0.05)
        assert abs(cov[0][1]) < 0.05
        assert cov[0][1] == pytest.approx(cov[1][0])

    def test_perfect_correlation(self):
        x = [float(i) for i in range(100)]
        matrix = [x, [2 * v for v in x]]
        cov = cpp_sample_covariance(matrix)
        assert cov[0][1] == pytest.approx(2 * cov[0][0], rel=1e-10)

    def test_symmetry(self):
        random.seed(1)
        M = 5
        matrix = [[random.gauss(0, 1) for _ in range(50)] for _ in range(M)]
        cov = cpp_sample_covariance(matrix)
        for i in range(M):
            for j in range(M):
                assert cov[i][j] == pytest.approx(cov[j][i], rel=1e-12)

    def test_empty(self):
        assert cpp_sample_covariance([]) == []

    def test_single_obs(self):
        cov = cpp_sample_covariance([[1.0], [2.0]])
        assert cov[0][0] == 0.0
        assert cov[0][1] == 0.0


# ---------------------------------------------------------------------------
# EWMA Covariance
# ---------------------------------------------------------------------------
class TestCppEwmaCovariance:
    def test_basic(self):
        random.seed(42)
        matrix = [[random.gauss(0, 1) for _ in range(100)] for _ in range(3)]
        cov = cpp_ewma_covariance(matrix, 0.06)
        assert len(cov) == 3
        for i in range(3):
            assert cov[i][i] > 0

    def test_symmetry(self):
        random.seed(2)
        matrix = [[random.gauss(0, 1) for _ in range(50)] for _ in range(5)]
        cov = cpp_ewma_covariance(matrix, 0.1)
        for i in range(5):
            for j in range(5):
                assert cov[i][j] == pytest.approx(cov[j][i], rel=1e-12)

    def test_empty(self):
        assert cpp_ewma_covariance([], 0.1) == []


# ---------------------------------------------------------------------------
# Rolling Correlation
# ---------------------------------------------------------------------------
class TestCppRollingCorrelation:
    def test_self_correlation(self):
        matrix = [[1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]]
        corr = cpp_rolling_correlation(matrix, 5)
        assert corr[0][0] == pytest.approx(1.0)
        assert corr[1][1] == pytest.approx(1.0)

    def test_perfect_negative(self):
        x = [float(i) for i in range(20)]
        matrix = [x, [-v for v in x]]
        corr = cpp_rolling_correlation(matrix, 20)
        assert corr[0][1] == pytest.approx(-1.0, abs=1e-10)

    def test_perfect_positive(self):
        x = [float(i) for i in range(20)]
        matrix = [x, [2 * v + 3 for v in x]]
        corr = cpp_rolling_correlation(matrix, 20)
        assert corr[0][1] == pytest.approx(1.0, abs=1e-10)

    def test_symmetry(self):
        random.seed(3)
        matrix = [[random.gauss(0, 1) for _ in range(60)] for _ in range(5)]
        corr = cpp_rolling_correlation(matrix, 60)
        for i in range(5):
            for j in range(5):
                assert corr[i][j] == pytest.approx(corr[j][i], rel=1e-12)

    def test_window_slicing(self):
        random.seed(10)
        x = [float(i) for i in range(50)] + [random.gauss(0, 1) for _ in range(10)]
        y = [float(i) for i in range(50)] + [random.gauss(0, 1) for _ in range(10)]
        corr = cpp_rolling_correlation([x, y], 10)
        assert abs(corr[0][1]) < 0.9

    def test_invalid_window(self):
        with pytest.raises(Exception):
            cpp_rolling_correlation([[1.0]], 0)


# ---------------------------------------------------------------------------
# Portfolio Variance
# ---------------------------------------------------------------------------
class TestCppPortfolioVariance:
    def test_equal_weight(self):
        cov = [[0.04, 0.0], [0.0, 0.04]]
        weights = [0.5, 0.5]
        var = cpp_portfolio_variance(weights, cov)
        assert var == pytest.approx(0.02)

    def test_single_asset(self):
        cov = [[0.09]]
        var = cpp_portfolio_variance([1.0], cov)
        assert var == pytest.approx(0.09)

    def test_correlated(self):
        cov = [[0.04, 0.04], [0.04, 0.04]]
        var = cpp_portfolio_variance([0.5, 0.5], cov)
        assert var == pytest.approx(0.04)

    def test_empty(self):
        assert cpp_portfolio_variance([], []) == 0.0
