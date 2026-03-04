"""Tests for C++ factor model math: exposures, factor model covariance, specific risk."""
from __future__ import annotations

import random

import pytest

try:
    from qroll._qroll import (
        cpp_compute_exposures,
        cpp_factor_model_covariance,
        cpp_estimate_specific_risk,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


# ---------------------------------------------------------------------------
# Compute Exposures (batch beta)
# ---------------------------------------------------------------------------
class TestCppComputeExposures:
    def test_perfect_beta(self):
        T = 200
        random.seed(42)
        factor = [random.gauss(0, 0.01) for _ in range(T)]
        asset = [2 * f for f in factor]
        result = cpp_compute_exposures([asset], [factor])
        assert result[0][0] == pytest.approx(2.0, abs=0.01)

    def test_zero_variance_factor(self):
        asset = [0.01] * 50
        factor = [0.0] * 50
        result = cpp_compute_exposures([asset], [factor])
        assert result[0][0] == 0.0

    def test_multiple_assets_factors(self):
        random.seed(1)
        T = 1000
        f0 = [random.gauss(0, 0.01) for _ in range(T)]
        f1 = [random.gauss(0, 0.01) for _ in range(T)]
        f2 = [random.gauss(0, 0.01) for _ in range(T)]
        factors = [f0, f1, f2]
        assets = [
            [1.5 * f0[t] + random.gauss(0, 0.001) for t in range(T)],
            [2.0 * f2[t] + random.gauss(0, 0.001) for t in range(T)],
        ]
        result = cpp_compute_exposures(assets, factors)
        assert len(result) == 2
        assert len(result[0]) == 3
        assert result[0][0] == pytest.approx(1.5, abs=0.15)
        assert abs(result[0][1]) < 0.15
        assert result[1][2] == pytest.approx(2.0, abs=0.15)

    def test_empty(self):
        assert cpp_compute_exposures([], []) == []
        result = cpp_compute_exposures([[1.0, 2.0]], [])
        assert result == [[]]


# ---------------------------------------------------------------------------
# Factor Model Covariance
# ---------------------------------------------------------------------------
class TestCppFactorModelCovariance:
    def test_single_factor(self):
        exposures = [[1.0], [2.0]]
        factor_cov = [[0.01]]
        specific = [0.001, 0.002]
        result = cpp_factor_model_covariance(exposures, factor_cov, specific)
        assert result[0][0] == pytest.approx(0.011)
        assert result[0][1] == pytest.approx(0.02)
        assert result[1][1] == pytest.approx(0.042)

    def test_symmetry(self):
        random.seed(3)
        N, F = 10, 3
        exposures = [[random.gauss(0, 1) for _ in range(F)] for _ in range(N)]
        factor_cov = [[random.gauss(0, 0.01) for _ in range(F)] for _ in range(F)]
        for i in range(F):
            for j in range(i + 1, F):
                factor_cov[j][i] = factor_cov[i][j]
        specific = [random.uniform(0, 0.01) for _ in range(N)]
        result = cpp_factor_model_covariance(exposures, factor_cov, specific)
        for i in range(N):
            for j in range(N):
                assert result[i][j] == pytest.approx(result[j][i], rel=1e-12)

    def test_no_factors(self):
        result = cpp_factor_model_covariance([[]], [], [0.05, 0.03])
        assert result[0][0] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Estimate Specific Risk
# ---------------------------------------------------------------------------
class TestCppEstimateSpecificRisk:
    def test_perfect_fit(self):
        T = 200
        random.seed(42)
        factor = [random.gauss(0, 0.01) for _ in range(T)]
        asset = [1.5 * f for f in factor]
        result = cpp_estimate_specific_risk([asset], [factor], [[1.5]])
        assert result[0] == pytest.approx(0.0, abs=1e-20)

    def test_pure_noise(self):
        T = 5000
        random.seed(42)
        asset = [random.gauss(0, 0.05) for _ in range(T)]
        factor = [random.gauss(0, 0.01) for _ in range(T)]
        result = cpp_estimate_specific_risk([asset], [factor], [[0.0]])
        expected_var = sum((a - sum(asset) / T) ** 2 for a in asset) / (T - 1)
        assert result[0] == pytest.approx(expected_var, rel=1e-9)

    def test_multiple_assets(self):
        T = 200
        random.seed(1)
        factor = [random.gauss(0, 0.01) for _ in range(T)]
        assets = [
            [1.0 * factor[t] + random.gauss(0, 0.005) for t in range(T)],
            [2.0 * factor[t] + random.gauss(0, 0.010) for t in range(T)],
        ]
        result = cpp_estimate_specific_risk(assets, [factor], [[1.0], [2.0]])
        assert len(result) == 2
        assert result[1] > result[0]

    def test_empty(self):
        assert cpp_estimate_specific_risk([], [], []) == []
