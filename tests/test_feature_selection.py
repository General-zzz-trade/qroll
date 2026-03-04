"""Tests for C++ feature selection: correlation and mutual information."""
from __future__ import annotations

import math
import random

import pytest

try:
    from qroll._qroll import (
        cpp_correlation_select,
        cpp_mutual_info_select,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


# ---------------------------------------------------------------------------
# Correlation Select
# ---------------------------------------------------------------------------
class TestCppCorrelationSelect:
    def test_perfect_correlation(self):
        target = [random.gauss(0, 1) for _ in range(500)]
        feat = [2 * t for t in target]
        result = cpp_correlation_select([feat], target)
        assert result[0] == pytest.approx(1.0, abs=1e-10)

    def test_negative_correlation(self):
        target = [random.gauss(0, 1) for _ in range(500)]
        feat = [-t for t in target]
        result = cpp_correlation_select([feat], target)
        assert result[0] == pytest.approx(1.0, abs=1e-10)

    def test_uncorrelated(self):
        random.seed(42)
        target = [random.gauss(0, 1) for _ in range(5000)]
        feat = [random.gauss(0, 1) for _ in range(5000)]
        result = cpp_correlation_select([feat], target)
        assert result[0] < 0.05

    def test_multiple_features(self):
        random.seed(1)
        T = 1000
        target = [random.gauss(0, 1) for _ in range(T)]
        f_perfect = [t + random.gauss(0, 0.01) for t in target]
        f_noise = [random.gauss(0, 1) for _ in range(T)]
        f_half = [0.5 * t + random.gauss(0, 0.5) for t in target]
        result = cpp_correlation_select([f_perfect, f_noise, f_half], target)
        assert len(result) == 3
        assert result[0] > result[2] > result[1]

    def test_constant_feature(self):
        target = [1.0, 2.0, 3.0, 4.0, 5.0]
        feat = [5.0] * 5
        result = cpp_correlation_select([feat], target)
        assert result[0] == 0.0

    def test_empty(self):
        assert cpp_correlation_select([], [1.0, 2.0]) == []

    def test_short_series(self):
        result = cpp_correlation_select([[1.0]], [2.0])
        assert result[0] == 0.0


# ---------------------------------------------------------------------------
# Mutual Info Select
# ---------------------------------------------------------------------------
class TestCppMutualInfoSelect:
    def test_identical(self):
        random.seed(42)
        target = [random.gauss(0, 1) for _ in range(1000)]
        result = cpp_mutual_info_select([target], target, 30)
        assert result[0] > 0.5

    def test_independent(self):
        random.seed(42)
        target = [random.gauss(0, 1) for _ in range(5000)]
        feat = [random.gauss(0, 1) for _ in range(5000)]
        result = cpp_mutual_info_select([feat], target, 30)
        assert result[0] < 0.1

    def test_nonlinear_dependency(self):
        random.seed(42)
        target = [random.gauss(0, 1) for _ in range(2000)]
        feat_sq = [t ** 2 for t in target]
        feat_ind = [random.gauss(0, 1) for _ in range(2000)]
        result = cpp_mutual_info_select([feat_sq, feat_ind], target, 30)
        assert result[0] > result[1]

    def test_multiple_features_ranking(self):
        random.seed(1)
        T = 2000
        target = [random.gauss(0, 1) for _ in range(T)]
        f_strong = [t + random.gauss(0, 0.1) for t in target]
        f_weak = [t + random.gauss(0, 2.0) for t in target]
        f_noise = [random.gauss(0, 1) for _ in range(T)]
        result = cpp_mutual_info_select([f_strong, f_weak, f_noise], target, 30)
        assert result[0] > result[1] > result[2]

    def test_constant_values(self):
        target = list(range(100))
        feat = [5.0] * 100
        result = cpp_mutual_info_select([feat], [float(t) for t in target], 10)
        assert result[0] == 0.0

    def test_empty(self):
        assert cpp_mutual_info_select([], [1.0, 2.0], 5) == []

    def test_non_negative(self):
        random.seed(42)
        T = 500
        target = [random.gauss(0, 1) for _ in range(T)]
        feats = [[random.gauss(0, 1) for _ in range(T)] for _ in range(20)]
        result = cpp_mutual_info_select(feats, target, 20)
        assert all(v >= 0 for v in result)
