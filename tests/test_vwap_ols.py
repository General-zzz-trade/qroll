"""Tests for C++ VWAPWindow, batch VWAP, OFI, volatility, price_impact, and OLS."""
from __future__ import annotations

from math import sqrt

import pytest

try:
    from qroll._qroll import (
        VWAPWindow,
        cpp_vwap,
        cpp_order_flow_imbalance,
        cpp_rolling_volatility,
        cpp_price_impact,
        cpp_ols,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


# ---------------------------------------------------------------------------
# VWAPWindow (stateful, O(1) per push)
# ---------------------------------------------------------------------------
class TestVWAPWindow:
    def test_empty(self):
        vw = VWAPWindow(3)
        assert vw.vwap is None
        assert not vw.full
        assert vw.n == 0

    def test_partial(self):
        vw = VWAPWindow(3)
        vw.push(100.0, 10.0)
        assert vw.n == 1
        assert not vw.full
        assert vw.vwap == pytest.approx(100.0)

    def test_full(self):
        vw = VWAPWindow(3)
        vw.push(100.0, 10.0)
        vw.push(101.0, 20.0)
        vw.push(102.0, 30.0)
        assert vw.full
        expected = (100*10 + 101*20 + 102*30) / (10+20+30)
        assert vw.vwap == pytest.approx(expected)

    def test_eviction(self):
        vw = VWAPWindow(2)
        vw.push(100.0, 10.0)
        vw.push(200.0, 20.0)
        vw.push(300.0, 30.0)
        expected = (200*20 + 300*30) / (20+30)
        assert vw.vwap == pytest.approx(expected)

    def test_zero_volume(self):
        vw = VWAPWindow(2)
        vw.push(100.0, 0.0)
        vw.push(200.0, 0.0)
        assert vw.vwap is None

    def test_size_property(self):
        vw = VWAPWindow(5)
        assert vw.size == 5

    def test_invalid_size(self):
        with pytest.raises(Exception):
            VWAPWindow(0)
        with pytest.raises(Exception):
            VWAPWindow(-1)

    def test_sum_tracking(self):
        vw = VWAPWindow(3)
        vw.push(10.0, 5.0)
        vw.push(20.0, 10.0)
        assert vw.sum_pv == pytest.approx(10*5 + 20*10)
        assert vw.sum_v == pytest.approx(5 + 10)


# ---------------------------------------------------------------------------
# Batch VWAP
# ---------------------------------------------------------------------------
class TestCppVwap:
    def test_basic(self):
        closes = [100.0, 101.0, 102.0, 103.0, 104.0]
        volumes = [10.0, 20.0, 30.0, 40.0, 50.0]
        result = cpp_vwap(closes, volumes, 3)
        assert len(result) == 5
        assert result[0] is None
        assert result[1] is None
        expected_2 = (100*10 + 101*20 + 102*30) / 60
        assert result[2] == pytest.approx(expected_2)

    def test_window_1(self):
        closes = [10.0, 20.0, 30.0]
        volumes = [1.0, 2.0, 3.0]
        result = cpp_vwap(closes, volumes, 1)
        assert result[0] == pytest.approx(10.0)
        assert result[1] == pytest.approx(20.0)
        assert result[2] == pytest.approx(30.0)

    def test_zero_volume_window(self):
        closes = [100.0, 200.0, 300.0]
        volumes = [0.0, 0.0, 0.0]
        result = cpp_vwap(closes, volumes, 2)
        assert result[0] is None
        assert result[1] is None
        assert result[2] is None

    def test_length_mismatch_raises(self):
        with pytest.raises(Exception):
            cpp_vwap([1.0, 2.0], [1.0], 1)


# ---------------------------------------------------------------------------
# Order Flow Imbalance
# ---------------------------------------------------------------------------
class TestCppOFI:
    def test_all_up_bars(self):
        opens = [100.0, 101.0, 102.0, 103.0]
        closes = [101.0, 102.0, 103.0, 104.0]
        volumes = [10.0, 10.0, 10.0, 10.0]
        result = cpp_order_flow_imbalance(opens, closes, volumes, 3)
        assert result[0] is None
        assert result[1] is None
        assert result[2] == pytest.approx(1.0)
        assert result[3] == pytest.approx(1.0)

    def test_all_down_bars(self):
        opens = [104.0, 103.0, 102.0, 101.0]
        closes = [103.0, 102.0, 101.0, 100.0]
        volumes = [10.0, 10.0, 10.0, 10.0]
        result = cpp_order_flow_imbalance(opens, closes, volumes, 3)
        assert result[2] == pytest.approx(-1.0)

    def test_mixed_bars(self):
        opens = [100.0, 102.0]
        closes = [101.0, 101.0]
        volumes = [10.0, 10.0]
        result = cpp_order_flow_imbalance(opens, closes, volumes, 2)
        assert result[1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Price Impact
# ---------------------------------------------------------------------------
class TestCppPriceImpact:
    def test_basic(self):
        closes = [100.0, 101.0, 103.0, 102.0, 105.0]
        volumes = [10.0, 20.0, 30.0, 40.0, 50.0]
        result = cpp_price_impact(closes, volumes, 2)
        assert result[0] is None
        assert result[1] is None
        assert result[2] is not None


# ---------------------------------------------------------------------------
# OLS Regression
# ---------------------------------------------------------------------------
class TestCppOLS:
    def test_perfect_line(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        slope, r2 = cpp_ols(x, y)
        assert slope == pytest.approx(2.0, rel=1e-10)
        assert r2 == pytest.approx(1.0, rel=1e-10)

    def test_negative_slope(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [10.0, 8.0, 6.0, 4.0, 2.0]
        slope, r2 = cpp_ols(x, y)
        assert slope == pytest.approx(-2.0, rel=1e-10)
        assert r2 == pytest.approx(1.0, rel=1e-10)

    def test_with_offset(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [3.0, 5.0, 7.0, 9.0, 11.0]
        slope, r2 = cpp_ols(x, y)
        assert slope == pytest.approx(2.0, rel=1e-10)
        assert r2 == pytest.approx(1.0, rel=1e-10)

    def test_no_correlation(self):
        x = [1.0, 2.0, 3.0, 4.0]
        y = [1.0, -1.0, 1.0, -1.0]
        slope, r2 = cpp_ols(x, y)
        assert abs(r2) < 0.5

    def test_constant_x(self):
        x = [5.0, 5.0, 5.0, 5.0]
        y = [1.0, 2.0, 3.0, 4.0]
        slope, r2 = cpp_ols(x, y)
        assert slope == pytest.approx(0.0)

    def test_empty(self):
        slope, r2 = cpp_ols([], [])
        assert slope == 0.0
        assert r2 == 0.0

    def test_single_point(self):
        slope, r2 = cpp_ols([1.0], [2.0])
        assert slope == pytest.approx(0.0)

    def test_length_mismatch_raises(self):
        with pytest.raises(Exception):
            cpp_ols([1.0, 2.0], [1.0])

    def test_large_values_numerical_stability(self):
        x = [1e8 + i for i in range(100)]
        y = [2 * (1e8 + i) + 3 for i in range(100)]
        slope, r2 = cpp_ols(x, y)
        assert slope == pytest.approx(2.0, rel=1e-6)
        assert r2 == pytest.approx(1.0, rel=1e-6)
