"""Tests for C++ Black-Litterman posterior computation."""
from __future__ import annotations

import random

import pytest

try:
    from qroll._qroll import cpp_black_litterman_posterior
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ extension not built")


def _make_symmetric_cov(n, seed=42):
    random.seed(seed)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            L[i][j] = random.gauss(0, 0.01)
        L[i][i] = abs(L[i][i]) + 0.001
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(min(i, j) + 1):
                s += L[i][k] * L[j][k]
            cov[i][j] = s
    return cov


class TestCppBlackLittermanPosterior:
    def test_no_views(self):
        N = 5
        cov = _make_symmetric_cov(N)
        w = [1.0 / N] * N
        mu_post, post_cov, eq_pi = cpp_black_litterman_posterior(
            cov, w, [], [], [], 0.05, 2.5)
        assert len(mu_post) == N
        assert len(eq_pi) == N
        for i in range(N):
            assert mu_post[i] == pytest.approx(eq_pi[i])

    def test_single_absolute_view(self):
        N = 3
        cov = _make_symmetric_cov(N, seed=1)
        w = [1.0 / N] * N
        P = [[1.0, 0.0, 0.0]]
        Q = [0.10]
        conf = [10.0]
        mu_post, _, eq_pi = cpp_black_litterman_posterior(
            cov, w, P, Q, conf, 0.05, 2.5)
        assert abs(mu_post[0] - 0.10) < abs(eq_pi[0] - 0.10)

    def test_relative_view(self):
        N = 4
        cov = _make_symmetric_cov(N, seed=2)
        w = [0.25] * N
        P = [[1.0, -1.0, 0.0, 0.0]]
        Q = [0.05]
        conf = [5.0]
        mu_post, _, _ = cpp_black_litterman_posterior(
            cov, w, P, Q, conf, 0.05, 2.5)
        assert mu_post[0] - mu_post[1] > 0

    def test_multiple_views(self):
        N = 5
        cov = _make_symmetric_cov(N, seed=3)
        w = [0.2] * N
        P = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0, 0.0],
        ]
        Q = [0.08, 0.03]
        conf = [5.0, 3.0]
        mu_post, post_cov, eq_pi = cpp_black_litterman_posterior(
            cov, w, P, Q, conf, 0.05, 2.5)
        assert len(mu_post) == N
        assert len(post_cov) == N
        assert len(post_cov[0]) == N

    def test_posterior_covariance_symmetric(self):
        N = 10
        cov = _make_symmetric_cov(N, seed=4)
        w = [1.0 / N] * N
        P = [[0.0] * N for _ in range(3)]
        P[0][0] = 1.0
        P[1][2] = 1.0
        P[2][4] = 1.0; P[2][5] = -1.0
        Q = [0.05, 0.03, 0.02]
        conf = [2.0, 3.0, 1.0]
        _, post_cov, _ = cpp_black_litterman_posterior(
            cov, w, P, Q, conf, 0.05, 2.5)
        for i in range(N):
            for j in range(N):
                assert post_cov[i][j] == pytest.approx(post_cov[j][i], rel=1e-10)

    def test_high_confidence_dominates(self):
        N = 3
        cov = _make_symmetric_cov(N, seed=5)
        w = [1.0 / N] * N
        P = [[1.0, 0.0, 0.0]]
        Q = [0.20]
        conf = [1000.0]
        mu_post, _, _ = cpp_black_litterman_posterior(
            cov, w, P, Q, conf, 0.05, 2.5)
        assert mu_post[0] == pytest.approx(0.20, abs=0.02)
