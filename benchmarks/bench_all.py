"""Benchmark qroll C++ vs pure Python fallback.

Usage: PYTHONPATH=python python benchmarks/bench_all.py
"""
from __future__ import annotations

import random
import time

# Force-import both backends
from qroll._fallback import (
    RollingWindow as PyRW,
    sma as py_sma,
    ema as py_ema,
    rsi as py_rsi,
    bollinger_bands as py_bollinger_bands,
    atr as py_atr,
)

try:
    from qroll._qroll import (
        RollingWindow as CppRW,
        cpp_sma,
        cpp_ema,
        cpp_rsi,
        cpp_bollinger_bands,
        cpp_atr,
        cpp_sample_covariance,
        cpp_ewma_covariance,
        cpp_rolling_correlation,
        cpp_momentum_rank,
        cpp_rolling_beta,
        cpp_relative_strength,
        cpp_correlation_select,
        cpp_mutual_info_select,
        cpp_bootstrap_sharpe_ci,
        cpp_simulate_paths,
        cpp_vol_normalized_target,
        cpp_greedy_ic_select,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False
    print("C++ extension not built. Run `make build` first.")
    print("Showing Python fallback timings only.\n")


def _bench(name, fn, n_iter=3):
    """Run fn n_iter times, return best time in seconds."""
    best = float("inf")
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        best = min(best, elapsed)
    return best


def main():
    random.seed(42)
    N = 50_000
    prices = [100.0 + random.gauss(0, 0.5) for _ in range(N)]
    highs = [p + abs(random.gauss(0, 0.2)) for p in prices]
    lows = [p - abs(random.gauss(0, 0.2)) for p in prices]

    results = []

    # --- Technical indicators ---
    benchmarks = [
        ("sma(50k, w=20)", lambda: py_sma(prices, 20),
         (lambda: cpp_sma(prices, 20)) if HAS_CPP else None),
        ("ema(50k, w=20)", lambda: py_ema(prices, 20),
         (lambda: cpp_ema(prices, 20)) if HAS_CPP else None),
        ("rsi(50k, w=14)", lambda: py_rsi(prices, 14),
         (lambda: cpp_rsi(prices, 14)) if HAS_CPP else None),
        ("bollinger_bands(50k, w=20)", lambda: py_bollinger_bands(prices, 20),
         (lambda: cpp_bollinger_bands(prices, 20)) if HAS_CPP else None),
        ("atr(50k, w=14)", lambda: py_atr(highs, lows, prices, 14),
         (lambda: cpp_atr(highs, lows, prices, 14)) if HAS_CPP else None),
    ]

    if HAS_CPP:
        # --- Portfolio math ---
        M_assets, M_obs = 50, 2000
        matrix = [[random.gauss(0, 0.02) for _ in range(M_obs)] for _ in range(M_assets)]

        benchmarks += [
            ("sample_cov(50x2k)", None,
             lambda: cpp_sample_covariance(matrix)),
            ("ewma_cov(50x2k)", None,
             lambda: cpp_ewma_covariance(matrix, 0.06)),
            ("rolling_corr(50x2k, w=60)", None,
             lambda: cpp_rolling_correlation(matrix, 60)),
        ]

        # --- Cross-sectional ---
        cs_matrix = [[random.gauss(0, 0.02) for _ in range(500)] for _ in range(20)]
        market = [random.gauss(0, 0.02) for _ in range(500)]
        asset = [random.gauss(0, 0.02) for _ in range(500)]

        benchmarks += [
            ("momentum_rank(20x500)", None,
             lambda: cpp_momentum_rank(cs_matrix, 60)),
            ("rolling_beta(500, w=60)", None,
             lambda: cpp_rolling_beta(asset, market, 60)),
            ("relative_strength(500, w=60)", None,
             lambda: cpp_relative_strength(asset, market, 60)),
        ]

        # --- Feature selection ---
        T_sel = 5000
        F_sel = 100
        target = [random.gauss(0, 1) for _ in range(T_sel)]
        feat_mat = [[random.gauss(0, 1) for _ in range(T_sel)] for _ in range(F_sel)]

        benchmarks += [
            ("correlation_select(100x5k)", None,
             lambda: cpp_correlation_select(feat_mat, target)),
            ("mutual_info_select(100x5k)", None,
             lambda: cpp_mutual_info_select(feat_mat, target, 30)),
        ]

        # --- Bootstrap / Monte Carlo ---
        rets = [random.gauss(0.001, 0.02) for _ in range(1000)]
        benchmarks += [
            ("bootstrap_sharpe(1k, n=10000)", None,
             lambda: cpp_bootstrap_sharpe_ci(rets, 10000, 5, 42)),
            ("simulate_paths(1k, 1000x252)", None,
             lambda: cpp_simulate_paths(rets, 1000, 252, False, 0.0, 5, 42)),
            ("vol_norm_target(50k)", None,
             lambda: cpp_vol_normalized_target(prices, 5, 20)),
        ]

        # --- Greedy IC select ---
        T_g, F_g = 2000, 50
        X_flat = [random.gauss(0, 1) for _ in range(T_g * F_g)]
        y_g = [random.gauss(0, 1) for _ in range(T_g)]
        benchmarks += [
            ("greedy_ic_select(2kx50, top=20)", None,
             lambda: cpp_greedy_ic_select(X_flat, y_g, T_g, F_g, 20)),
        ]

    # Run benchmarks
    print(f"{'Benchmark':<40} {'Python':>12} {'C++':>12} {'Speedup':>10}")
    print("-" * 76)

    for name, py_fn, cpp_fn in benchmarks:
        py_time = _bench(name, py_fn) if py_fn else None
        cpp_time = _bench(name, cpp_fn) if cpp_fn else None

        py_str = f"{py_time*1000:.1f} ms" if py_time else "N/A"
        cpp_str = f"{cpp_time*1000:.1f} ms" if cpp_time else "N/A"

        if py_time and cpp_time:
            speedup = f"{py_time / cpp_time:.0f}x"
        else:
            speedup = "-"

        print(f"{name:<40} {py_str:>12} {cpp_str:>12} {speedup:>10}")


if __name__ == "__main__":
    main()
