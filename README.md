# qroll

C++ accelerated rolling statistics, technical indicators, and portfolio math for Python.

Header-only C++17 with pybind11 bindings. Pure Python fallback included — no compilation required for basic usage.

## Performance

| Function | Speedup vs Python |
|---|---|
| `greedy_ic_select` | **310x** |
| `bootstrap_sharpe_ci` | **153x** |
| `vol_normalized_target` | **90x** |
| `ewma_covariance` | **90x** |
| `simulate_paths` | **79x** |
| `rolling_correlation` | **60x** |
| `factor_model_covariance` | **45x** |
| `sample_covariance` | **39x** |
| `black_litterman_posterior` | **34x** |
| `mutual_info_select` | **26x** |
| `compute_exposures` | **22x** |
| `estimate_specific_risk` | **21x** |
| `relative_strength` | **14x** |
| `momentum_rank` | **8x** |
| `correlation_select` | **5x** |

## Install

```bash
pip install pybind11  # build dependency
make build            # compile C++ extension
```

Or install as a package:

```bash
pip install .
```

Without the C++ extension, core technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR) are available via pure Python fallback.

## Quick Start

```python
import qroll

# Technical indicators
prices = [44.0, 44.34, 44.09, 43.61, 44.33, 44.83, 45.10]
print(qroll.sma(prices, 3))       # Simple moving average
print(qroll.rsi(prices, 5))       # Relative strength index
print(qroll.ema(prices, 5))       # Exponential moving average

# Rolling window with O(1) updates
rw = qroll.RollingWindow(20)
for p in prices:
    rw.push(p)
print(rw.mean, rw.std)

# Portfolio math (requires C++ extension)
returns_matrix = [[0.01, -0.02, 0.015], [0.005, 0.01, -0.01]]
cov = qroll.sample_covariance(returns_matrix)
```

## API Reference

### Technical Indicators
| Function | Signature | Description |
|---|---|---|
| `sma` | `(values, window)` | Simple moving average |
| `ema` | `(values, window)` | Exponential moving average |
| `rsi` | `(values, window=14)` | Relative strength index |
| `macd` | `(values, fast=12, slow=26, signal=9)` | MACD line, signal, histogram |
| `bollinger_bands` | `(values, window=20, num_std=2.0)` | Upper, middle, lower bands |
| `atr` | `(highs, lows, closes, window=14)` | Average true range |
| `returns` | `(values, log_ret=False)` | Simple or log returns |
| `volatility` | `(rets, window)` | Rolling volatility |

### Microstructure (C++ only)
| Function | Signature | Description |
|---|---|---|
| `vwap` | `(closes, volumes, window)` | Volume-weighted average price |
| `order_flow_imbalance` | `(opens, closes, volumes, window)` | Order flow imbalance ratio |
| `rolling_volatility` | `(rets, window)` | Annualized rolling volatility |
| `price_impact` | `(closes, volumes, window)` | Kyle's lambda proxy |
| `ols` | `(x, y)` | OLS regression → (slope, R²) |

### Cross-Sectional (C++ only)
| Function | Signature | Description |
|---|---|---|
| `momentum_rank` | `(returns_matrix, lookback)` | Cross-sectional momentum percentile |
| `rolling_beta` | `(asset, market, window)` | Rolling CAPM beta |
| `relative_strength` | `(target, benchmark, window)` | Relative cumulative return ratio |

### Portfolio Math (C++ only)
| Function | Signature | Description |
|---|---|---|
| `sample_covariance` | `(returns_matrix)` | Sample covariance matrix |
| `ewma_covariance` | `(returns_matrix, alpha)` | EWMA covariance matrix |
| `rolling_correlation` | `(returns_matrix, window)` | Rolling correlation matrix |
| `portfolio_variance` | `(weights, cov)` | w'Σw portfolio variance |

### Factor Models (C++ only)
| Function | Signature | Description |
|---|---|---|
| `compute_exposures` | `(asset_returns, factor_returns)` | Factor betas (univariate OLS) |
| `factor_model_covariance` | `(exposures, factor_cov, specific)` | BΣ_fB' + D covariance |
| `estimate_specific_risk` | `(asset_returns, factor_returns, exposures)` | Residual variance |

### Feature Selection (C++ only)
| Function | Signature | Description |
|---|---|---|
| `correlation_select` | `(features, target)` | Absolute Pearson correlation scores |
| `mutual_info_select` | `(features, target, n_bins)` | Mutual information scores |
| `greedy_ic_select` | `(X_flat, y, n_samples, n_features, top_k)` | Greedy forward selection via IC |
| `greedy_ic_select_np` | `(X_2d, y_1d, top_k)` | Same, zero-copy numpy interface |

### Optimization (C++ only)
| Function | Signature | Description |
|---|---|---|
| `black_litterman_posterior` | `(sigma, weights, P, Q, conf, tau, ra)` | Black-Litterman posterior returns + covariance |

### Simulation (C++ only)
| Function | Signature | Description |
|---|---|---|
| `bootstrap_sharpe_ci` | `(returns, n_bootstrap, block_size, seed)` | Block bootstrap Sharpe ratio CI |
| `simulate_paths` | `(returns, n_paths, horizon, parametric, target, block_size, seed)` | Monte Carlo equity paths |
| `vol_normalized_target` | `(closes, horizon, vol_window)` | Vol-normalized forward return |

### Stateful Windows
| Class | Methods | Description |
|---|---|---|
| `RollingWindow(size)` | `.push(x)`, `.mean`, `.std`, `.variance`, `.full`, `.n` | O(1) rolling statistics |
| `VWAPWindow(size)` | `.push(price, vol)`, `.vwap`, `.sum_pv`, `.sum_v` | O(1) rolling VWAP |

## Design Decisions

- **NaN sentinel**: C++ functions use `NaN` instead of `Optional<float>` to avoid pybind11 optional overhead. Python fallback uses `None`.
- **Gram matrix precomputation**: `greedy_ic_select` precomputes the Gram matrix to eliminate O(n) per-candidate inner products during selection — the key to 310x speedup.
- **Zero-copy numpy**: `greedy_ic_select_np` uses `py::array_t` buffer protocol for direct memory access without copying.
- **xorshift64***: Bootstrap and Monte Carlo use a fast xorshift64* PRNG with Box-Muller Gaussian generation instead of `std::mt19937`.
- **Header-only**: All C++ code is in header files — single compilation unit, no linking complexity.

## License

MIT
