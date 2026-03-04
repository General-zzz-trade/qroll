"""qroll: C++ accelerated rolling statistics, technical indicators, and portfolio math.

Automatically dispatches to C++ when the extension is built, otherwise falls back
to pure Python implementations.
"""

from __future__ import annotations

__version__ = "0.1.0"

try:
    from qroll._qroll import (
        RollingWindow,
        VWAPWindow,
        BootstrapResult,
        MCResult,
        cpp_sma as sma,
        cpp_ema as ema,
        cpp_returns as returns,
        cpp_volatility as volatility,
        cpp_rsi as rsi,
        cpp_macd as macd,
        cpp_bollinger_bands as bollinger_bands,
        cpp_atr as atr,
        cpp_vwap as vwap,
        cpp_order_flow_imbalance as order_flow_imbalance,
        cpp_rolling_volatility as rolling_volatility,
        cpp_price_impact as price_impact,
        cpp_ols as ols,
        cpp_momentum_rank as momentum_rank,
        cpp_rolling_beta as rolling_beta,
        cpp_relative_strength as relative_strength,
        cpp_sample_covariance as sample_covariance,
        cpp_ewma_covariance as ewma_covariance,
        cpp_rolling_correlation as rolling_correlation,
        cpp_portfolio_variance as portfolio_variance,
        cpp_compute_exposures as compute_exposures,
        cpp_factor_model_covariance as factor_model_covariance,
        cpp_estimate_specific_risk as estimate_specific_risk,
        cpp_correlation_select as correlation_select,
        cpp_mutual_info_select as mutual_info_select,
        cpp_black_litterman_posterior as black_litterman_posterior,
        cpp_bootstrap_sharpe_ci as bootstrap_sharpe_ci,
        cpp_simulate_paths as simulate_paths,
        cpp_vol_normalized_target as vol_normalized_target,
        cpp_greedy_ic_select as greedy_ic_select,
        cpp_greedy_ic_select_np as greedy_ic_select_np,
    )
    _USING_CPP = True
except ImportError:
    from qroll._fallback import (
        RollingWindow,
        sma,
        ema,
        returns,
        volatility,
        rsi,
        macd,
        bollinger_bands,
        atr,
    )
    _USING_CPP = False

__all__ = [
    "__version__",
    "_USING_CPP",
    "RollingWindow",
    "sma",
    "ema",
    "returns",
    "volatility",
    "rsi",
    "macd",
    "bollinger_bands",
    "atr",
]

if _USING_CPP:
    __all__ += [
        "VWAPWindow",
        "BootstrapResult",
        "MCResult",
        "vwap",
        "order_flow_imbalance",
        "rolling_volatility",
        "price_impact",
        "ols",
        "momentum_rank",
        "rolling_beta",
        "relative_strength",
        "sample_covariance",
        "ewma_covariance",
        "rolling_correlation",
        "portfolio_variance",
        "compute_exposures",
        "factor_model_covariance",
        "estimate_specific_risk",
        "correlation_select",
        "mutual_info_select",
        "black_litterman_posterior",
        "bootstrap_sharpe_ci",
        "simulate_paths",
        "vol_normalized_target",
        "greedy_ic_select",
        "greedy_ic_select_np",
    ]
