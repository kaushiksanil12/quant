"""Feature engineering package: Black-76 pricing, IV solver, Greeks, and chain features."""

from features.chain_features import (
    build_daily_market_features,
    compute_rolling_iv_rank_pure,
    compute_trailing_rv_pure,
    enrich_chain_with_black76,
)
from features.pricing import (
    Black76Greeks,
    SpotVsBlack76Divergence,
    black76_greeks,
    black76_price,
    compare_black76_vs_spot_bs,
    implied_volatility_black76,
    implied_volatility_from_config,
)

__all__ = [
    "Black76Greeks",
    "SpotVsBlack76Divergence",
    "black76_greeks",
    "black76_price",
    "build_daily_market_features",
    "compare_black76_vs_spot_bs",
    "compute_rolling_iv_rank_pure",
    "compute_trailing_rv_pure",
    "enrich_chain_with_black76",
    "implied_volatility_black76",
    "implied_volatility_from_config",
]
