"""
strategy.py
-----------
Adaptive execution that switches behavior based on the current regime.
The Stovall paradigm says: do NOT run one static strategy. Run a strategy
ensemble whose active leg is gated by the detected regime.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from regime import Regime, RegimeClassification


@dataclass
class Position:
    target_weight: float  # -1 .. +1
    rationale: str


class AdaptiveStrategy:
    """
    Regime-switched strategy:

    RANDOM_WALK          → flat (0); market is efficient; save risk budget.
    FRACTAL_TREND        → momentum: trade in direction of recent return.
    FRACTAL_MEAN_REVERT  → fade extremes: z-score mean reversion.
    CRASH_WARNING        → defensive de-risk: cut gross by 70%, hedge.
    """

    def __init__(
        self,
        trend_lookback: int = 20,
        revert_zscore_window: int = 50,
        zscore_entry: float = 2.0,
        max_gross: float = 1.0,
    ):
        self.trend_lookback = trend_lookback
        self.revert_zscore_window = revert_zscore_window
        self.zscore_entry = zscore_entry
        self.max_gross = max_gross

    def decide(
        self,
        prices: np.ndarray,
        classification: RegimeClassification,
    ) -> Position:
        if len(prices) < self.revert_zscore_window + 5:
            return Position(0.0, "insufficient data")

        recent_returns = np.diff(np.log(prices[-self.trend_lookback - 1 :]))
        cum_log_ret = recent_returns.sum()

        window = prices[-self.revert_zscore_window :]
        z = (window[-1] - window.mean()) / (window.std() + 1e-12)

        r = classification.regime
        conf = classification.confidence

        if r == Regime.RANDOM_WALK:
            return Position(0.0, "EMH zone — no statistical edge")

        if r == Regime.FRACTAL_TREND:
            # Trend-following: direction = sign of recent return, scaled by confidence
            sign = np.sign(cum_log_ret)
            weight = sign * conf * self.max_gross
            return Position(float(weight), f"momentum H={classification.H:.3f}")

        if r == Regime.FRACTAL_MEAN_REVERT:
            sign = -np.sign(z) if abs(z) > self.zscore_entry else 0.0
            weight = sign * conf * self.max_gross * min(1.0, abs(z) / self.zscore_entry)
            return Position(float(weight), f"mean-revert z={z:.2f}")

        if r == Regime.CRASH_WARNING:
            return Position(0.0, "crash-warning: defensive")

        return Position(0.0, "default")