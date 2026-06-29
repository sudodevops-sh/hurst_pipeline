"""
regime.py
---------
Maps the (H, dH/dt, significance) tuple to one of three operational regimes.
Each regime routes to a different execution model downstream.
"""
from __future__ import annotations
import numpy as np
from enum import Enum
from dataclasses import dataclass
from crash_detector import CrashSignal, CrashState


class Regime(Enum):
    RANDOM_WALK = "random_walk"           # H ≈ 0.5 — EMH zone, no predictive edge
    FRACTAL_TREND = "fractal_trend"       # H > 0.5 — momentum regime
    FRACTAL_MEAN_REVERT = "fractal_revert" # H < 0.5 — mean-reversion regime
    CRASH_WARNING = "crash_warning"       # pre-collapse — defensive


@dataclass
class RegimeClassification:
    regime: Regime
    H: float
    confidence: float  # 0..1, based on bootstrap significance + |H - 0.5|


def classify_regime(
    H: float,
    ci_low: float,
    ci_high: float,
    significant: bool,
    crash_signal: CrashSignal,
    h_persistence_threshold: float = 0.55,
    h_revert_threshold: float = 0.45,
) -> RegimeClassification:
    """
    Decision logic:
      1. If crash detector flags IMMINENT → CRASH_WARNING (overrides all).
      2. Else if H not significantly different from 0.5 → RANDOM_WALK.
      3. Else if H > 0.55 → FRACTAL_TREND.
      4. Else if H < 0.45 → FRACTAL_MEAN_REVERT.
    """
    if crash_signal.state == CrashState.IMMINENT:
        return RegimeClassification(Regime.CRASH_WARNING, H, crash_signal.warning_score)

    if not significant or (ci_low <= 0.5 <= ci_high):
        return RegimeClassification(Regime.RANDOM_WALK, H, 0.3)

    dev = abs(H - 0.5)
    conf = float(np.clip(dev / 0.25, 0.2, 1.0))

    if H > h_persistence_threshold:
        return RegimeClassification(Regime.FRACTAL_TREND, H, conf)
    if H < h_revert_threshold:
        return RegimeClassification(Regime.FRACTAL_MEAN_REVERT, H, conf)

    return RegimeClassification(Regime.RANDOM_WALK, H, 0.4)