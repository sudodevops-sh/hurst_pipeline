"""
strategy.py
-----------
Adaptive execution with SLOWED lookbacks to match structural regime clock.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from regime import Regime, RegimeClassification

@dataclass
class Position:
    target_weight: float  
    rationale: str

class AdaptiveStrategy:
    def __init__(
        self,
        trend_lookback: int = 60,      # INCREASED from 20 to 60 (Quarterly momentum)
        zscore_entry: float = 2.5,     # INCREASED from 2.0 to 2.5 (Wider deadzone)
        max_gross: float = 1.0,
        min_weight_threshold: float = 0.15 # NEW: Ignore tiny weights to prevent micro-flips
    ):
        self.trend_lookback = trend_lookback
        self.zscore_entry = zscore_entry
        self.max_gross = max_gross
        self.min_weight_threshold = min_weight_threshold
        
        # State-Space variables for Dynamic Alpha EMA
        self._ema_variance: float | None = None
        self._smoothed_alpha: float | None = None
        self._alpha_filter_decay = 0.05 

    def _update_dynamic_ema_state(self, r: np.ndarray) -> float:
        if len(r) < 252:
            return 60.0 # Match default lookback

        short_vol = np.std(r[-20:])
        long_vol = np.std(r[-252:]) 
        vol_ratio = np.clip(short_vol / (long_vol + 1e-9), 0.25, 4.0)

        target_alpha = 0.04 * vol_ratio

        if self._smoothed_alpha is None:
            self._smoothed_alpha = target_alpha
        else:
            w = self._alpha_filter_decay
            self._smoothed_alpha = w * target_alpha + (1 - w) * self._smoothed_alpha

        if self._ema_variance is None:
            self._ema_variance = np.var(r[-60:])
        else:
            self._ema_variance = (self._smoothed_alpha * (r[-1]**2) + 
                                  (1 - self._smoothed_alpha) * self._ema_variance)

        continuous_window = (2.0 / self._smoothed_alpha) - 1.0
        return np.clip(continuous_window, 30.0, 120.0) # Widened bounds

    def decide(self, prices: np.ndarray, classification: RegimeClassification, 
               clean_returns: np.ndarray) -> Position:
        
        r = classification.regime
        conf = classification.confidence

        if r == Regime.RANDOM_WALK:
            return Position(0.0, "EMH zone")
        if r == Regime.CRASH_WARNING:
            return Position(0.0, "CRASH IMMINENT")

        if r == Regime.FRACTAL_TREND:
            lookback = min(self.trend_lookback, len(prices) - 1)
            ret = np.diff(np.log(prices[-lookback - 1:]))
            cum_ret = ret.sum()
            
            # STRicter threshold: Don't trade trend if return is basically zero
            annualized_ret = (cum_ret * 252 / lookback)
            
            if abs(annualized_ret) < 0.02: # Less than 2% annualized -> no clear trend
                return Position(0.0, f"Marginal Trend ({annualized_ret*100:.1f}% ann) -> Flat")
                
            sign = np.sign(cum_ret)
            weight = sign * conf * self.max_gross
            return Position(float(weight), f"Momentum | {annualized_ret*100:+.1f}% Ann")

        if r == Regime.FRACTAL_MEAN_REVERT:
            cont_window = self._update_dynamic_ema_state(clean_returns)
            n_samples = int(cont_window)
            
            window_prices = prices[-n_samples:]
            mean_p = window_prices.mean()
            std_p = window_prices.std() + 1e-12
            z = (window_prices[-1] - mean_p) / std_p
            
            if abs(z) > self.zscore_entry:
                sign = -np.sign(z)
                excess = min(1.0, (abs(z) - self.zscore_entry) / self.zscore_entry)
                weight = sign * conf * self.max_gross * (0.5 + 0.5 * excess)
                
                # NEW: Kill micro-positions that just bleed friction
                if abs(weight) < self.min_weight_threshold:
                    return Position(0.0, f"Micro-fade (z={z:.2f}) -> Flat")
                    
                return Position(float(weight), f"Fade | z={z:.2f}")

        return Position(0.0, "No regime")