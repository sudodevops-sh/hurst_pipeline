"""
regime.py
---------
Statistical regime classification with STATEFUL HYSTERESIS.
Prevents boundary oscillation whipsaw by requiring a full reversion 
to Random Walk (H < 0.5) to exit a Trend/Revert state.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class Regime(Enum):
    RANDOM_WALK = "random_walk"
    FRACTAL_TREND = "fractal_trend"
    FRACTAL_MEAN_REVERT = "fractal_revert"
    CRASH_WARNING = "crash_warning"

@dataclass
class RegimeClassification:
    regime: Regime
    confidence: float
    H: float
    rationale: str

class RegimeClassifier:
    """Stateful classifier with Hysteresis to prevent boundary whipsaw."""
    
    def __init__(self):
        self.current_state = Regime.RANDOM_WALK
        
    def classify(
        self,
        H: float,
        ci_lo: float,
        ci_hi: float,
        sig_bool: bool,
        crash_sig
    ) -> RegimeClassification:
        
        # 1. Crash state overrides everything
        state_val = crash_sig.state.value if hasattr(crash_sig.state, 'value') else str(crash_sig.state)
        if state_val == "crash_imminent":
            self.current_state = Regime.CRASH_WARNING
            return RegimeClassification(Regime.CRASH_WARNING, 1.0, H, "Crash imminent")

        # 2. HYSTERESIS LOGIC
        if self.current_state == Regime.RANDOM_WALK:
            # Currently FLAT. Require strong statistical break to enter a position.
            if H > ci_hi:
                self.current_state = Regime.FRACTAL_TREND
                return RegimeClassification(Regime.FRACTAL_TREND, 0.6, H, f"Enter Trend | H={H:.3f}")
            elif H < ci_lo:
                self.current_state = Regime.FRACTAL_MEAN_REVERT
                return RegimeClassification(Regime.FRACTAL_MEAN_REVERT, 0.6, H, f"Enter Revert | H={H:.3f}")
            else:
                return RegimeClassification(Regime.RANDOM_WALK, 1.0, H, "EMH Zone")
                
        elif self.current_state == Regime.FRACTAL_TREND:
            # Currently LONG. Don't exit until H completely collapses to Random Walk (0.5).
            if H < 0.50:
                self.current_state = Regime.RANDOM_WALK
                return RegimeClassification(Regime.RANDOM_WALK, 1.0, H, "Exit Trend (H reverted to 0.5)")
            else:
                # Scale confidence based on how strong the trend remains
                conf = min(1.0, 0.5 + (H - 0.5) * 5)
                return RegimeClassification(Regime.FRACTAL_TREND, conf, H, "Holding Trend")
                
        elif self.current_state == Regime.FRACTAL_MEAN_REVERT:
            # Currently SHORT/FADE. Don't exit until H completely reverts to 0.5.
            if H > 0.50:
                self.current_state = Regime.RANDOM_WALK
                return RegimeClassification(Regime.RANDOM_WALK, 1.0, H, "Exit Revert (H reverted to 0.5)")
            else:
                conf = min(1.0, 0.5 + (0.5 - H) * 5)
                return RegimeClassification(Regime.FRACTAL_MEAN_REVERT, conf, H, "Holding Revert")

        return RegimeClassification(Regime.RANDOM_WALK, 1.0, H, "Default")

# Maintain backward compatibility for runner.py import
_classifier_instance = RegimeClassifier()

def classify_regime(H, ci_lo, ci_hi, sig_bool, crash_sig):
    """Wrapper to maintain the existing function call signature."""
    return _classifier_instance.classify(H, ci_lo, ci_hi, sig_bool, crash_sig)