"""
crash_detector.py
-----------------
Track the time-derivative of the rolling Hurst, dH/dt, and detect
the canonical pre-crash signature:
   (1) sustained acceleration dH/dt > 0 with H > 0.65 (hyper-persistent)
   (2) followed by sudden collapse dH/dt < -threshold

When both fire within a short window, we flag an imminent momentum crash.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from enum import Enum



class CrashState(Enum):
    SAFE = "safe"
    BUILDING = "trend_building"
    IMMINENT = "crash_imminent"
    COLLAPSING = "collapsing"


@dataclass
class CrashSignal:
    state: CrashState
    dH_dt: float
    H_current: float
    warning_score: float  # 0..1


class MomentumCrashDetector:
    def __init__(
        self,
        h_persistence_threshold: float = 0.65,
        h_revert_threshold: float = 0.45,
        accel_threshold: float = 0.02,   # per timestep
        crash_collapse_threshold: float = -0.05,
        lookback: int = 10,
    ):
        self.h_persistence_threshold = h_persistence_threshold
        self.h_revert_threshold = h_revert_threshold
        self.accel_threshold = accel_threshold
        self.crash_collapse_threshold = crash_collapse_threshold
        self.lookback = lookback
        self.history: list[float] = []
        self.trend_building_counter: int = 0

    def update(self, H_new: float) -> CrashSignal:
        self.history.append(H_new)
        if len(self.history) < 3:
            return CrashSignal(CrashState.SAFE, 0.0, H_new, 0.0)

        # Smooth dH/dt via finite differences of recent window
        recent = self.history[-self.lookback :]
        t = np.arange(len(recent))
        slope, _ = np.polyfit(t, recent, 1)  # dH/dt (per step)

        # State machine logic
        if H_new > self.h_persistence_threshold and slope > self.accel_threshold:
            self.trend_building_counter += 1
            score = min(1.0, self.trend_building_counter / 5.0)
            return CrashSignal(CrashState.BUILDING, slope, H_new, score)

        if (H_new < self.h_revert_threshold
                and slope < self.crash_collapse_threshold
                and self.trend_building_counter >= 2):
            self.trend_building_counter = 0
            return CrashSignal(CrashState.IMMINENT, slope, H_new, 1.0)

        if H_new < self.h_revert_threshold and slope < 0:
            return CrashSignal(CrashState.COLLAPSING, slope, H_new, 0.8)

        self.trend_building_counter = max(0, self.trend_building_counter - 1)
        return CrashSignal(CrashState.SAFE, slope, H_new, 0.0)