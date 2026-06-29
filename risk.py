"""
risk.py
-------
Volatility-targeted position sizing, drawdown control, and crash-mode
gross reduction. Layered on top of strategy signal.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class RiskConfig:
    target_vol_annual: float = 0.15
    vol_window: int = 60
    max_drawdown_pct: float = 0.10   # cut gross if DD > 10%
    crash_gross_reduction: float = 0.3


class RiskManager:
    def __init__(self, cfg: RiskConfig | None = None):
        self.cfg = cfg or RiskConfig()
        self.peak_equity = 1.0
        self.current_drawdown = 0.0

    def update_equity(self, equity: float):
        self.peak_equity = max(self.peak_equity, equity)
        self.current_drawdown = 1 - equity / self.peak_equity

    def size(
        self,
        raw_weight: float,
        log_returns: np.ndarray,
        crash_mode: bool,
    ) -> float:
        # Vol scaling
        if len(log_returns) < self.cfg.vol_window:
            sigma = np.std(log_returns) + 1e-9
        else:
            sigma = np.std(log_returns[-self.cfg.vol_window :]) + 1e-9
        sigma_annual = sigma * np.sqrt(252)
        vol_scalar = self.cfg.target_vol_annual / (sigma_annual + 1e-9)
        vol_scalar = float(np.clip(vol_scalar, 0.1, 3.0))

        # Drawdown throttle
        dd_scalar = 1.0
        if self.current_drawdown > self.cfg.max_drawdown_pct:
            dd_scalar = max(0.0, 1 - (self.current_drawdown - self.cfg.max_drawdown_pct) * 5)

        # Crash mode gross reduction
        crash_scalar = self.cfg.crash_gross_reduction if crash_mode else 1.0

        return float(np.clip(raw_weight * vol_scalar * dd_scalar * crash_scalar, -1.5, 1.5))