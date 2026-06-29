"""
rolling_hurst.py
----------------
Rolling-window DFA Hurst estimator with bootstrap significance testing.
Mirrors Stovall's 50,000-step bootstrap methodology: we shuffle the
series (destroy any temporal structure) and re-estimate H. If the
empirical H deviates beyond the bootstrap confidence band, the
deviation is statistically significant (the EMH-falsifying result).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from dfa import dfa


@dataclass
class HurstEstimate:
    H: float
    r2: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool


def rolling_hurst(
    series: np.ndarray,
    window: int = 500,
    step: int = 5,
    order: int = 2,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Vectorized rolling DFA-Hurst with bootstrap CIs.

    Returns
    -------
    np.ndarray of shape (n_steps, 6) with columns:
        [t_index, H, r2, ci_low, ci_high, p_value]
    """
    N = len(series)
    out = []
    rng = np.random.default_rng(42)

    for start in range(0, N - window, step):
        block = series[start : start + window]
        _, _, H_emp, r2 = dfa(block, order=order)

        # Bootstrap: random permutation destroys temporal structure
        # → samples from H0: random walk (H = 0.5)
        H_boot = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            shuffled = rng.permutation(block)
            _, _, Hb, _ = dfa(shuffled, order=order)
            H_boot[b] = Hb

        ci_low = np.percentile(H_boot, 100 * (alpha / 2))
        ci_high = np.percentile(H_boot, 100 * (1 - alpha / 2))
        p_value = np.mean(np.abs(H_boot - 0.5) >= np.abs(H_emp - 0.5))
        significant = (H_emp < ci_low) | (H_emp > ci_high)

        out.append([start + window, H_emp, r2, ci_low, ci_high, p_value, int(significant)])

    return np.array(out)