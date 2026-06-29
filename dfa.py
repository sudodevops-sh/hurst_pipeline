"""
dfa.py
------
Detrended Fluctuation Analysis (DFA-n).

Mathematical core:
  1. Integrate the (zero-mean) signal:   Y(t) = Σ_{i=1}^{t} (x_i - x̄)
  2. Partition Y into non-overlapping windows of length s.
  3. In each window, fit a polynomial of order n (DFA1: linear, DFA2: quadratic).
  4. Compute residual RMS fluctuation F(s) = sqrt( mean( (Y - Y_fit)^2 ) )
  5. Repeat across scales s and fit log F(s) = α * log s + c.
     The scaling exponent α == Hurst H for DFA1.

DFA explicitly removes local trends BEFORE measuring scaling — this is
what makes it robust to the "fractal trend illusion" Stovall describes.
"""
from __future__ import annotations
import numpy as np
from typing import Tuple
from numpy.polynomial import polynomial as P



def dfa(
    series: np.ndarray,
    min_window: int = 4,
    max_window: int | None = None,
    order: int = 1,
    n_windows_per_decade: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Parameters
    ----------
    series : 1D array, already mean-centered or log-returns.
    order  : 1 → DFA1 (linear detrend, equivalent to Hurst).
             2 → DFA2 (quadratic detrend, robust to curved trends).
    n_windows_per_decade : log-density of scales.

    Returns
    -------
    scales : array of window sizes used
    fluct  : array of F(s) values
    alpha  : scaling exponent (≈ Hurst H for DFA1)
    r2     : goodness-of-fit of the log-log linear regression
    """
    x = np.asarray(series, dtype=float)
    N = len(x)

    if max_window is None:
        max_window = N // 4

    # 1. Profile (cumulative sum after removing mean)
    Y = np.cumsum(x - np.mean(x))

    # 2. Geometric scale grid
    scales = np.unique(
        np.floor(
            np.logspace(
                np.log10(min_window),
                np.log10(max_window),
                int(n_windows_per_decade * (np.log10(max_window) - np.log10(min_window))) + 1,
            )
        ).astype(int)
    )
    scales = scales[scales >= order + 2]

    fluct = np.zeros(len(scales))
    for i, s in enumerate(scales):
        n_segments = N // s
        if n_segments < 1:
            fluct[i] = np.nan
            continue

        # Truncate Y so it's exactly divisible
        Y_trunc = Y[: n_segments * s].reshape(n_segments, s)
        t = np.arange(s)

        # Local polynomial detrend per segment
        rms = np.zeros(n_segments)
        for j in range(n_segments):
            seg = Y_trunc[j]
            # Fit polynomial of given order
            coeffs = P.polyfit(t, seg, order)
            trend = P.polyval(t, coeffs)
            rms[j] = np.sqrt(np.mean((seg - trend) ** 2))

        fluct[i] = np.sqrt(np.mean(rms ** 2))

    # 3. Log-log regression → scaling exponent α
    mask = np.isfinite(fluct) & (fluct > 0)
    log_s = np.log(scales[mask])
    log_f = np.log(fluct[mask])
    alpha, intercept = np.polyfit(log_s, log_f, 1)

    # R²
    pred = alpha * log_s + intercept
    ss_res = np.sum((log_f - pred) ** 2)
    ss_tot = np.sum((log_f - np.mean(log_f)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-12)

    return scales, fluct, float(alpha), float(r2)


def dfa_multifractal(series: np.ndarray, q: np.ndarray, **kw) -> np.ndarray:
    """
    Generalized DFA → multifractal spectrum via q-th order fluctuations.
    F_q(s) = ( (1/N_s) Σ F^q(s) )^(1/q)

    Returns array of H(q) for each q. Monofractal if H(q) is flat.
    This implements the multifractal verification Stovall's framework demands.
    """
    x = np.asarray(series, dtype=float)
    N = len(x)
    Y = np.cumsum(x - np.mean(x))

    max_window = kw.get("max_window", N // 4)
    min_window = kw.get("min_window", 4)
    order = kw.get("order", 2)

    scales = np.unique(np.floor(
        np.logspace(np.log10(min_window), np.log10(max_window), 16)
    ).astype(int))
    scales = scales[scales >= order + 2]

    Fqs = np.zeros((len(q), len(scales)))
    for idx, s in enumerate(scales):
        n_seg = N // s
        Y_trunc = Y[: n_seg * s].reshape(n_seg, s)
        t = np.arange(s)
        rms = np.array([
            np.sqrt(np.mean((Y_trunc[j] - P.polyval(t, P.polyfit(t, Y_trunc[j], order))) ** 2))
            for j in range(n_seg)
        ])
        for qi, qq in enumerate(q):
            if qq == 0:
                Fqs[qi, idx] = np.exp(0.5 * np.mean(np.log(rms ** 2)))
            else:
                Fqs[qi, idx] = (np.mean(rms ** qq)) ** (1 / qq)

    Hq = np.zeros(len(q))
    for qi in range(len(q)):
        mask = np.isfinite(Fqs[qi]) & (Fqs[qi] > 0)
        slope, _ = np.polyfit(np.log(scales[mask]), np.log(Fqs[qi, mask]), 1)
        Hq[qi] = slope
    return Hq