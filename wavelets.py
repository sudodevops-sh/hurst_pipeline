"""
wavelets.py
-----------
Cascading Discrete Wavelet Transform (DWT) denoiser.

Key points (per Stovall-aligned paradigm):
  * Moving averages destroy fractal geometry (they introduce lag and
    low-pass smoothing that flattens multifractal spectra).
  * Wavelets localize in both time and frequency, preserving local
    non-linear structures while isolating white noise in detail
    coefficients at the finest scale.
  * We use Daubechies / Symlet families (compactly supported,
    orthonormal, approximately symmetric for Symlets).
"""
from __future__ import annotations
import numpy as np
import pywt
from typing import Tuple



def cascade_denoise(
    signal: np.ndarray,
    wavelet: str = "sym8",
    max_level: int | None = None,
    threshold_mode: str = "bayes",
    threshold_rule: str = "soft",
) -> Tuple[np.ndarray, dict]:
    """
    Multi-level wavelet denoising.

    Parameters
    ----------
    signal : 1D array
    wavelet : str, default 'sym8'
        Symlet-8 — near-symmetric, good for financial series.
    max_level : int
        Decomposition depth. Defaults to pywt's automatic maximum.
    threshold_mode : str
        'bayes'  -> Bayesian shrinkage (preferred for non-stationary noise)
        'visu'   -> Universal threshold (VisuShrink, sqrt(2*log N))
        'heursure' -> Heuristic SureShrink
    threshold_rule : 'soft' | 'hard'
        Soft thresholding preserves continuity (avoids spurious spikes).

    Returns
    -------
    denoised : np.ndarray
    info : dict with threshold values, levels, and SNR improvement.
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)

    if max_level is None:
        max_level = pywt.dwt_max_level(n, wavelet)

    # 1. Multilevel decomposition
    coeffs = pywt.wavedec(signal, wavelet, level=max_level, mode="periodization")

    # 2. Estimate noise sigma from finest-level detail (MAD estimator)
    detail_finest = coeffs[-1]
    sigma = np.median(np.abs(detail_finest - np.median(detail_finest))) / 0.6745

    # 3. Compute per-level thresholds
    thresholds = []
    for i, c in enumerate(coeffs[1:], start=1):
        if threshold_mode == "visu":
            lam = sigma * np.sqrt(2 * np.log(len(c)))
        elif threshold_mode == "heursure":
            lam = _heursure_threshold(c, sigma)
        elif threshold_mode == "bayes":
            lam = _bayes_threshold(c, sigma)
        else:
            raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
        thresholds.append(lam)

    # 4. Soft-threshold detail coefficients; keep approximations intact
    new_coeffs = [coeffs[0]]
    for c, lam in zip(coeffs[1:], thresholds):
        new_coeffs.append(pywt.threshold(c, value=lam, mode=threshold_rule))

    # 5. Reconstruction
    denoised = pywt.waverec(new_coeffs, wavelet, mode="periodization")[:n]

    # 6. Diagnostics
    noise_removed = signal - denoised
    snr_in = 10 * np.log10(np.var(signal) / np.var(noise_removed) + 1e-12)
    info = {
        "wavelet": wavelet,
        "levels": max_level,
        "sigma_noise": sigma,
        "thresholds": thresholds,
        "snr_improvement_db": float(snr_in),
    }
    return denoised, info


def _heursure_threshold(c: np.ndarray, sigma: float) -> float:
    n = len(c)
    s = np.sum(c ** 2) / n
    t = sigma * np.sqrt(2 * np.log(n))
    eta = (s - sigma ** 2) / s
    if eta < (1 + 4 * np.log(n) ** 1.5) / np.sqrt(n):
        return t  # use universal
    return min(t, _sure_threshold(c, sigma))


def _sure_threshold(c: np.ndarray, sigma: float) -> float:
    """SureShrink threshold via Stein's Unbiased Risk Estimate."""
    n = len(c)
    abs_c = np.sort(np.abs(c))
    risks = (n - 2 * np.arange(1, n + 1)
             + np.cumsum(abs_c ** 2)
             + (n - np.arange(1, n + 1)) * abs_c ** 2) / n
    best_idx = np.argmin(risks)
    return sigma * np.sqrt(max(risks[best_idx], 1e-12))


def _bayes_threshold(c: np.ndarray, sigma: float) -> float:
    """Bayesian posterior-median shrinkage (BayesThresh)."""
    beta = 1.0
    alpha = 2.0  # prior hyperparams ( empirical Bayes estimation below)
    # Empirical-Bayes moment matching
    m2 = np.mean(c ** 2)
    if m2 <= sigma ** 2:
        return np.sqrt(2) * sigma  # heavy-noise fallback
    nu = (m2 - sigma ** 2) * np.sqrt(alpha) / beta
    # posterior-median shrinkage factor
    tau2 = max(m2 - sigma ** 2, 1e-12)
    return sigma ** 2 / np.sqrt(tau2)  # Laplace-style approx