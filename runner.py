"""
runner.py
---------
End-to-end pipeline:

  raw price (NSE) → wavelet denoise → DFA-Hurst rolling
                  → bootstrap significance
                  → dH/dt crash detector
                  → regime classifier
                  → adaptive strategy
                  → risk manager
                  → backtest equity curve
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys


from data import fetch_prices, log_returns
from wavelets import cascade_denoise
from dfa import dfa
from rolling_hurst import rolling_hurst
from crash_detector import MomentumCrashDetector
from regime import classify_regime
from strategy import AdaptiveStrategy
from risk import RiskManager, RiskConfig

sys.path.append(str(Path(__file__).parent))

def run_pipeline(
    ticker: str = "RELIANCE",
    start: str = "2015-01-01",
    end: str = "2024-01-01",
    window: int = 500,
    step: int = 5,
) -> pd.DataFrame:
    print(f"[1/8] Fetching {ticker} from NSE …")
    px = fetch_prices(ticker, start, end, bhavcopy_dir=Path("data/bhavcopy/nse_bhavcopy"))["Close"]

    print("[2/8] Computing log returns …")
    r = log_returns(px)

    print("[3/8] Wavelet denoising (sym8) …")
    r_clean, winfo = cascade_denoise(r, wavelet="sym8", threshold_mode="bayes")
    print(f"      noise σ = {winfo['sigma_noise']:.6f}, SNR ≈ {winfo['snr_improvement_db']:.2f} dB")

    print("[4/8] Rolling DFA-Hurst + bootstrap …")
    H_table = rolling_hurst(r_clean, window=window, step=step,
                            n_bootstrap=500, order=2)

    print("[5/8] Streaming through crash detector + regime classifier …")
    detector = MomentumCrashDetector()
    strategy = AdaptiveStrategy()
    risk_mgr = RiskManager(RiskConfig(target_vol_annual=0.12))

    rows = []
    equity = 1.0
    prices_arr = px.values

    for k, row in enumerate(H_table):
        t_idx, H, r2, ci_lo, ci_hi, pval, sig = row
        t_idx = int(t_idx)
        if t_idx >= len(prices_arr):
            break

        sig_bool = bool(sig)
        crash_sig = detector.update(H)
        classification = classify_regime(H, ci_lo, ci_hi, sig_bool, crash_sig)

        position = strategy.decide(prices_arr[:t_idx], classification)
        sized = risk_mgr.size(position.target_weight, r_clean[:t_idx],
                              crash_mode=classification.regime.value == "crash_warning")

        # 1-step P&L
        fwd_ret = r[t_idx] if t_idx < len(r) else 0.0
        equity *= (1 + sized * fwd_ret)
        risk_mgr.update_equity(equity)

        rows.append({
            "date": px.index[t_idx] if t_idx < len(px.index) else None,
            "H": H, "H_ci_lo": ci_lo, "H_ci_hi": ci_hi,
            "p_value": pval, "significant": sig_bool,
            "dH_dt": crash_sig.dH_dt,
            "crash_state": crash_sig.state.value,
            "regime": classification.regime.value,
            "confidence": classification.confidence,
            "raw_weight": position.target_weight,
            "sized_weight": sized,
            "equity": equity,
            "rationale": position.rationale,
        })

    df = pd.DataFrame(rows).dropna(subset=["date"]).set_index("date")
    print(f"[6/8] Done. Final equity: {equity:.3f}")
    return df


def plot_diagnostics(df: pd.DataFrame, ticker: str = "RELIANCE"):
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(df.index, df["H"], color="navy", lw=1.0, label="Rolling H (DFA2)")
    axes[0].fill_between(df.index, df["H_ci_lo"], df["H_ci_hi"], alpha=0.2, color="navy")
    axes[0].axhline(0.5, color="black", ls="--", lw=0.8)
    axes[0].set_ylabel("Hurst H")
    axes[0].legend(loc="upper left")

    axes[1].plot(df.index, df["dH_dt"], color="darkred", lw=1.0, label="dH/dt")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_ylabel("Velocity of H")
    axes[1].legend(loc="upper left")

    crash_idx = df[df["crash_state"] == "crash_imminent"].index
    axes[2].plot(df.index, df["equity"], color="darkgreen", lw=1.0, label="Equity")
    for d in crash_idx:
        axes[2].axvline(d, color="red", alpha=0.3, lw=0.5)
    axes[2].set_ylabel("Equity")
    axes[2].legend(loc="upper left")

    regime_colors = {
        "random_walk": "gray",
        "fractal_trend": "green",
        "fractal_revert": "blue",
        "crash_warning": "red",
    }
    for regime, color in regime_colors.items():
        sub = df[df["regime"] == regime]
        axes[3].scatter(sub.index, sub["regime"], c=color, s=6, label=regime)
    axes[3].set_ylabel("Regime")
    axes[3].legend(loc="upper right", fontsize=8)

    plt.suptitle(f"{ticker} (NSE) — Trend-Aware Hurst Pipeline Diagnostics")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Testing with Reliance Industries on NSE
    df = run_pipeline("RELIANCE", "2016-01-01", "2026-06-25")
    plot_diagnostics(df, "RELIANCE")