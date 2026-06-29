"""
runner.py
---------
Production Dual-Clock Pipeline.
Regime Clock: Parallel DFA (Weekly)
Execution Clock: Daily Event Loop
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import logging
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy import stats

from data import fetch_prices, log_returns
from wavelets import cascade_denoise
from dfa import dfa
from crash_detector import MomentumCrashDetector
from regime import classify_regime
from strategy import AdaptiveStrategy
from risk import RiskManager, RiskConfig

# -------------------------------------------------------------
# LOGGING
# -------------------------------------------------------------
def setup_logger(ticker: str) -> logging.Logger:
    logger = logging.getLogger(f"QuantEngine_{ticker}")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    fh = logging.FileHandler(log_dir / f"{ticker}_run.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

# -------------------------------------------------------------
# MATHEMATICS
# -------------------------------------------------------------
def get_analytical_ci(n: int, H: float, alpha: float = 0.15) -> tuple[float, float]:
    """
    Analytical CI for Hurst Exponent centered on Null Hypothesis (H=0.5).
    alpha=0.15 implies 85% confidence. 
    For N=500, this yields CI ≈ [0.434, 0.566], preventing whipsaw.
    """
    se = (1.0 / np.sqrt(n)) * (1.0 + 0.5 * abs(H - 0.5))
    z = stats.norm.ppf(1 - alpha / 2)
    return 0.5 - z * se, 0.5 + z * se

# -------------------------------------------------------------
# PARALLEL DFA WORKER
# -------------------------------------------------------------
def _worker_dfa(args):
    idx, r_window, order = args
    if np.isnan(r_window).any() or len(r_window) < 50:
        return (idx, 0.5, 0.0)
    try:
        res = dfa(r_window, order=order)
        H_emp, r2 = (res[2], res[3]) if len(res) == 4 else (res[0], res[1])
        return (idx, float(H_emp) if np.isfinite(H_emp) else 0.5, float(r2))
    except Exception:
        return (idx, 0.5, 0.0)

# -------------------------------------------------------------
# PIPELINE
# -------------------------------------------------------------
def run_pipeline(
    ticker: str = "RELIANCE",
    start: str = "2016-01-01",
    end: str = "2024-01-01",
    window: int = 500,
    regime_step: int = 5,
    slip_bps: float = 5.0  # 5 bps is realistic for NSE largecaps
) -> pd.DataFrame:
    
    logger = setup_logger(ticker)
    logger.info("="*60)
    logger.info(f"INITIALIZING DUAL-CLOCK PIPELINE | {ticker} [{start} to {end}]")
    logger.info(f"Params: window={window}, regime_step={regime_step}, slip={slip_bps}bps")
    logger.info("="*60)

    # --- PHASE 1: DATA INGESTION ---
    logger.info("[1/5] Fetching Bhavcopy data...")
    px = fetch_prices(ticker, start, end)["Close"]
    r_raw = log_returns(px)
    dates = px.index
    
    # Data Quality Audit
    nan_count = np.isnan(r_raw).sum()
    zero_count = (r_raw == 0).sum()
    if nan_count > 0 or zero_count > 0:
        logger.warning(f"Data Quality: {nan_count} NaNs, {zero_count} Zeros found in raw data.")
    logger.info(f"      Loaded {len(px)} days | StdDev: {np.std(r_raw):.5f}")

    # --- PHASE 2: GLOBAL DENOISE ---
    logger.info("[2/5] Applying Wavelet Denoise (Sym8, Single Pass)...")
    r_clean, winfo = cascade_denoise(r_raw, wavelet="sym8", threshold_mode="bayes")
    r_clean = np.nan_to_num(r_clean, nan=0.0) # Patch edge artifacts
    logger.info(f"      Noise σ: {winfo['sigma_noise']:.6f} | SNR: {winfo['snr_improvement_db']:.2f} dB")

    # --- PHASE 3: REGIME CLOCK (PARALLEL) ---
    logger.info(f"[3/5] Regime Clock: Scatter-Gather Parallel DFA...")
    tasks = [(t_idx, r_clean[t_idx - window : t_idx], 2) 
             for t_idx in range(window, len(r_clean), regime_step)]
    
    regime_data = {}
    with ProcessPoolExecutor(max_workers=8) as executor:
        for idx, H_emp, r2 in executor.map(_worker_dfa, tasks):
            regime_data[idx] = (H_emp, r2)
            
    regime_dates = sorted(regime_data.keys())
    if not regime_dates:
        logger.error("Regime Clock failed to compute any data. Aborting.")
        return pd.DataFrame()
    logger.info(f"      Computed {len(regime_data)} regime nodes.")

    # --- PHASE 4: EXECUTION CLOCK (DAILY LOOP) ---
    logger.info("[4/5] Execution Clock: Daily Event-Driven Loop...")
    detector = MomentumCrashDetector()
    strategy = AdaptiveStrategy()
    risk_mgr = RiskManager(RiskConfig(target_vol_annual=0.12))

    rows = []
    equity = 1.0
    prev_sized = 0.0
    next_regime_idx = 0
    current_H = regime_data[regime_dates[next_regime_idx]][0]
    next_H = current_H
    last_regime_date = regime_dates[next_regime_idx]

    for t_idx in range(window, len(r_raw)):
        current_date = dates[t_idx]
        
        # 1. Update Regime Clock State (STEP-HOLD)
        if t_idx >= regime_dates[next_regime_idx]:
            last_regime_date = regime_dates[next_regime_idx]
            current_H = regime_data[last_regime_date][0]
            if next_regime_idx + 1 < len(regime_dates):
                next_regime_idx += 1
                next_H = regime_data[regime_dates[next_regime_idx]][0]
            else:
                next_H = current_H
                
        # 2. Linear interpolation STRICTLY for dH/dt velocity calculation
        steps = max(1, regime_dates[next_regime_idx] - last_regime_date)
        H_interp = current_H + (next_H - current_H) * ((t_idx - last_regime_date) / steps)

        # 3. Calculate CI based on the HELD State (Not interpolated!)
        ci_lo, ci_hi = get_analytical_ci(window, current_H, alpha=0.15)
        sig_bool = (current_H < ci_lo) or (current_H > ci_hi)

        # 4. Crash detector uses interpolated H for smooth velocity curve
        crash_sig = detector.update(H_interp)
        
        # 5. Classify regime uses HELD State
        classification = classify_regime(current_H, ci_lo, ci_hi, sig_bool, crash_sig)

        # 6. Strategy & Risk (unchanged)
        r_hist = r_clean[t_idx - window : t_idx]
        px_hist = px.values[t_idx - window : t_idx]

        position = strategy.decide(px_hist, classification, r_hist)
        sized = risk_mgr.size(
            position.target_weight, r_hist,
            crash_mode=(classification.regime.value == "crash_warning")
        )

        # 7. Friction-Aware P&L
        turnover = abs(sized - prev_sized)
        friction = turnover * (slip_bps / 10000.0)
        fwd_ret = r_raw[t_idx]
        equity *= (1 + (sized * fwd_ret) - friction)
        risk_mgr.update_equity(equity)

        # 8. State tracking
        rows.append({
            "date": current_date, "H": current_H, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "dH_dt": crash_sig.dH_dt, "regime": classification.regime.value,
            "sized_weight": sized, "turnover": turnover, "equity": equity
        })
        prev_sized = sized

    # --- PHASE 5: ANALYTICS ---
    logger.info("[5/5] Computing Performance Analytics...")
    df = pd.DataFrame(rows).set_index("date")
    
    n_years = (df.index[-1] - df.index[0]).days / 365.25
    cagr = (equity ** (1 / n_years) - 1) if n_years > 0 else 0
    daily_rets = df['equity'].pct_change().dropna()
    sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252) if daily_rets.std() > 0 else 0
    max_dd = (df['equity'] / df['equity'].cummax() - 1).min()
    
    logger.info("="*60)
    logger.info("BACKTEST COMPLETE")
    logger.info(f"  Final Equity : {equity:.3f}")
    logger.info(f"  CAGR         : {cagr*100:+.2f}%")
    logger.info(f"  Sharpe Ratio : {sharpe:.2f}")
    logger.info(f"  Max Drawdown : {max_dd*100:.2f}%")
    logger.info(f"  Avg Turnover : {df['turnover'].mean()*100:.2f}% per day")
    logger.info("="*60)
    
    return df


def plot_diagnostics(df: pd.DataFrame, ticker: str):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)

    # 1. Hurst with Dynamic CI
    axes[0].plot(df.index, df["H"], color="navy", lw=0.8, label="Hurst H")
    axes[0].fill_between(df.index, df["ci_lo"], df["ci_hi"], color="navy", alpha=0.1, label="85% CI (Random Walk Null)")
    axes[0].axhline(0.5, color="black", ls="--", lw=0.5)
    axes[0].set_ylabel("Hurst H")
    axes[0].legend(loc="upper left", fontsize=8)

    # 2. dH/dt
    axes[1].plot(df.index, df["dH_dt"], color="darkred", lw=0.8)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_ylabel("dH/dt")

    # 3. Position Weight
    axes[2].fill_between(df.index, df["sized_weight"], alpha=0.4, color="steelblue")
    axes[2].axhline(0, color="black", lw=0.5)
    axes[2].set_ylabel("Sized Weight")

    # 4. Equity
    axes[3].plot(df.index, df["equity"], color="darkgreen", lw=1.0)
    axes[3].set_ylabel("Equity")

    # 5. Regime
    colors = {"random_walk": "gray", "fractal_trend": "green", "fractal_revert": "blue", "crash_warning": "red"}
    for regime, color in colors.items():
        sub = df[df["regime"] == regime]
        axes[4].scatter(sub.index, sub["regime"], c=color, s=4, label=regime)
    axes[4].legend(loc="upper right", fontsize=8, ncol=4)
    
    plt.suptitle(f"{ticker} — Production Hurst Pipeline", y=1.01)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = run_pipeline(
        ticker="RELIANCE", 
        start="2016-01-01", 
        end="2026-06-25",
        regime_step=20,
        slip_bps=5.0
    )
    if not df.empty:
        plot_diagnostics(df, "RELIANCE")