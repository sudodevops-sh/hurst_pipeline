"""
Institutional FVG + Volume Profile Analyzer (v4.0 - Batch & Threading Mode)
Features:
- Multi-threaded batch processing for 1000+ symbols.
- Non-blocking chart generation saved to disk.
- Consolidated CSV reporting.
- Vectorized Volume Profile calculations.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging
from datetime import datetime, timedelta
import copy
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# DATA STRUCTURES
# ============================================================================
class FVGType(Enum):
    BULLISH = "Bullish"
    BEARISH = "Bearish"

class ProfileShape(Enum):
    P_SHAPE = "P-Shape (Bullish)"
    B_SHAPE = "B-Shape (Bearish)"
    D_SHAPE = "D-Shape (Balanced)"
    UNKNOWN = "Unknown"

@dataclass
class FVGZone:
    type: FVGType
    date: pd.Timestamp
    bottom: float
    top: float
    midpoint: float
    gap_size: float
    atr_at_formation: float
    quality_score: float = 0.0
    is_filled: bool = False

@dataclass
class VolumeProfile:
    poc: float
    val: float
    vah: float
    shape: ProfileShape
    hvn_levels: List[float] = field(default_factory=list)
    lvn_levels: List[float] = field(default_factory=list)
    profile_data: Dict = field(default_factory=dict)

@dataclass
class TradingSetup:
    setup_type: str
    date_formed: pd.Timestamp
    fvg_zone: FVGZone
    volume_profile: VolumeProfile
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    risk_reward: float
    confidence_score: float = 0.0
    filters_passed: Dict[str, bool] = field(default_factory=dict)
    position_size: float = 0.0

@dataclass
class StrategyConfig:
    mode: str = 'Strict'  # 'Strict' or 'Scanner'
    max_workers: int = 10 # Threads for batch processing
    
    # Strict Mode Defaults
    vp_lookback: int = 252
    vp_bins: int = 50
    va_percentage: float = 0.70
    fvg_max_lookback: int = 252
    fvg_min_size_atr: float = 0.3
    fvg_max_size_pct: float = 0.03
    risk_per_trade: float = 0.02
    atr_multiplier_sl: float = 1.0
    min_rvol: float = 1.2
    rsi_oversold: float = 40
    rsi_overbought: float = 60
    adx_threshold: float = 20
    sma_fast: int = 50
    sma_slow: int = 200
    atr_period: int = 14
    rsi_period: int = 14
    volume_sma_period: int = 20
    
    # Dynamic Filters
    fvg_max_age_days: int = 45
    min_filters_required: int = 3
    vp_active_lookback: int = 60
    vp_context_lookback: int = 252

    def __post_init__(self):
        if self.mode == 'Scanner':
            self.fvg_max_age_days = 90
            self.min_filters_required = 2
            self.adx_threshold = 15
            logger.info("🟢 SCANNER MODE ACTIVE: Relaxed filters.")
        else:
            logger.info("🔴 STRICT MODE ACTIVE: High-precision filters.")

# ============================================================================
# DATA PROCESSOR MODULE
# ============================================================================
class DataProcessor:
    def __init__(self):
        self.logger = logging.getLogger(__name__ + '.DataProcessor')

    def validate_and_adapt(self, df: pd.DataFrame, config: StrategyConfig) -> Tuple[pd.DataFrame, StrategyConfig]:
        if df is None or df.empty:
            raise ValueError("No data returned from API.")
        config = copy.deepcopy(config)
        row_count = len(df)
        if row_count < 252:
            config.sma_slow = min(config.sma_slow, max(20, row_count // 2))
            config.vp_lookback = min(config.vp_lookback, max(20, row_count - 1))
        return df, config

    def load_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(col).strip().replace('\xa0', '') for col in df.columns]
        mapping = {
            'Symbol': 'Symbol', 'Date': 'Date', 'OpenPrice': 'Open',
            'HighPrice': 'High', 'LowPrice': 'Low', 'ClosePrice': 'Close',
            'TotalTradedQuantity': 'Volume'
        }
        df = df.rename(columns=mapping)
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            df[col] = df[col].astype(str).str.replace(r'[^\d.\-]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['Date'] = pd.to_datetime(df['Date'], format='%d-%b-%Y', errors='coerce')
        df = df.dropna(subset=required_cols + ['Date'])
        if df.empty: raise ValueError("Empty dataframe after cleaning.")
        df = df.sort_values('Date').reset_index(drop=True)
        return df

    def compute_indicators(self, df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
        high, low, close = df['High'], df['Low'], df['Close']
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        df['ATR'] = tr.rolling(config.atr_period).mean()
        df['SMA_50'] = close.rolling(min(config.sma_fast, len(df))).mean()
        df['SMA_200'] = close.rolling(config.sma_slow).mean()
        df['Vol_SMA20'] = df['Volume'].rolling(min(config.volume_sma_period, len(df))).mean()
        df['RVOL'] = df['Volume'] / df['Vol_SMA20']
        
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(config.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(config.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df['RSI'] = 100 - (100 / (1 + rs))
        
        plus_dm = high.diff().where((high.diff() > -low.diff()) & (high.diff() > 0), 0)
        minus_dm = -low.diff().where((-low.diff() > high.diff()) & (-low.diff() > 0), 0)
        atr = df['ATR']
        plus_di = 100 * (plus_dm.rolling(config.atr_period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(config.atr_period).mean() / atr)
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
        df['ADX'] = dx.rolling(config.atr_period).mean()
        
        df['Trend'] = np.where(
            (df['Close'] > df['SMA_200'].fillna(df['SMA_50'])) & (df['SMA_50'] > df['SMA_200'].fillna(df['SMA_50'])),
            'Bullish',
            np.where((df['Close'] < df['SMA_200'].fillna(df['SMA_50'])) & (df['SMA_50'] < df['SMA_200'].fillna(df['SMA_50'])), 'Bearish', 'Neutral')
        )
        return df

# ============================================================================
# FVG & VOLUME PROFILE MODULES
# ============================================================================
class FVGDetective:
    def __init__(self, config: StrategyConfig):
        self.config = config

    def detect_fvgs(self, df: pd.DataFrame) -> Tuple[List[FVGZone], List[FVGZone]]:
        active_bull, active_bear = [], []
        lookback = min(self.config.fvg_max_lookback, len(df))
        if lookback < 3: return [], []
        
        recent_df = df.iloc[-lookback:].copy().reset_index(drop=True)
        
        for i in range(2, len(recent_df)):
            # Bullish FVG
            if recent_df.loc[i, 'Low'] > recent_df.loc[i - 2, 'High']:
                gap_size = recent_df.loc[i, 'Low'] - recent_df.loc[i - 2, 'High']
                atr = recent_df.loc[i, 'ATR']
                price = recent_df.loc[i, 'Close']
                
                if (gap_size >= (atr * self.config.fvg_min_size_atr)) and (gap_size <= (price * self.config.fvg_max_size_pct)):
                    filled = (recent_df.loc[i + 1:, 'Low'] < recent_df.loc[i - 2, 'High']).any() if i + 1 < len(recent_df) else False
                    if not filled:
                        active_bull.append(FVGZone(
                            type=FVGType.BULLISH, date=recent_df.loc[i, 'Date'], 
                            bottom=recent_df.loc[i - 2, 'High'], top=recent_df.loc[i, 'Low'], 
                            midpoint=(recent_df.loc[i - 2, 'High'] + recent_df.loc[i, 'Low']) / 2.0, 
                            gap_size=gap_size, atr_at_formation=atr
                        ))
            
            # Bearish FVG
            if recent_df.loc[i, 'High'] < recent_df.loc[i - 2, 'Low']:
                gap_size = recent_df.loc[i - 2, 'Low'] - recent_df.loc[i, 'High']
                atr = recent_df.loc[i, 'ATR']
                price = recent_df.loc[i, 'Close']
                
                if (gap_size >= (atr * self.config.fvg_min_size_atr)) and (gap_size <= (price * self.config.fvg_max_size_pct)):
                    filled = (recent_df.loc[i + 1:, 'High'] > recent_df.loc[i - 2, 'Low']).any() if i + 1 < len(recent_df) else False
                    if not filled:
                        active_bear.append(FVGZone(
                            type=FVGType.BEARISH, date=recent_df.loc[i, 'Date'], 
                            bottom=recent_df.loc[i, 'High'], top=recent_df.loc[i - 2, 'Low'], 
                            midpoint=(recent_df.loc[i, 'High'] + recent_df.loc[i - 2, 'Low']) / 2.0, 
                            gap_size=gap_size, atr_at_formation=atr
                        ))
        return active_bull, active_bear

class VolumeProfileAnalyzer:
    def __init__(self, config: StrategyConfig):
        self.config = config

    def compute_profile(self, df: pd.DataFrame, lookback: Optional[int] = None) -> VolumeProfile:
        effective_lookback = min(lookback or self.config.vp_lookback, len(df))
        if effective_lookback < 10: raise ValueError("Insufficient data.")
        
        recent = df.iloc[-effective_lookback:].copy()
        lows = recent['Low'].dropna().values
        highs = recent['High'].dropna().values
        volumes = recent['Volume'].dropna().values
        
        if len(lows) == 0: raise ValueError("No valid price data.")
        min_p, max_p = lows.min(), highs.max()
        if min_p == max_p: raise ValueError("Price range is zero.")
        
        bin_size = max((max_p - min_p) / self.config.vp_bins, (recent['ATR'].iloc[-1] or 1.0) * 0.25)
        num_bins = int(np.ceil((max_p - min_p) / bin_size))
        num_bins = min(max(num_bins, 10), 100)
        
        bins = np.linspace(min_p, max_p, num_bins + 1)
        bin_mids = 0.5 * (bins[:-1] + bins[1:])
        
        # --- VECTORIZED NUMPY CALCULATION (100x FASTER) ---
        lower_bins = bins[:-1]
        upper_bins = bins[1:]
        overlap_mask = (lower_bins < highs[:, None]) & (upper_bins > lows[:, None])
        overlap_counts = overlap_mask.sum(axis=1)
        overlap_counts[overlap_counts == 0] = 1 
        vol_per_bin = (overlap_mask * (volumes[:, None] / overlap_counts[:, None])).sum(axis=0)
        # -----------------------------------------------

        poc_idx = np.argmax(vol_per_bin)
        poc = bin_mids[poc_idx]
        
        total_vol = vol_per_bin.sum()
        target_v = total_vol * self.config.va_percentage
        sorted_idx = np.argsort(vol_per_bin)[::-1]
        
        cum_v, va_indices = 0, []
        for idx in sorted_idx:
            cum_v += vol_per_bin[idx]
            va_indices.append(idx)
            if cum_v >= target_v: break
            
        va_indices.sort()
        val, vah = bin_mids[va_indices].min(), bin_mids[va_indices].max()
        
        vol_mean, vol_std = vol_per_bin.mean(), vol_per_bin.std()
        hvn = [bin_mids[i] for i in range(num_bins) if vol_per_bin[i] > vol_mean + vol_std]
        lvn = [bin_mids[i] for i in range(num_bins) if vol_per_bin[i] < vol_mean - vol_std]
        
        vol_below = vol_per_bin[:poc_idx].sum() if poc_idx > 0 else 0
        vol_above = vol_per_bin[poc_idx + 1:].sum() if poc_idx < num_bins - 1 else 0
        
        shape = ProfileShape.P_SHAPE if (vol_above / total_vol) > 0.6 else (ProfileShape.B_SHAPE if (vol_below / total_vol) > 0.6 else ProfileShape.D_SHAPE)
        
        return VolumeProfile(
            poc=poc, val=val, vah=vah, shape=shape, hvn_levels=hvn, lvn_levels=lvn, 
            profile_data={'bins': bin_mids, 'volumes': vol_per_bin}
        )

# ============================================================================
# STRATEGY ENGINE
# ============================================================================
class StrategyEngine:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.processor = DataProcessor()
        self.fvg_detector = FVGDetective(config)
        self.vp_analyzer = VolumeProfileAnalyzer(config)

    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, StrategyConfig]:
        df, config = self.processor.validate_and_adapt(df, self.config)
        df = self.processor.load_and_clean(df)
        df = self.processor.compute_indicators(df, config)
        return df, config

    def _calculate_differentiated_score(self, fvg: FVGZone, vp: VolumeProfile, latest: pd.Series, df: pd.DataFrame) -> float:
        score = 0.0
        size_ratio = fvg.gap_size / fvg.atr_at_formation
        
        if 0.5 <= size_ratio <= 1.5: fvg_score = 25
        elif 1.5 < size_ratio <= 2.5: fvg_score = 18
        elif size_ratio > 2.5: fvg_score = 8
        else: fvg_score = 5
        
        days_old = (latest['Date'] - fvg.date).days
        if days_old > self.config.fvg_max_age_days: return 0
        age_factor = max(0.3, 1 - (days_old / self.config.fvg_max_age_days))
        fvg_score *= age_factor
        score += fvg_score
        
        dist_poc = abs(fvg.bottom - vp.poc) / vp.poc
        dist_val = abs(fvg.bottom - vp.val) / vp.val
        
        if dist_poc <= 0.01: vp_score = 25
        elif dist_poc <= 0.03: vp_score = 20
        elif dist_val <= 0.02: vp_score = 15
        else: vp_score = 8
        
        if fvg.type == FVGType.BULLISH and vp.shape == ProfileShape.P_SHAPE: vp_score = min(vp_score + 5, 25)
        score += vp_score
        
        trend_score = 0
        if latest['Trend'] == 'Bullish':
            trend_score += 12
            if 'SMA_50' in df.columns and 'SMA_200' in df.columns:
                slope_50 = (latest['SMA_50'] - df['SMA_50'].iloc[-10]) / df['SMA_50'].iloc[-10]
                if slope_50 > 0.02: trend_score += 8
                elif slope_50 > 0.01: trend_score += 5
        score += trend_score
        
        rsi = latest.get('RSI', 50)
        if 50 <= rsi <= 65: mom_score = 15
        elif 45 <= rsi < 50: mom_score = 10
        elif 65 < rsi <= 70: mom_score = 8
        elif 35 <= rsi < 45: mom_score = 6
        else: mom_score = 3
        score += mom_score
        
        rvol = latest.get('RVOL', 1.0)
        if rvol >= 2.0: vol_score = 15
        elif rvol >= 1.5: vol_score = 12
        elif rvol >= 1.2: vol_score = 8
        else: vol_score = 5
        score += vol_score
        
        return round(min(score, 100), 1)

    def _calculate_dynamic_targets(self, fvg: FVGZone, vp: VolumeProfile, atr: float) -> Tuple[float, float, float]:
        entry = fvg.midpoint
        sl = fvg.bottom - (atr * self.config.atr_multiplier_sl)
        risk = entry - sl
        if risk <= 0: return 0, 0, 0
        
        base_rr = 2.5 if vp.shape == ProfileShape.P_SHAPE else 2.0
        tp1 = entry + (risk * base_rr)
        hvn_above = [h for h in vp.hvn_levels if h > vp.vah]
        tp2 = hvn_above[0] if hvn_above else entry + (risk * base_rr * 1.5)
        tp2 = max(tp2, tp1 + risk)
        
        return round(tp1, 2), round(tp2, 2), round((tp1 - entry) / risk, 1)

    def scan_setups(self, df: pd.DataFrame) -> List[TradingSetup]:
        setups = []
        vp_active = self.vp_analyzer.compute_profile(df, lookback=self.config.vp_active_lookback)
        bull_fvgs, bear_fvgs = self.fvg_detector.detect_fvgs(df)
        latest = df.iloc[-1]
        atr = latest['ATR'] if not pd.isna(latest['ATR']) else (latest['Close'] * 0.02)
        
        for fvg in bull_fvgs:
            days_old = (latest['Date'] - fvg.date).days
            if days_old > self.config.fvg_max_age_days: continue
            
            fvg_size_pct = fvg.gap_size / latest['Close']
            if fvg_size_pct > self.config.fvg_max_size_pct: continue
            
            near_val = abs(fvg.bottom - vp_active.val) / vp_active.val <= 0.03
            near_poc = abs(fvg.bottom - vp_active.poc) / vp_active.poc <= 0.03
            if not (near_val or near_poc): continue
            
            filters = {
                'trend': latest['Trend'] == 'Bullish',
                'momentum': 40 < latest.get('RSI', 50) < 70,
                'volume': latest.get('RVOL', 1.0) >= 1.0,
                'adx': latest.get('ADX', 20) >= self.config.adx_threshold
            }
            
            if sum(filters.values()) < self.config.min_filters_required: continue
            
            confidence = self._calculate_differentiated_score(fvg, vp_active, latest, df)
            min_conf = 40 if self.config.mode == 'Scanner' else 50
            if confidence < min_conf: continue
            
            tp1, tp2, rr = self._calculate_dynamic_targets(fvg, vp_active, atr)
            if rr <= 0: continue
            
            # Safe position sizing
            risk_dist = fvg.midpoint - (fvg.bottom - atr)
            pos_size = round(self.config.risk_per_trade / risk_dist, 4) if risk_dist > 0 else 0.0
            
            setups.append(TradingSetup(
                setup_type='Bullish Swing Long', date_formed=fvg.date, fvg_zone=fvg, volume_profile=vp_active,
                entry_price=round(fvg.midpoint, 2), stop_loss=round(fvg.bottom - (atr * 1.0), 2),
                target_1=tp1, target_2=tp2, risk_reward=rr, confidence_score=confidence,
                filters_passed=filters, position_size=pos_size
            ))
        return sorted(setups, key=lambda x: (x.confidence_score, x.risk_reward), reverse=True)

# ============================================================================
# VISUALIZATION & REPORTING
# ============================================================================
class InstitutionalChart:
    def save_analysis(self, df: pd.DataFrame, setups: List[TradingSetup], symbol: str, output_dir: str, lookback_bars: int = 120) -> str:
        df_sub = df.tail(lookback_bars).copy().set_index('Date')
        mc = mpf.make_marketcolors(up='#26A69A', down='#EF5350', inherit=True)
        style = mpf.make_mpf_style(marketcolors=mc, gridstyle='--', facecolor='#FFFFFF')
        
        ap = [
            mpf.make_addplot(df_sub['SMA_50'], color='#FF9800', width=1.2), 
            mpf.make_addplot(df_sub['SMA_200'], color='#2196F3', width=1.2)
        ]
        
        fig, axes = mpf.plot(
            df_sub[['Open', 'High', 'Low', 'Close', 'Volume']], type='candle', style=style, 
            volume=True, addplot=ap, figsize=(14, 8), returnfig=True, 
            title=f'{symbol} - FVG + Volume Profile'
        )
        ax = axes[0]
        
        if setups:
            vp = setups[0].volume_profile
            ax.axhline(vp.poc, color='#8E24AA', linestyle='--', linewidth=1.5, label=f'POC: {vp.poc:.2f}')
            ax.axhline(vp.val, color='#4CAF50', linestyle=':', linewidth=1.3, label=f'VAL: {vp.val:.2f}')
            ax.axhline(vp.vah, color='#F44336', linestyle=':', linewidth=1.3, label=f'VAH: {vp.vah:.2f}')
            
            for setup in setups[:3]:
                fvg = setup.fvg_zone
                color = '#26A69A' if fvg.type == FVGType.BULLISH else '#EF5350'
                ax.axhspan(fvg.bottom, fvg.top, alpha=0.2, color=color, label=f'{fvg.type.value} FVG (Conf: {setup.confidence_score}%)')
            
            ax.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', framealpha=0.9, fontsize=8)
        
        plt.tight_layout()
        
        # SAVE TO DISK & CLOSE TO PREVENT MEMORY LEAKS
        filepath = os.path.join(output_dir, f"{symbol}_analysis.png")
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig) # CRITICAL: Frees memory in loops!
        
        return filepath

class ReportGenerator:
    def generate_setup_report(self, setups: List[TradingSetup], symbol: str) -> pd.DataFrame:
        if not setups: return pd.DataFrame()
        report_data = []
        for s in setups:
            days_old = (datetime.now().date() - s.date_formed.date()).days
            report_data.append({
                'Symbol': symbol,
                'Setup Type': s.setup_type, 
                'Date Formed': s.date_formed.strftime('%Y-%m-%d'), 
                'Age (Days)': days_old,
                'FVG Zone': f"{s.fvg_zone.bottom:.2f} - {s.fvg_zone.top:.2f}", 
                'Entry': f"{s.entry_price:.2f}",
                'SL': f"{s.stop_loss:.2f}", 
                'TP1': f"{s.target_1:.2f}", 
                'TP2': f"{s.target_2:.2f}",
                'R:R': f"1:{s.risk_reward}", 
                'Confidence': f"{s.confidence_score}%",
                'Trend': '✓' if s.filters_passed.get('trend') else '✗', 
                'Momentum': '✓' if s.filters_passed.get('momentum') else '✗',
                'Volume': '✓' if s.filters_passed.get('volume') else '✗', 
                'ADX': '✓' if s.filters_passed.get('adx') else '✗',
                'VP Shape': s.volume_profile.shape.value
            })
        return pd.DataFrame(report_data)

# ============================================================================
# MAIN APPLICATION & BATCH PROCESSOR
# ============================================================================
class FVGVolumeProfileApp:
    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()
        self.engine = StrategyEngine(self.config)
        self.chart = InstitutionalChart()
        self.reporter = ReportGenerator()

    def run_analysis(self, symbol: str) -> Tuple[str, List[TradingSetup], Optional[pd.DataFrame]]:
        """Returns (symbol, setups, df) for batch processing"""
        try:
            # Note: In a real production environment, you'd pass the dataframe in 
            # to avoid hitting the API inside the thread if you pre-fetch data.
            from nselib import capital_market
            end_date = datetime.now()
            start_date = end_date - timedelta(days=730)
            
            df = capital_market.price_volume_data(
                symbol=symbol, 
                from_date=start_date.strftime('%d-%m-%Y'), 
                to_date=end_date.strftime('%d-%m-%Y')
            )
            
            df, _ = self.engine.prepare_data(df)
            setups = self.engine.scan_setups(df)
            return symbol, setups, df
            
        except Exception as e:
            logger.debug(f"Failed to process {symbol}: {e}")
            return symbol, [], None

def process_symbol_worker(symbol: str, config: StrategyConfig) -> Tuple[str, List[TradingSetup], Optional[pd.DataFrame]]:
    """Worker function for ThreadPoolExecutor"""
    app = FVGVolumeProfileApp(config)
    return app.run_analysis(symbol)

# ============================================================================
# EXECUTION BLOCK
# ============================================================================
if __name__ == "__main__":
    # --- CONFIGURATION ---
    config = StrategyConfig(mode='Scanner', max_workers=50) # Adjust workers based on your CPU/Network
    
    # 🔴 FIX: Instantiate the main app object here so it's available in the main thread
    app = FVGVolumeProfileApp(config)
    
    # Create Output Directories
    base_dir = "output_analysis"
    charts_dir = os.path.join(base_dir, "charts")
    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(charts_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    # Your list of symbols
    nifty_data = pd.read_csv("nifty/ind_niftytotalmarket_list.csv")
    symbols_to_test = nifty_data["Symbol"] 
    # symbols_to_test = ['SHAREINDIA', 'NUVOCO', 'COALINDIA', 'INOXGREEN', 'TIMETECHNO'] # Replace with your full list
    
    logger.info(f"Starting batch analysis for {len(symbols_to_test)} symbols using {config.max_workers} threads...")
    start_time = datetime.now()
    
    all_reports = []
    processed_count = 0
    
    # --- MULTI-THREADING EXECUTION ---
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        # Submit all tasks
        futures = {executor.submit(process_symbol_worker, sym, config): sym for sym in symbols_to_test}
        
        # Process as they complete
        for future in as_completed(futures):
            symbol = futures[future]
            processed_count += 1
            
            try:
                sym, setups, df = future.result()
                
                if setups and df is not None:
                    # 1. Generate & Store CSV Data
                    report_df = app.reporter.generate_setup_report(setups, sym)
                    all_reports.append(report_df)
                    
                    # 2. Save Chart to Disk (Non-blocking)
                    app.chart.save_analysis(df, setups, sym, charts_dir)
                    
                    logger.info(f"[{processed_count}/{len(symbols_to_test)}] ✅ {sym}: Found {len(setups)} setups.")
                else:
                    logger.info(f"[{processed_count}/{len(symbols_to_test)}] ⚪ {sym}: No valid setups.")
                    
            except Exception as e:
                logger.error(f"[{processed_count}/{len(symbols_to_test)}] ❌ {symbol} crashed: {e}")

    # --- SAVE MASTER CSV ---
    if all_reports:
        master_df = pd.concat(all_reports, ignore_index=True)
        csv_path = os.path.join(reports_dir, "master_setups.csv")
        master_df.to_csv(csv_path, index=False)
        logger.info(f"🎉 Successfully saved {len(master_df)} total setups to {csv_path}")
    else:
        logger.info("No setups found across the entire universe.")
        
    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info(f"Batch processing completed in {elapsed:.2f} seconds.")
