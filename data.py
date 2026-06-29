"""
data.py
-------
Raw OHLCV ingestion from NSE Bhavcopy archives.
Handles both legacy (pre-July 2024) and UDiFF (post-July 2024) formats.
Downloads are cached locally to avoid re-fetching.
"""
from __future__ import annotations
import re
import os
import numpy as np
import pandas as pd
import requests
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# Default cache directory
DEFAULT_BHAVCOPY_DIR = Path("data/bhavcopy/nse_bhavcopy")


# =============================================================================
# BHAVCOPY DOWNLOADER
# =============================================================================

class BhavcopyDownloader:
    """Downloads NSE Bhavcopy ZIP files, handling the mid-2024 format change."""
    
    # NSE migrated to UDiFF format on July 8, 2024
    CUTOFF_DATE = pd.to_datetime("2024-07-08")
    
    def __init__(self, cache_dir: Path = DEFAULT_BHAVCOPY_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = self._create_session()
    
    def _create_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        })
        # Establish session cookies
        try:
            session.get('https://www.nseindia.com', timeout=10)
        except Exception:
            pass
        return session
    
    def _get_url(self, date: pd.Timestamp) -> str:
        """Return appropriate URL based on date (legacy vs UDiFF)."""
        if date >= self.CUTOFF_DATE:
            # NEW FORMAT: CM-UDiFF
            date_str = date.strftime("%Y%m%d")
            return f"https://archives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date_str}_F_0000.csv.zip"
        else:
            # OLD FORMAT: Legacy Bhavcopy
            day_str = date.strftime("%d%b%Y").upper()
            year = date.strftime("%Y")
            month = date.strftime("%b").upper()
            return f"https://archives.nseindia.com/content/historical/EQUITIES/{year}/{month}/cm{day_str}bhav.csv.zip"
    
    def _file_exists(self, date: pd.Timestamp) -> bool:
        """Check if we already have this date's data OR if it previously failed."""
        date_str = date.strftime('%Y%m%d')
        csv_path = self.cache_dir / f"bhav_{date_str}.csv"
        failed_path = self.cache_dir / f"bhav_{date_str}.csv.failed"
        
        return csv_path.exists() or failed_path.exists()
    
    def download_date(self, date: pd.Timestamp, verbose: bool = False) -> bool:
        """Download bhavcopy for a single date. Returns True on success."""
        if self._file_exists(date):
            return True
        
        url = self._get_url(date)
        date_str = date.strftime('%Y%m%d')
        failed_path = self.cache_dir / f"bhav_{date_str}.csv.failed"
        
        try:
            resp = self._session.get(url, timeout=15)
            
            if resp.status_code != 200:
                if verbose:
                    print(f"      [SKIP] {date.strftime('%Y-%m-%d')} (HTTP {resp.status_code})")
                # MARK AS FAILED so we don't retry holidays/404s
                failed_path.touch()
                return False
            
            # Save ZIP temporarily
            zip_path = self.cache_dir / f"temp_{date_str}.zip"
            with open(zip_path, 'wb') as f:
                f.write(resp.content)
            
            # Extract CSV
            with zipfile.ZipFile(zip_path, 'r') as z:
                for name in z.namelist():
                    if name.endswith('.csv'):
                        out_path = self.cache_dir / f"bhav_{date_str}.csv"
                        with z.open(name) as source, open(out_path, 'wb') as target:
                            target.write(source.read())
            
            os.remove(zip_path)
            return True
            
        except Exception as e:
            if verbose:
                print(f"      [ERROR] {date.strftime('%Y-%m-%d')}: {e}")
            # MARK AS FAILED on network/zip errors
            failed_path.touch()
            return False
    
    def download_range(self, start: str, end: str, show_progress: bool = True) -> int:
        """Download bhavcopies for date range. Returns count of new downloads."""
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        
        # Cap end to today
        if end_dt > pd.Timestamp.now().normalize():
            end_dt = pd.Timestamp.now().normalize()
        
        current = start_dt
        total_days = (end_dt - start_dt).days + 1
        downloaded = 0
        skipped = 0
        failed = 0
        
        if show_progress:
            print(f"      Checking {total_days} days ({start_dt.date()} to {end_dt.date()})...")
            print(f"      Cache: {self.cache_dir}")
        
        while current <= end_dt:
            # Skip weekends
            if current.weekday() >= 5:
                current += timedelta(days=1)
                continue
            
            if self._file_exists(current):
                skipped += 1
            else:
                if self.download_date(current):
                    downloaded += 1
                else:
                    failed += 1
                # Small delay to be polite
                import time
                time.sleep(0.3)
            
            current += timedelta(days=1)
        
        if show_progress:
            print(f"      Done: {downloaded} downloaded, {skipped} cached, {failed} failed")
        
        return downloaded


# =============================================================================
# BHAVCOPY LOADER (handles both formats)
# =============================================================================

class BhavcopyLoader:
    """Loads and normalizes bhavcopy CSV files (legacy & UDiFF)."""
    
    # Legacy column mapping (Pre-July 2024)
    LEGACY_MAP = {
        'SYMBOL': 'symbol', 'SERIES': 'series',
        'OPEN': 'open', 'HIGH': 'high', 'LOW': 'low', 'CLOSE': 'close',
        'LAST': 'last', 'PREVCLOSE': 'prev_close',
        'TOTTRDQTY': 'volume', 'TOTTRDVAL': 'traded_value',
        'TOTALTRADES': 'n_trades', 'ISIN': 'isin',
    }

    # UDiFF column mapping (Post-July 2024)
    UDIFF_MAP = {
        'TckrSymb': 'symbol', 'SctySrs': 'series',
        'OpnPric': 'open', 'HghPric': 'high', 'LwPric': 'low', 'ClsPric': 'close',
        'LastPric': 'last', 'PrvsClsgPric': 'prev_close',
        'TtlTradgVol': 'volume', 'TtlTrfVal': 'traded_value',
        'TtlNbOfTxsExctd': 'n_trades', 'ISIN': 'isin',
    }

    def __init__(self, cache_dir: Path = DEFAULT_BHAVCOPY_DIR):
        self.cache_dir = Path(cache_dir)
    
    def _parse_date_from_filename(self, name: str) -> Optional[pd.Timestamp]:
        """Extract date from bhavcopy filename."""
        # bhav_20240625.csv or BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv
        m = re.search(r'(\d{8})', name)
        if m:
            return pd.to_datetime(m.group(1), format='%Y%m%d')
        # Legacy: cm01JAN2014bhav.csv
        m = re.match(r'cm(\d{2})([A-Z]{3})(\d{4})bhav', name, re.IGNORECASE)
        if m:
            return pd.to_datetime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", format='%d-%b-%Y')
        return None
    
    def _detect_format(self, df: pd.DataFrame) -> str:
        """Detect if CSV is legacy or UDiFF format."""
        if 'TckrSymb' in df.columns:
            return 'udiff'
        elif 'SYMBOL' in df.columns:
            return 'legacy'
        return 'unknown'
    
    def _normalize(self, df: pd.DataFrame, fmt: str) -> pd.DataFrame:
        """Normalize column names based on format."""
        if fmt == 'udiff':
            df = df.rename(columns=self.UDIFF_MAP)
        elif fmt == 'legacy':
            df = df.rename(columns=self.LEGACY_MAP)
        else:
            raise ValueError(f"Unknown format: {fmt}")
        
        # Clean column names (remove pipes/spaces from NSE quirks)
        df.columns = df.columns.str.strip().str.replace('|', '', regex=False)
        
        required = ['symbol', 'series', 'open', 'high', 'low', 'close', 'volume']
        available = [c for c in required if c in df.columns]
        return df[available].copy()
    
    def load_ticker(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """
        Load OHLCV data for a single ticker from cached bhavcopy files.
        
        Returns DataFrame with Date index and Open, High, Low, Close, Volume columns.
        """
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        
        files = sorted(self.cache_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No bhavcopy files found in {self.cache_dir}. "
                "Run download first or check path."
            )
        
        rows = []
        for f in files:
            dt = self._parse_date_from_filename(f.name)
            if dt is None or not (start_dt <= dt <= end_dt):
                continue
            
            try:
                df = pd.read_csv(f, low_memory=False)
                df.columns = df.columns.str.strip().str.replace('|', '', regex=False)
                
                fmt = self._detect_format(df)
                if fmt == 'unknown':
                    continue
                
                df = self._normalize(df, fmt)
                
                # Filter EQ series and specific ticker
                df = df[(df['series'] == 'EQ') & (df['symbol'] == ticker.upper())]
                
                if not df.empty:
                    row = df.iloc[0].to_dict()
                    row['Date'] = dt
                    rows.append(row)
                    
            except Exception:
                continue
        
        if not rows:
            raise ValueError(
                f"No data found for {ticker} between {start} and {end}. "
                f"Checked {len(files)} files in {self.cache_dir}"
            )
        
        result = pd.DataFrame(rows)
        result['Date'] = pd.to_datetime(result['Date']).dt.normalize()
        result = result.set_index('Date').sort_index()
        
        # Ensure proper types
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col.lower() in result.columns:
                result = result.rename(columns={col.lower(): col})
        
        result = result[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
        result = result.replace(0, np.nan).dropna()
        
        return result
    
    def list_available_dates(self) -> pd.DatetimeIndex:
        """List all dates available in cache."""
        files = self.cache_dir.glob("*.csv")
        dates = []
        for f in files:
            dt = self._parse_date_from_filename(f.name)
            if dt:
                dates.append(dt)
        return pd.DatetimeIndex(sorted(dates))
    
    def list_available_tickers(self, sample_date: str = None) -> list:
        """List tickers available for a given date (or latest date)."""
        if sample_date is None:
            dates = self.list_available_dates()
            if dates.empty:
                return []
            sample_date = dates[-1]
        else:
            sample_date = pd.to_datetime(sample_date)
        
        # Find file for this date
        target_str = sample_date.strftime('%Y%m%d')
        for f in self.cache_dir.glob(f"*{target_str}*.csv"):
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip().str.replace('|', '', regex=False)
            
            sym_col = 'TckrSymb' if 'TckrSymb' in df.columns else 'SYMBOL'
            series_col = 'SctySrs' if 'SctySrs' in df.columns else 'SERIES'
            
            if sym_col in df.columns and series_col in df.columns:
                tickers = df[df[series_col] == 'EQ'][sym_col].unique().tolist()
                return sorted(tickers)
        
        return []


# =============================================================================
# PUBLIC API - Drop-in replacement for original data.py
# =============================================================================

# Module-level instances (lazy initialized)
_downloader: Optional[BhavcopyDownloader] = None
_loader: Optional[BhavcopyLoader] = None


def _get_downloader() -> BhavcopyDownloader:
    global _downloader
    if _downloader is None:
        _downloader = BhavcopyDownloader()
    return _downloader


def _get_loader() -> BhavcopyLoader:
    global _loader
    if _loader is None:
        _loader = BhavcopyLoader()
    return _loader


def fetch_prices(
    ticker: str,
    start: str,
    end: str,
    series: str = "EQ",  # Kept for API compatibility, always uses EQ
    bhavcopy_dir: Path = None,
    download_missing: bool = True,
) -> pd.DataFrame:
    """
    Fetches historical OHLCV data from NSE Bhavcopy archives.
    
    Automatically downloads missing data and caches locally.
    Handles both legacy (pre-July 2024) and UDiFF (post-July 2024) formats.
    
    Parameters
    ----------
    ticker           : str (e.g., 'RELIANCE', 'SBIN', 'TCS')
    start            : str 'YYYY-MM-DD'
    end              : str 'YYYY-MM-DD'
    series           : str (ignored, always filters EQ)
    bhavcopy_dir     : Path - custom cache directory (optional)
    download_missing : bool - whether to download missing bhavcopies
    
    Returns
    -------
    pd.DataFrame with Date index and Open, High, Low, Close, Volume columns
    """
    global _downloader, _loader
    
    # Use custom directory if specified
    if bhavcopy_dir is not None:
        _downloader = BhavcopyDownloader(bhavcopy_dir)
        _loader = BhavcopyLoader(bhavcopy_dir)
    
    downloader = _get_downloader()
    loader = _get_loader()
    
    # Download missing data if requested
    if download_missing:
        downloader.download_range(start, end, show_progress=True)
    
    # Load the ticker data
    df = loader.load_ticker(ticker, start, end)
    
    print(f"      Loaded {len(df)} trading days for {ticker}")
    return df


def log_returns(prices: pd.Series) -> np.ndarray:
    """Convert price series to log returns — the natural input for DFA."""
    return np.diff(np.log(prices.values))


def fractional_price_series(prices: pd.Series) -> np.ndarray:
    """Cumulative sum of log returns → fractal price walk (used for DFA on price)."""
    return np.cumsum(log_returns(prices))


# =============================================================================
# CLI UTILITY
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="NSE Bhavcopy Data Utility")
    subparsers = parser.add_subparsers(dest="command")
    
    # Download command
    dl_parser = subparsers.add_parser("download", help="Download bhavcopy data")
    dl_parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    dl_parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    dl_parser.add_argument("--dir", help="Custom cache directory")
    
    # List command
    ls_parser = subparsers.add_parser("list", help="List available data")
    ls_parser.add_argument("--tickers", action="store_true", help="List tickers")
    ls_parser.add_argument("--date", help="Date for ticker list (YYYY-MM-DD)")
    ls_parser.add_argument("--dir", help="Custom cache directory")
    
    # Fetch command (test single ticker)
    fetch_parser = subparsers.add_parser("fetch", help="Fetch ticker data")
    fetch_parser.add_argument("--ticker", required=True, help="Ticker symbol")
    fetch_parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    fetch_parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    fetch_parser.add_argument("--dir", help="Custom cache directory")
    
    args = parser.parse_args()
    
    if args.command == "download":
        dl = BhavcopyDownloader(Path(args.dir) if args.dir else DEFAULT_BHAVCOPY_DIR)
        dl.download_range(args.start, args.end)
    
    elif args.command == "list":
        loader = BhavcopyLoader(Path(args.dir) if args.dir else DEFAULT_BHAVCOPY_DIR)
        dates = loader.list_available_dates()
        if args.tickers:
            tickers = loader.list_available_tickers(args.date)
            print(f"Tickers available ({len(tickers)}): {', '.join(tickers[:20])}...")
        else:
            print(f"Available dates ({len(dates)}):")
            if len(dates) > 0:
                print(f"  From: {dates[0].date()}")
                print(f"  To:   {dates[-1].date()}")
    
    elif args.command == "fetch":
        df = fetch_prices(
            args.ticker, args.start, args.end,
            bhavcopy_dir=Path(args.dir) if args.dir else None
        )
        print(df.head(10))
        print(f"\n... {len(df)} total rows")
        print(df.tail(5))
    
    else:
        parser.print_help()