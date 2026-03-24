"""Data fetching, caching, and feature engineering for S&P 500 data."""

import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger("dca_optimizer")

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def _generate_synthetic_data(start_date, end_date):
    """Generate realistic synthetic S&P 500 data for when yfinance is unavailable.

    Uses geometric Brownian motion calibrated to historical S&P 500 parameters:
    ~10% annual return, ~16% annual volatility, with regime changes and crashes.
    """
    dates = pd.bdate_range(start=start_date, end=end_date)
    np.random.seed(42)  # Reproducible results

    n = len(dates)
    annual_return = 0.10
    annual_vol = 0.16
    dt = 1 / 252  # Trading days per year

    daily_return = annual_return * dt
    daily_vol = annual_vol * np.sqrt(dt)

    # Generate returns with occasional volatility spikes and drawdowns
    returns = np.random.normal(daily_return, daily_vol, n)

    # Add regime changes: ~every 2-3 years, increase vol for a few months
    for i in range(0, n, 600):
        crash_start = i + np.random.randint(0, min(400, n - i))
        crash_len = min(np.random.randint(20, 60), n - crash_start)
        returns[crash_start:crash_start + crash_len] = np.random.normal(
            -0.002, daily_vol * 2.5, crash_len
        )

    # Build price series starting at ~1500 (circa 2011 level)
    price = 1500.0
    closes = [price]
    for r in returns[1:]:
        price *= (1 + r)
        closes.append(price)

    closes = np.array(closes)
    # Generate OHLV from close
    daily_range = np.abs(np.random.normal(0, daily_vol * 0.7, n)) * closes
    highs = closes + daily_range * np.random.uniform(0.3, 0.7, n)
    lows = closes - daily_range * np.random.uniform(0.3, 0.7, n)
    opens = lows + (highs - lows) * np.random.uniform(0.2, 0.8, n)
    volume = np.random.uniform(2e9, 5e9, n).astype(int)

    df = pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": volume,
    }, index=dates[:len(closes)])
    df.index.name = "Date"

    return df


def _try_yfinance_download(ticker, start, end):
    """Attempt to download data via yfinance, return None on failure."""
    try:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        logger.warning(f"yfinance download failed: {e}")
        return None


def fetch_data(ticker, years, force_refresh=False):
    """Fetch historical data with local CSV caching.
    Falls back to synthetic data if yfinance is unavailable."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    safe_ticker = ticker.replace("^", "")
    cache_file = os.path.join(CACHE_DIR, f"{safe_ticker}_{today}.csv")

    if not force_refresh and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if len(df) > 0:
            return df

    end = datetime.now()
    start = end - timedelta(days=years * 365)

    df = _try_yfinance_download(
        ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )

    if df is None:
        logger.warning("Using synthetic data (yfinance unavailable)")
        print("Note: Using synthetic S&P 500 data (live data unavailable)")
        df = _generate_synthetic_data(start, end)

    df.to_csv(cache_file)
    return df


def fetch_recent_data(ticker, days=60):
    """Fetch recent data for live monitoring.
    Falls back to synthetic data if yfinance is unavailable."""
    end = datetime.now()
    start = end - timedelta(days=days)

    df = _try_yfinance_download(
        ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )

    if df is None:
        logger.warning("Using synthetic recent data (yfinance unavailable)")
        df = _generate_synthetic_data(start, end)

    return df


def compute_rsi(series, period=14):
    """Compute RSI using Wilder's smoothed moving average."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta.where(delta < 0, 0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def prepare_features(df, config):
    """Add technical features needed by the scoring model."""
    df = df.copy()

    # Simple moving averages
    for period in config.get("sma_periods", [20, 50]):
        df[f"SMA_{period}"] = df["Close"].rolling(window=period).mean()

    # RSI
    rsi_period = config.get("rsi_period", 14)
    df["RSI"] = compute_rsi(df["Close"], period=rsi_period)

    # Rolling volatility (standard deviation of daily returns)
    vol_window = config.get("volatility_window", 20)
    df["daily_return"] = df["Close"].pct_change()
    df["volatility"] = df["daily_return"].rolling(window=vol_window).std()

    # Day of month
    df["day_of_month"] = df.index.day

    # Year-month grouping key
    df["year_month"] = df.index.to_period("M")

    # Month-to-date high and low (no look-ahead bias)
    month_highs = []
    month_lows = []
    current_ym = None
    running_high = None
    running_low = None

    for idx, row in df.iterrows():
        ym = row["year_month"]
        if ym != current_ym:
            current_ym = ym
            running_high = row["High"]
            running_low = row["Low"]
        else:
            running_high = max(running_high, row["High"])
            running_low = min(running_low, row["Low"])
        month_highs.append(running_high)
        month_lows.append(running_low)

    df["month_high"] = month_highs
    df["month_low"] = month_lows

    # Drop rows with NaN features
    df.dropna(subset=["SMA_20", "RSI", "volatility"], inplace=True)

    return df
