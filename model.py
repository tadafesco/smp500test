"""Signal scoring engine for DCA buy timing optimization."""

import math
import numpy as np
import pandas as pd


class ModelParams:
    """Trained model parameters derived from historical data."""

    def __init__(self, seasonality_map, vol_mean, vol_std):
        self.seasonality_map = seasonality_map  # {day_of_month: score}
        self.vol_mean = vol_mean
        self.vol_std = vol_std


def train_model(train_df, config):
    """Train the model by computing reference statistics from historical data."""
    # Seasonality: average daily return by day of month
    dom_returns = train_df.groupby("day_of_month")["daily_return"].mean()

    # Lower (more negative) average return on a day means prices tend to be lower
    # that day, making it a better buy day. Invert so lower prices = higher score.
    if dom_returns.max() != dom_returns.min():
        # Invert: best buy day (lowest avg return = prices are lower) gets score 1.0
        seasonality_scores = 1.0 - (dom_returns - dom_returns.min()) / (dom_returns.max() - dom_returns.min())
    else:
        seasonality_scores = pd.Series(0.5, index=dom_returns.index)

    seasonality_map = seasonality_scores.to_dict()

    # Volatility statistics
    vol_mean = train_df["volatility"].mean()
    vol_std = train_df["volatility"].std()

    return ModelParams(seasonality_map, vol_mean, vol_std)


def score_range_position(row):
    """Score based on position within month-to-date price range.
    Score 1.0 at month low, 0.0 at month high."""
    month_range = row["month_high"] - row["month_low"]
    if month_range == 0:
        return 0.5
    return 1.0 - (row["Close"] - row["month_low"]) / month_range


def score_mean_reversion(row):
    """Score based on how far price is below moving averages.
    Higher score when price is further below SMAs."""
    close = row["Close"]
    sma_20 = row.get("SMA_20", close)
    sma_50 = row.get("SMA_50", close)

    pct_below_20 = max(0, (sma_20 - close) / sma_20) if sma_20 > 0 else 0
    pct_below_50 = max(0, (sma_50 - close) / sma_50) if sma_50 > 0 else 0

    # Scale: being 5%+ below both averages gives ~1.0
    score = min(1.0, (pct_below_20 + pct_below_50) * 10)
    return score


def score_rsi(row, config):
    """Score based on RSI — lower RSI = more oversold = higher score."""
    rsi = row["RSI"]
    oversold = config.get("rsi_oversold", 30)
    # Map RSI: 0 -> 1.0, 50 -> 0.0, 70+ -> 0.0
    threshold = oversold + 20  # 50 by default
    if rsi >= threshold:
        return 0.0
    return max(0.0, (threshold - rsi) / threshold)


def score_seasonality(row, model_params):
    """Score based on historical day-of-month patterns."""
    day = int(row["day_of_month"])
    return model_params.seasonality_map.get(day, 0.5)


def score_volatility(row, model_params):
    """Score based on current volatility relative to historical.
    Higher volatility = potential opportunity = higher score."""
    vol = row["volatility"]
    if model_params.vol_std == 0:
        return 0.5
    z = (vol - model_params.vol_mean) / model_params.vol_std
    # Sigmoid mapping: z=0 -> 0.5, z=2 -> 0.88, z=-2 -> 0.12
    return 1.0 / (1.0 + math.exp(-z))


def compute_composite_score(row, config, model_params):
    """Compute weighted composite buy score for a single day.
    Returns (total_score, breakdown_dict)."""
    weights = config["weights"]

    breakdown = {
        "range_position": score_range_position(row),
        "mean_reversion": score_mean_reversion(row),
        "rsi": score_rsi(row, config),
        "seasonality": score_seasonality(row, model_params),
        "volatility": score_volatility(row, model_params),
    }

    total = sum(breakdown[k] * weights[k] for k in breakdown)
    return total, breakdown


def score_dataframe(df, config, model_params):
    """Add composite score to every row in a DataFrame."""
    scores = []
    for idx, row in df.iterrows():
        total, _ = compute_composite_score(row, config, model_params)
        scores.append(total)
    df = df.copy()
    df["score"] = scores
    return df
