"""Backtesting engine comparing optimized DCA vs naive DCA strategies."""

import pandas as pd
import numpy as np

from data_fetcher import fetch_data, prepare_features
from model import train_model, score_dataframe

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


def simulate_optimized_dca(df, config):
    """Buy on the highest-scoring day within each month's contribution window."""
    monthly_investment = config["monthly_investment"]
    window_start = config.get("window_start", 1)
    window_end = config.get("window_end", 15)

    results = []
    total_shares = 0.0
    total_invested = 0.0

    for ym, month_df in df.groupby("year_month"):
        # Filter to contribution window
        window = month_df[
            (month_df["day_of_month"] >= window_start) &
            (month_df["day_of_month"] <= window_end)
        ]
        if window.empty:
            # If no trading days in window, use first available day of month
            window = month_df.head(1)

        # Pick the day with the highest score
        best_day = window.loc[window["score"].idxmax()]
        price = best_day["Close"]
        shares = monthly_investment / price
        total_shares += shares
        total_invested += monthly_investment

        results.append({
            "year_month": str(ym),
            "buy_date": best_day.name,
            "price": price,
            "shares": shares,
            "score": best_day["score"],
        })

    return {
        "trades": pd.DataFrame(results),
        "total_shares": total_shares,
        "total_invested": total_invested,
        "final_price": df["Close"].iloc[-1],
    }


def simulate_naive_dca(df, config):
    """Buy on a fixed day each month (or next available trading day)."""
    monthly_investment = config["monthly_investment"]
    naive_day = config.get("naive_buy_day", 15)

    results = []
    total_shares = 0.0
    total_invested = 0.0

    for ym, month_df in df.groupby("year_month"):
        # Find the trading day on or after the naive buy day
        candidates = month_df[month_df["day_of_month"] >= naive_day]
        if candidates.empty:
            # If naive_day is past last trading day, use last day of month
            buy_row = month_df.iloc[-1]
        else:
            buy_row = candidates.iloc[0]

        price = buy_row["Close"]
        shares = monthly_investment / price
        total_shares += shares
        total_invested += monthly_investment

        results.append({
            "year_month": str(ym),
            "buy_date": buy_row.name,
            "price": price,
            "shares": shares,
        })

    return {
        "trades": pd.DataFrame(results),
        "total_shares": total_shares,
        "total_invested": total_invested,
        "final_price": df["Close"].iloc[-1],
    }


def compute_metrics(strategy_result):
    """Compute performance metrics for a strategy."""
    total_invested = strategy_result["total_invested"]
    total_shares = strategy_result["total_shares"]
    final_price = strategy_result["final_price"]
    final_value = total_shares * final_price
    total_return = (final_value - total_invested) / total_invested * 100
    avg_cost_basis = total_invested / total_shares

    trades = strategy_result["trades"]
    if len(trades) > 0:
        first_date = trades["buy_date"].iloc[0]
        last_date = trades["buy_date"].iloc[-1]
        years = (last_date - first_date).days / 365.25
        if years > 0:
            cagr = ((final_value / total_invested) ** (1.0 / years) - 1) * 100
        else:
            cagr = 0.0
    else:
        years = 0
        cagr = 0.0

    return {
        "total_invested": total_invested,
        "final_value": final_value,
        "total_return": total_return,
        "cagr": cagr,
        "avg_cost_basis": avg_cost_basis,
        "total_shares": total_shares,
        "num_periods": len(trades),
        "years": years,
    }


def compute_win_rate(optimized_result, naive_result):
    """Compute how often the optimizer got a better price than naive."""
    opt_trades = optimized_result["trades"]
    naive_trades = naive_result["trades"]

    merged = pd.merge(
        opt_trades[["year_month", "price"]],
        naive_trades[["year_month", "price"]],
        on="year_month",
        suffixes=("_opt", "_naive"),
    )

    wins = (merged["price_opt"] < merged["price_naive"]).sum()
    total = len(merged)
    return wins, total


def print_report(optimized, naive, config):
    """Print a formatted comparison report."""
    opt_m = compute_metrics(optimized)
    naive_m = compute_metrics(naive)
    wins, total = compute_win_rate(optimized, naive)

    print("\n" + "=" * 65)
    print("  S&P 500 DCA BACKTEST RESULTS")
    print("=" * 65)

    trades = optimized["trades"]
    if len(trades) > 0:
        print(f"  Test period : {trades['buy_date'].iloc[0].strftime('%Y-%m-%d')}"
              f" to {trades['buy_date'].iloc[-1].strftime('%Y-%m-%d')}")
    print(f"  Investment  : ${config['monthly_investment']:,.2f}/month")
    print(f"  Periods     : {opt_m['num_periods']} months ({opt_m['years']:.1f} years)")
    print(f"  Naive day   : {config.get('naive_buy_day', 15)}th of each month")
    print(f"  Window      : Day {config.get('window_start', 1)}"
          f" - {config.get('window_end', 15)}")
    print("-" * 65)

    rows = [
        ["Total Invested",
         f"${opt_m['total_invested']:>12,.2f}",
         f"${naive_m['total_invested']:>12,.2f}",
         "-"],
        ["Final Value",
         f"${opt_m['final_value']:>12,.2f}",
         f"${naive_m['final_value']:>12,.2f}",
         f"${opt_m['final_value'] - naive_m['final_value']:>+12,.2f}"],
        ["Total Return",
         f"{opt_m['total_return']:>12.2f}%",
         f"{naive_m['total_return']:>12.2f}%",
         f"{opt_m['total_return'] - naive_m['total_return']:>+12.2f}%"],
        ["CAGR",
         f"{opt_m['cagr']:>12.2f}%",
         f"{naive_m['cagr']:>12.2f}%",
         f"{opt_m['cagr'] - naive_m['cagr']:>+12.2f}%"],
        ["Avg Cost Basis",
         f"${opt_m['avg_cost_basis']:>12,.2f}",
         f"${naive_m['avg_cost_basis']:>12,.2f}",
         f"${opt_m['avg_cost_basis'] - naive_m['avg_cost_basis']:>+12,.2f}"],
        ["Total Shares",
         f"{opt_m['total_shares']:>12.4f}",
         f"{naive_m['total_shares']:>12.4f}",
         f"{opt_m['total_shares'] - naive_m['total_shares']:>+12.4f}"],
    ]

    headers = ["Metric", "Optimized DCA", f"Naive (day {config.get('naive_buy_day', 15)})", "Difference"]

    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="simple", colalign=("left", "right", "right", "right")))
    else:
        # Manual formatting
        print(f"{'Metric':<20} {'Optimized DCA':>15} {'Naive DCA':>15} {'Difference':>15}")
        print("-" * 65)
        for row in rows:
            print(f"{row[0]:<20} {row[1]:>15} {row[2]:>15} {row[3]:>15}")

    print("-" * 65)
    print(f"  Optimizer beat naive: {wins}/{total} periods "
          f"({wins / total * 100:.1f}% win rate)" if total > 0 else "")
    print("=" * 65)


def run_backtest(config):
    """Main backtest entry point."""
    print("Fetching historical data...")
    df = fetch_data(config["ticker"], config["history_years"])
    df = prepare_features(df, config)

    split_idx = int(len(df) * config["train_ratio"])
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    print(f"Training on {len(train_df)} days, testing on {len(test_df)} days")
    print(f"Train: {train_df.index[0].strftime('%Y-%m-%d')} to {train_df.index[-1].strftime('%Y-%m-%d')}")
    print(f"Test:  {test_df.index[0].strftime('%Y-%m-%d')} to {test_df.index[-1].strftime('%Y-%m-%d')}")

    print("Training model...")
    model_params = train_model(train_df, config)

    print("Scoring test set...")
    test_df = score_dataframe(test_df, config, model_params)

    print("Running simulations...")
    optimized = simulate_optimized_dca(test_df, config)
    naive = simulate_naive_dca(test_df, config)

    print_report(optimized, naive, config)

    return optimized, naive
