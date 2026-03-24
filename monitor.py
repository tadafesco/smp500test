"""Live price monitoring and alerting for DCA buy signals."""

import json
import logging
import os
import time
from datetime import datetime, timedelta

import schedule

from data_fetcher import fetch_data, fetch_recent_data, prepare_features
from model import train_model, compute_composite_score
from notifications import send_notification

logger = logging.getLogger("dca_optimizer")

STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor_state.json")


def save_state(score, breakdown, price, recommendation, config):
    """Save current monitor state for the status command."""
    now = datetime.now()
    interval = config.get("check_interval_minutes", 60)
    next_check = now + timedelta(minutes=interval)

    state = {
        "last_check": now.isoformat(),
        "current_score": round(score, 4),
        "score_breakdown": {k: round(v, 4) for k, v in breakdown.items()},
        "current_price": round(price, 2),
        "recommendation": recommendation,
        "score_threshold": config.get("score_threshold", 0.65),
        "next_check": next_check.isoformat(),
        "window_start": config.get("window_start", 1),
        "window_end": config.get("window_end", 15),
    }

    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def is_in_contribution_window(config):
    """Check if today falls within the contribution window."""
    today = datetime.now().day
    return config.get("window_start", 1) <= today <= config.get("window_end", 15)


def is_window_closing_tomorrow(config):
    """Check if the contribution window closes tomorrow."""
    tomorrow = (datetime.now() + timedelta(days=1)).day
    return tomorrow > config.get("window_end", 15)


def check_and_notify(config, model_params):
    """Fetch current data, score it, and notify if appropriate."""
    try:
        recent = fetch_recent_data(config["ticker"], days=90)
        if recent.empty:
            logger.warning("No recent data available")
            return

        recent = prepare_features(recent, config)
        if recent.empty:
            logger.warning("No data after feature preparation")
            return

        today_row = recent.iloc[-1]
        price = today_row["Close"]
        score, breakdown = compute_composite_score(today_row, config, model_params)

        threshold = config.get("score_threshold", 0.65)
        in_window = is_in_contribution_window(config)
        window_closing = is_window_closing_tomorrow(config)

        if in_window and score >= threshold:
            recommendation = "BUY"
            # Compute % below month average
            month_data = recent[recent["year_month"] == today_row["year_month"]]
            month_avg = month_data["Close"].mean()
            pct_diff = (price - month_avg) / month_avg * 100

            send_notification(
                title="DCA Buy Signal",
                message=(
                    f"Score: {score:.2f} (threshold: {threshold})\n"
                    f"S&P 500: ${price:,.2f} ({pct_diff:+.1f}% vs month avg)\n"
                    f"Consider buying now!"
                ),
                config=config,
            )
        elif in_window and window_closing:
            recommendation = "BUY (window closing)"
            send_notification(
                title="DCA Window Closing Tomorrow",
                message=(
                    f"S&P 500: ${price:,.2f} | Score: {score:.2f}\n"
                    f"Your contribution window ends tomorrow.\n"
                    f"Buy today to avoid missing this period!"
                ),
                config=config,
            )
        elif in_window:
            recommendation = "WAIT"
            logger.info(f"In window, score {score:.3f} < threshold {threshold}. Waiting.")
        else:
            recommendation = "OUTSIDE WINDOW"
            logger.info(f"Outside contribution window (day {datetime.now().day}).")

        save_state(score, breakdown, price, recommendation, config)
        logger.info(
            f"Check complete: price=${price:,.2f}, score={score:.3f}, "
            f"rec={recommendation}"
        )

    except Exception as e:
        logger.error(f"Error during check: {e}", exc_info=True)


def run_monitor(config):
    """Start the background monitoring loop."""
    # Set up logging
    log_file = config.get("log_file", "dca_optimizer.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )

    logger.info("Starting DCA optimizer monitor...")
    logger.info(f"Ticker: {config['ticker']}")
    logger.info(f"Contribution window: day {config.get('window_start', 1)}"
                f" - {config.get('window_end', 15)}")
    logger.info(f"Score threshold: {config.get('score_threshold', 0.65)}")

    # Train model on all available history
    logger.info("Fetching historical data and training model...")
    df = fetch_data(config["ticker"], config["history_years"])
    df = prepare_features(df, config)
    model_params = train_model(df, config)
    logger.info("Model trained successfully.")

    interval = config.get("check_interval_minutes", 60)

    # Run initial check
    check_and_notify(config, model_params)

    # Schedule periodic checks
    schedule.every(interval).minutes.do(check_and_notify, config, model_params)

    logger.info(f"Monitoring active. Checking every {interval} minutes.")
    logger.info("Press Ctrl+C to stop.")

    try:
        while True:
            schedule.run_pending()
            time.sleep(30)
    except KeyboardInterrupt:
        logger.info("Monitor stopped by user.")


def show_status():
    """Display current monitor status from state file."""
    if not os.path.exists(STATE_FILE):
        print("No monitor state found. Run 'python main.py monitor' first.")
        return

    with open(STATE_FILE) as f:
        state = json.load(f)

    print("\n" + "=" * 50)
    print("  DCA OPTIMIZER STATUS")
    print("=" * 50)
    print(f"  Last check     : {state['last_check']}")
    print(f"  Next check     : {state['next_check']}")
    print(f"  Current price  : ${state['current_price']:,.2f}")
    print(f"  Composite score: {state['current_score']:.4f}"
          f" (threshold: {state['score_threshold']})")
    print(f"  Recommendation : {state['recommendation']}")
    print(f"  Window         : Day {state['window_start']} - {state['window_end']}")
    print("-" * 50)
    print("  Signal Breakdown:")
    for signal, value in state["score_breakdown"].items():
        bar = "#" * int(value * 20)
        print(f"    {signal:<18} {value:.4f}  {bar}")
    print("=" * 50 + "\n")
