#!/usr/bin/env python3
"""S&P 500 DCA Purchase Timing Optimizer

Usage:
    python main.py backtest   - Train model, run backtest, print results
    python main.py monitor    - Start background monitoring with live alerts
    python main.py status     - Check current window, last signal, next check
"""

import argparse
import os
import sys

import yaml


def load_config(path="config.yaml"):
    """Load configuration from YAML file."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="S&P 500 DCA Purchase Timing Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("backtest", help="Train model and run backtest")
    subparsers.add_parser("monitor", help="Start live monitoring with alerts")
    subparsers.add_parser("status", help="Show current monitor status")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    config = load_config()

    if args.command == "backtest":
        from backtest import run_backtest
        run_backtest(config)

    elif args.command == "monitor":
        from monitor import run_monitor
        run_monitor(config)

    elif args.command == "status":
        from monitor import show_status
        show_status()


if __name__ == "__main__":
    main()
