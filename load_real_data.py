"""
load_real_data.py
-----------------
Helper script to validate real CSVs downloaded from Google Drive.
Run this BEFORE main.py when using real data.

Usage:
  python load_real_data.py --trades path/to/real_trades.csv --fg path/to/real_fg.csv
"""
import argparse
import shutil
import os
import sys


def validate_and_copy(src: str, dst: str, label: str):
    if not os.path.exists(src):
        print(f"[ERROR] {label} file not found: {src}")
        sys.exit(1)

    # Try parsing with the smart loader
    try:
        if "fear" in label.lower() or "greed" in label.lower() or "fg" in label.lower():
            from data_loader import smart_load_fear_greed
            df = smart_load_fear_greed(src)
            required = ["date", "classification"]
        else:
            from data_loader import smart_load_trades
            df = smart_load_trades(src)
            required = ["time", "closedpnl"]

        missing = [c for c in required if c not in df.columns]
        if missing:
            print(f"[WARN] After auto-mapping, still missing columns: {missing}")
            print("       The analysis will skip those features gracefully.")
        else:
            print(f"[✓] {label} validated — {len(df):,} rows, {df.shape[1]} columns")

    except Exception as e:
        print(f"[ERROR] Could not parse {src}: {e}")
        sys.exit(1)

    # Copy to data/
    os.makedirs("data", exist_ok=True)
    shutil.copy(src, dst)
    print(f"[✓] Copied to {dst}")


def main():
    parser = argparse.ArgumentParser(description="Validate and stage real CSV files")
    parser.add_argument("--trades", required=True, help="Path to the Hyperliquid historical trades CSV")
    parser.add_argument("--fg",     required=True, help="Path to the Fear & Greed Index CSV")
    args = parser.parse_args()

    print("\n── Validating Real Datasets ──\n")
    validate_and_copy(args.trades, "data/hyperliquid_trades.csv", "Hyperliquid Trades")
    validate_and_copy(args.fg,     "data/fear_greed_index.csv",   "Fear & Greed Index")

    print("\n[✓] Both files staged in data/")
    print("    Now run:  python main.py\n")


if __name__ == "__main__":
    main()
