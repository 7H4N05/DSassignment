"""
generate_sample_data.py
-----------------------
Creates realistic sample datasets mirroring the actual Hyperliquid trader data
and Bitcoin Fear & Greed Index CSVs so the full pipeline runs out-of-the-box.
Replace the files in data/ with the real CSVs to get production results.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import random

random.seed(42)
np.random.seed(42)

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1.  Fear & Greed Index  (2022-01-01 → today)
# ─────────────────────────────────────────────
def generate_fear_greed():
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
    n = len(dates)

    # Simulate realistic sentiment cycles
    base = np.sin(np.linspace(0, 8 * np.pi, n)) * 25 + 50
    noise = np.random.normal(0, 10, n)
    values = np.clip(base + noise, 0, 100).astype(int)

    def classify(v):
        if v <= 24:   return "Extreme Fear"
        if v <= 44:   return "Fear"
        if v <= 55:   return "Neutral"
        if v <= 74:   return "Greed"
        return "Extreme Greed"

    df = pd.DataFrame({
        "date":           dates.strftime("%Y-%m-%d"),
        "value":          values,
        "classification": [classify(v) for v in values],
    })
    path = os.path.join(DATA_DIR, "fear_greed_index.csv")
    df.to_csv(path, index=False)
    print(f"[✓] Fear & Greed Index  →  {path}  ({len(df):,} rows)")
    return df


# ─────────────────────────────────────────────
# 2.  Hyperliquid Historical Trader Data
# ─────────────────────────────────────────────
SYMBOLS   = ["BTC", "ETH", "SOL", "ARB", "AVAX", "MATIC", "DOGE", "BNB", "LINK", "OP"]
ACCOUNTS  = [f"0x{random.randint(0x1000, 0xFFFF):04X}{random.randint(0,0xFFFFFFFF):08X}" for _ in range(120)]
EVENTS    = ["FILL"]
LEVERAGES = [1, 2, 3, 5, 10, 20, 25, 50]

def simulate_price(symbol, dt):
    """Rough price anchors per symbol."""
    base = {
        "BTC": 30000, "ETH": 2000, "SOL": 80,  "ARB": 1.2,
        "AVAX": 20,   "MATIC": 0.9, "DOGE": 0.08, "BNB": 250,
        "LINK": 8,    "OP": 1.5,
    }[symbol]
    drift = np.random.normal(0, base * 0.01)
    return round(max(base * 0.5, base + drift), 4)

def generate_trader_data(n_trades=50_000):
    rows = []
    start = datetime(2022, 1, 1)
    end   = datetime(2025, 12, 31)

    for _ in range(n_trades):
        account  = random.choice(ACCOUNTS)
        symbol   = random.choice(SYMBOLS)
        side     = random.choice(["Buy", "Sell"])
        leverage = random.choice(LEVERAGES)

        ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
        exec_price = simulate_price(symbol, ts)
        size       = round(random.uniform(0.01, 10.0), 4)
        notional   = exec_price * size

        # PnL skewed by leverage and sentiment proxy
        pnl_base  = np.random.normal(0, notional * 0.015)
        pnl_lever = pnl_base * (1 + leverage * 0.05)
        closed_pnl = round(pnl_lever, 4)

        start_pos = round(random.uniform(-5, 5), 4)

        rows.append({
            "account":        account,
            "symbol":         symbol,
            "execution_price": exec_price,
            "size":           size,
            "side":           side,
            "time":           ts.strftime("%Y-%m-%d %H:%M:%S"),
            "start_position": start_pos,
            "event":          "FILL",
            "closedPnL":      closed_pnl,
            "leverage":       leverage,
            "notional_usd":   round(notional, 2),
        })

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    path = os.path.join(DATA_DIR, "hyperliquid_trades.csv")
    df.to_csv(path, index=False)
    print(f"[✓] Hyperliquid Trades  →  {path}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    print("Generating sample datasets …\n")
    generate_fear_greed()
    generate_trader_data()
    print("\nDone! Place real CSVs in data/ with the same filenames to use actual data.")
