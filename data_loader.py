"""
data_loader.py
--------------
Robust CSV loader with auto-detection for the actual Hyperliquid
and Fear/Greed CSV formats that may differ from the sample data.

It inspects the raw columns and remaps them intelligently before
handing off to analysis.py.
"""

import pandas as pd
import numpy as np
import os

# ── Known aliases ─────────────────────────────────────────────────────────────

TRADE_COL_ALIASES = {
    # Standard name  →  possible raw names (lowercase)
    "account":         ["account", "wallet", "address", "trader", "user"],
    "symbol":          ["symbol", "coin", "asset", "pair", "market"],
    "execution_price": ["execution_price", "exec_price", "price", "fill_price", "trade_price"],
    "size":            ["size", "qty", "quantity", "amount", "sz"],
    "side":            ["side", "direction", "type", "trade_type"],
    "time":            ["time", "timestamp", "datetime", "date_time", "created_at", "ts"],
    "start_position":  ["start_position", "start_pos", "position_before", "prev_position"],
    "event":           ["event", "event_type", "action"],
    "closedpnl":       ["closedpnl", "closed_pnl", "pnl", "realizedpnl", "realized_pnl",
                        "rpnl", "profit_loss", "profit"],
    "leverage":        ["leverage", "lev", "leverage_factor"],
    "notional_usd":    ["notional_usd", "notional", "usd_size", "usd_value", "value_usd",
                        "trade_value"],
}

FG_COL_ALIASES = {
    "date":           ["date", "timestamp", "datetime", "time"],
    "value":          ["value", "score", "index_value", "fear_greed_value"],
    "classification": ["classification", "class", "label", "category", "sentiment",
                       "value_classification"],
}


def _remap_cols(df: pd.DataFrame, alias_map: dict) -> pd.DataFrame:
    """Rename raw columns to standardised names using alias_map."""
    col_lower = {c: c.lower().replace(" ", "_").replace("-", "_") for c in df.columns}
    df = df.rename(columns=col_lower)

    for std_name, aliases in alias_map.items():
        if std_name in df.columns:
            continue  # already correct
        for alias in aliases:
            if alias in df.columns:
                df = df.rename(columns={alias: std_name})
                break
    return df


def smart_load_trades(path: str) -> pd.DataFrame:
    """
    Load Hyperliquid trade CSV with flexible column detection.
    Returns a clean DataFrame with standardised column names.
    """
    print(f"[Loader] Reading trades from: {path}")
    df = pd.read_csv(path, low_memory=False)
    print(f"         Raw columns: {list(df.columns)}")

    df = _remap_cols(df, TRADE_COL_ALIASES)

    # Parse time
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df["time"] = df["time"].dt.tz_localize(None)  # strip tz for consistency

    # Numeric coerce
    for col in ["execution_price", "size", "leverage", "closedpnl", "notional_usd"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive notional if missing
    if "notional_usd" not in df.columns:
        if "execution_price" in df.columns and "size" in df.columns:
            df["notional_usd"] = df["execution_price"] * df["size"].abs()
        else:
            df["notional_usd"] = np.nan

    # Derive leverage if missing
    if "leverage" not in df.columns:
        df["leverage"] = 1.0

    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["date"] = df["time"].dt.normalize()

    print(f"         Standardised columns: {list(df.columns)}")
    print(f"         Rows after cleaning: {len(df):,}")
    return df


def smart_load_fear_greed(path: str) -> pd.DataFrame:
    """
    Load Fear & Greed CSV with flexible column detection.
    Returns a clean DataFrame with standardised column names.
    """
    print(f"[Loader] Reading fear/greed from: {path}")
    df = pd.read_csv(path)
    print(f"         Raw columns: {list(df.columns)}")

    df = _remap_cols(df, FG_COL_ALIASES)

    # Parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Derive classification from value if missing
    if "classification" not in df.columns and "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df["classification"] = pd.cut(
            df["value"],
            bins=[-1, 24, 44, 55, 74, 100],
            labels=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"],
        ).astype(str)

    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    print(f"         Standardised columns: {list(df.columns)}")
    print(f"         Rows: {len(df):,}  ({df['date'].min().date()} → {df['date'].max().date()})")
    return df


if __name__ == "__main__":
    # Quick test with sample data
    for p in ["data/hyperliquid_trades.csv", "data/fear_greed_index.csv"]:
        if os.path.exists(p):
            if "fear" in p:
                smart_load_fear_greed(p)
            else:
                smart_load_trades(p)
        else:
            print(f"[Skip] {p} not found — run generate_sample_data.py first")
