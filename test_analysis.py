"""
test_analysis.py
----------------
Lightweight unit tests for the analysis pipeline.
Run:  python -m pytest test_analysis.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_fg():
    """Minimal Fear & Greed dataframe."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    values = np.linspace(10, 90, 100).astype(int)
    df = pd.DataFrame({"date": dates, "value": values})
    df["classification"] = pd.cut(
        df["value"],
        bins=[-1, 24, 44, 55, 74, 100],
        labels=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"],
    ).astype(str)
    return df


@pytest.fixture
def sample_trades(sample_fg):
    """Minimal trades dataframe aligned to sample_fg dates."""
    np.random.seed(0)
    n = 500
    dates = np.random.choice(sample_fg["date"], n)
    df = pd.DataFrame({
        "account":         [f"0xABCD{i:04d}" for i in np.random.randint(0, 20, n)],
        "symbol":          np.random.choice(["BTC", "ETH", "SOL"], n),
        "execution_price": np.random.uniform(100, 50000, n),
        "size":            np.random.uniform(0.01, 5.0, n),
        "side":            np.random.choice(["Buy", "Sell"], n),
        "time":            pd.to_datetime(dates),
        "start_position":  np.random.uniform(-3, 3, n),
        "event":           "FILL",
        "closedpnl":       np.random.normal(0, 200, n),
        "leverage":        np.random.choice([1, 2, 5, 10, 20], n),
        "notional_usd":    np.random.uniform(100, 100000, n),
    })
    df["date"] = df["time"].dt.normalize()
    return df


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_merge_datasets(sample_trades, sample_fg):
    from analysis import merge_datasets
    merged = merge_datasets(sample_trades, sample_fg)
    assert len(merged) == len(sample_trades), "Row count must be preserved"
    assert "sentiment_score" in merged.columns
    assert "sentiment" in merged.columns


def test_engineer_features(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    assert "is_win" in merged.columns
    assert "hour" in merged.columns
    assert "is_fear" in merged.columns
    assert "is_greed" in merged.columns
    assert merged["is_win"].dtype == bool


def test_account_profiles(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features, build_account_profiles
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    acct = build_account_profiles(merged)
    assert "total_pnl" in acct.columns
    assert "win_rate" in acct.columns
    assert len(acct) > 0
    assert acct["win_rate"].between(0, 1).all()


def test_sentiment_performance(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features, build_sentiment_performance
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    sp = build_sentiment_performance(merged)
    assert "avg_pnl" in sp.columns
    assert len(sp) > 0


def test_statistical_tests(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features, run_statistical_tests
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    results = run_statistical_tests(merged)
    assert "pearson"  in results
    assert "spearman" in results
    assert "r"   in results["pearson"]
    assert "rho" in results["spearman"]


def test_cluster_traders(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features, build_account_profiles, cluster_traders
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    acct   = build_account_profiles(merged)
    clustered, sil = cluster_traders(acct, n_clusters=3)
    assert "cluster" in clustered.columns
    assert "pca_x" in clustered.columns
    assert 0 < sil <= 1.0


def test_backtest(sample_trades, sample_fg):
    from analysis import merge_datasets, engineer_features, backtest_sentiment_strategy
    merged = merge_datasets(sample_trades, sample_fg)
    merged = engineer_features(merged)
    strat  = backtest_sentiment_strategy(merged)
    assert "cum_strategy" in strat.columns
    assert "cum_naive"    in strat.columns
    assert len(strat) > 0


def test_fear_greed_classification(sample_fg):
    """Verify all sentiment labels are within the 5 expected classes."""
    valid = {"Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"}
    unique = set(sample_fg["classification"].unique())
    assert unique.issubset(valid), f"Unexpected labels: {unique - valid}"
