"""
insights_summary.py
-------------------
Prints a human-readable summary of all key findings.
Run after main.py has completed analysis.
"""

import pandas as pd
import numpy as np
import os

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

def print_section(title):
    print("\n" + "─"*60)
    print(f"  {title}")
    print("─"*60)

def summarise(trades_path="data/hyperliquid_trades.csv", fg_path="data/fear_greed_index.csv"):
    from analysis import (load_fear_greed, load_trades, merge_datasets,
                          engineer_features, build_account_profiles,
                          build_sentiment_performance, run_statistical_tests,
                          backtest_sentiment_strategy, cluster_traders)

    fg     = load_fear_greed(fg_path)
    trades = load_trades(trades_path)
    merged = merge_datasets(trades, fg)
    merged = engineer_features(merged)
    acct   = build_account_profiles(merged)
    sp     = build_sentiment_performance(merged)
    stats  = run_statistical_tests(merged)
    strat  = backtest_sentiment_strategy(merged)
    clustered, sil = cluster_traders(acct)

    # ── Dataset Overview ────────────────────────────────────────────────────
    print_section("DATASET OVERVIEW")
    print(f"  Total Trades:         {len(trades):>10,}")
    print(f"  Unique Traders:       {trades['account'].nunique():>10,}" if 'account' in trades.columns else "")
    print(f"  Date Range (Trades):  {merged['date'].min().date()} → {merged['date'].max().date()}")
    print(f"  Date Range (FG):      {fg['date'].min().date()} → {fg['date'].max().date()}")
    print(f"  Symbols Traded:       {merged['symbol'].nunique():>10,}" if 'symbol' in merged.columns else "")
    print(f"  Trades Matched to FG: {merged['sentiment'].notna().sum():>10,} ({merged['sentiment'].notna().mean()*100:.1f}%)")

    # ── Sentiment Distribution ───────────────────────────────────────────────
    print_section("SENTIMENT DISTRIBUTION (Trader Days)")
    dist = merged.dropna(subset=["sentiment"])["sentiment"].value_counts().reindex(SENTIMENT_ORDER).fillna(0)
    for s in SENTIMENT_ORDER:
        bar = "█" * int(dist.get(s,0) / (dist.max()+1e-9) * 30)
        print(f"  {s:<15}  {int(dist.get(s,0)):>7,}  {bar}")

    # ── Performance by Sentiment ─────────────────────────────────────────────
    print_section("PERFORMANCE BY SENTIMENT")
    print(f"  {'Sentiment':<15} {'Trades':>8} {'Avg PnL':>10} {'Win Rate':>10} {'Avg Lev':>8}")
    print(f"  {'─'*15} {'─'*8} {'─'*10} {'─'*10} {'─'*8}")
    for _, row in sp.iterrows():
        s = row["sentiment"]
        print(f"  {s:<15} {int(row['trades']):>8,} {row['avg_pnl']:>+10.2f} {row['win_rate']*100:>9.1f}% {row['avg_leverage']:>8.1f}x")

    best  = sp.loc[sp["avg_pnl"].idxmax()]
    worst = sp.loc[sp["avg_pnl"].idxmin()]
    print(f"\n  ▲ Best sentiment for PnL:   {best['sentiment']} (avg ${best['avg_pnl']:+.2f})")
    print(f"  ▼ Worst sentiment for PnL:  {worst['sentiment']} (avg ${worst['avg_pnl']:+.2f})")

    # ── Statistical Tests ────────────────────────────────────────────────────
    print_section("STATISTICAL TESTS")
    p = stats.get("pearson", {})
    s = stats.get("spearman", {})
    a = stats.get("anova", {})
    t = stats.get("ttest_winrate", {})
    sig = lambda pv: "✓ SIGNIFICANT" if pv < 0.05 else "✗ not significant"
    print(f"  Pearson  r   = {p.get('r',0):+.4f}   p = {p.get('p',1):.6f}  →  {sig(p.get('p',1))}")
    print(f"  Spearman ρ   = {s.get('rho',0):+.4f}   p = {s.get('p',1):.6f}  →  {sig(s.get('p',1))}")
    print(f"  ANOVA    F   = {a.get('F',0):+.4f}   p = {a.get('p',1):.6f}  →  {sig(a.get('p',1))}")
    print(f"  T-Test (WR)  t = {t.get('t',0):+.4f}   p = {t.get('p',1):.6f}  →  {sig(t.get('p',1))}")

    # ── Strategy Backtest ────────────────────────────────────────────────────
    print_section("STRATEGY BACKTEST")
    naive_final = strat["cum_naive"].iloc[-1]    if len(strat) else 0
    strat_final = strat["cum_strategy"].iloc[-1] if len(strat) else 0
    alpha = strat_final - naive_final
    print(f"  Naive cumulative PnL:     ${naive_final:>+12,.2f}")
    print(f"  Strategy cumulative PnL:  ${strat_final:>+12,.2f}")
    print(f"  Alpha generated:          ${alpha:>+12,.2f}  {'▲ OUTPERFORMS' if alpha>0 else '▼ UNDERPERFORMS'}")

    # ── Trader Clusters ──────────────────────────────────────────────────────
    print_section("TRADER CLUSTERING (K=4)")
    print(f"  Silhouette Score: {sil:.4f}  ({'Good separation' if sil>0.3 else 'Moderate separation'})")
    print()
    cluster_summary = clustered.groupby("cluster").agg(
        traders=("account","count"),
        avg_pnl=("total_pnl","mean"),
        avg_wr=("win_rate","mean"),
        avg_lev=("avg_leverage","mean"),
    )
    labels = {0:"Cluster 0", 1:"Cluster 1", 2:"Cluster 2", 3:"Cluster 3"}
    print(f"  {'Cluster':<12} {'Traders':>8} {'Avg PnL':>12} {'Win Rate':>10} {'Avg Lev':>8}")
    for cl, row in cluster_summary.iterrows():
        print(f"  {labels.get(cl,'C'+str(cl)):<12} {int(row['traders']):>8,} {row['avg_pnl']:>+12,.0f} {row['avg_wr']*100:>9.1f}% {row['avg_lev']:>8.1f}x")

    # ── Top Traders ──────────────────────────────────────────────────────────
    print_section("TOP 5 TRADERS BY TOTAL PnL")
    top5 = acct.nlargest(5, "total_pnl")[["account","total_pnl","win_rate","avg_leverage","total_trades"]]
    for _, row in top5.iterrows():
        acct_short = str(row["account"])[:14] + "…"
        print(f"  {acct_short:<16}  PnL=${row['total_pnl']:>+10,.0f}  WR={row['win_rate']*100:.1f}%  Lev={row['avg_leverage']:.1f}x  Trades={int(row['total_trades'])}")

    print("\n" + "="*60)
    print("  ✅  Insights Summary Complete")
    print("="*60 + "\n")


if __name__ == "__main__":
    summarise()
