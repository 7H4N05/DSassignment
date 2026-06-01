"""
analysis.py
-----------
Core data-science engine for the Trader-Sentiment analysis assignment.
Covers:
  • Data loading & cleaning
  • Feature engineering
  • EDA & statistical tests
  • Sentiment ↔ performance correlation
  • Trader clustering (K-Means)
  • Strategy backtesting
  • All charts exported to reports/figures/
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ── directories ────────────────────────────────────────────────────────────────
FIGURES_DIR = os.path.join("reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── palette ────────────────────────────────────────────────────────────────────
PALETTE = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#8c8c8c",
    "Greed":        "#2ca02c",
    "Extreme Greed":"#1f77b4",
}
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
sns.set_theme(style="darkgrid", palette="muted")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING & CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_fear_greed(path: str = "data/fear_greed_index.csv") -> pd.DataFrame:
    """Load and standardise the Fear & Greed Index."""
    df = pd.read_csv(path)

    # Flexible column detection
    date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    val_col  = next((c for c in df.columns if "value" in c.lower()), None)
    cls_col  = next((c for c in df.columns if any(k in c.lower() for k in ["class","sentiment","label"])), None)

    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])

    if val_col and val_col != "value":
        df = df.rename(columns={val_col: "value"})
    if cls_col and cls_col != "classification":
        df = df.rename(columns={cls_col: "classification"})

    # If classification is missing, derive it
    if "classification" not in df.columns and "value" in df.columns:
        df["classification"] = pd.cut(
            df["value"],
            bins=[-1, 24, 44, 55, 74, 100],
            labels=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"],
        )

    df["sentiment_score"] = df["value"] if "value" in df.columns else None
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[Fear & Greed]  rows={len(df):,}  range={df['date'].min().date()} → {df['date'].max().date()}")
    return df


def load_trades(path: str = "data/hyperliquid_trades.csv") -> pd.DataFrame:
    """Load and standardise the Hyperliquid trade data."""
    df = pd.read_csv(path, low_memory=False)

    # Normalise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Time column
    time_col = next((c for c in df.columns if "time" in c or "date" in c), None)
    if time_col:
        df["time"] = pd.to_datetime(df[time_col], errors="coerce")
        if time_col != "time":
            df = df.drop(columns=[time_col])

    # PnL column
    pnl_candidates = [c for c in df.columns if "pnl" in c.lower() or "profit" in c.lower()]
    if pnl_candidates:
        df["closedpnl"] = pd.to_numeric(df[pnl_candidates[0]], errors="coerce")

    # Numeric coercions
    for col in ["execution_price", "size", "leverage", "closedpnl", "notional_usd", "start_position"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["date"] = df["time"].dt.normalize()

    if "notional_usd" not in df.columns and "execution_price" in df.columns and "size" in df.columns:
        df["notional_usd"] = df["execution_price"] * df["size"].abs()

    print(f"[Trades]        rows={len(df):,}  range={df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def merge_datasets(trades: pd.DataFrame, fg: pd.DataFrame) -> pd.DataFrame:
    """Merge trade data with sentiment on date."""
    # Accept both "value"/"classification" and "sentiment_score"/"sentiment" naming
    val_col = "value" if "value" in fg.columns else "sentiment_score"
    cls_col = "classification" if "classification" in fg.columns else "sentiment"

    fg_daily = fg[["date", val_col, cls_col]].copy()
    fg_daily.columns = ["date", "sentiment_score", "sentiment"]
    # Ensure date is date-only (no time component) so the merge works
    fg_daily["date"] = pd.to_datetime(fg_daily["date"]).dt.normalize()
    trades["date"]   = pd.to_datetime(trades["date"]).dt.normalize()
    merged = trades.merge(fg_daily, on="date", how="left")
    pct_matched = merged["sentiment"].notna().mean() * 100
    print(f"[Merge]         {pct_matched:.1f}% of trades matched to a sentiment day")
    return merged


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns used in analysis."""
    df = df.copy()

    df["is_win"]      = df["closedpnl"] > 0
    df["day_of_week"] = df["time"].dt.dayofweek
    df["hour"]        = df["time"].dt.hour
    df["month"]       = df["time"].dt.month
    df["year"]        = df["time"].dt.year
    df["quarter"]     = df["time"].dt.quarter

    # Sentiment bucket (Fear vs Greed)
    df["is_fear"] = df["sentiment"].isin(["Extreme Fear", "Fear"])
    df["is_greed"]= df["sentiment"].isin(["Greed", "Extreme Greed"])

    # ROI proxy
    if "notional_usd" in df.columns:
        df["roi_pct"] = (df["closedpnl"] / df["notional_usd"].replace(0, np.nan)) * 100

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3.  PER-ACCOUNT AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════

def build_account_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate statistics at the account level."""
    acct = (
        df.groupby("account")
        .agg(
            total_trades    = ("closedpnl", "count"),
            total_pnl       = ("closedpnl", "sum"),
            avg_pnl         = ("closedpnl", "mean"),
            win_rate        = ("is_win",    "mean"),
            avg_leverage    = ("leverage",  "mean"),
            total_volume    = ("notional_usd", "sum"),
            avg_size        = ("size",      "mean"),
            symbols_traded  = ("symbol",    "nunique"),
            first_trade     = ("time",      "min"),
            last_trade      = ("time",      "max"),
        )
        .reset_index()
    )

    # Profitability tier
    conditions = [
        acct["total_pnl"] >  5000,
        acct["total_pnl"] >  0,
        acct["total_pnl"] <= 0,
    ]
    acct["tier"] = np.select(conditions, ["High Performer", "Profitable", "Unprofitable"], default="Unprofitable")
    return acct


def build_sentiment_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Group stats by sentiment category."""
    sp = (
        df.dropna(subset=["sentiment"])
        .groupby("sentiment")
        .agg(
            trades      = ("closedpnl", "count"),
            total_pnl   = ("closedpnl", "sum"),
            avg_pnl     = ("closedpnl", "mean"),
            win_rate    = ("is_win",    "mean"),
            avg_leverage= ("leverage",  "mean"),
            avg_volume  = ("notional_usd", "mean"),
        )
        .reindex(SENTIMENT_ORDER)
        .reset_index()
    )
    return sp


# ══════════════════════════════════════════════════════════════════════════════
# 4.  STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def run_statistical_tests(df: pd.DataFrame) -> dict:
    """Pearson, Spearman correlation + ANOVA between sentiment & PnL."""
    results = {}
    clean = df.dropna(subset=["sentiment_score", "closedpnl"])

    # Pearson
    r, p = stats.pearsonr(clean["sentiment_score"], clean["closedpnl"])
    results["pearson"] = {"r": r, "p": p}

    # Spearman
    rho, p2 = stats.spearmanr(clean["sentiment_score"], clean["closedpnl"])
    results["spearman"] = {"rho": rho, "p": p2}

    # One-way ANOVA across sentiment categories
    groups = [
        clean.loc[clean["sentiment"] == s, "closedpnl"]
        for s in SENTIMENT_ORDER
        if s in clean["sentiment"].values
    ]
    if len(groups) >= 2:
        f, p3 = stats.f_oneway(*groups)
        results["anova"] = {"F": f, "p": p3}

    # Win-rate t-test: Fear vs Greed
    fear_wins  = df.loc[df["is_fear"],  "is_win"]
    greed_wins = df.loc[df["is_greed"], "is_win"]
    t, p4 = stats.ttest_ind(fear_wins, greed_wins)
    results["ttest_winrate"] = {"t": t, "p": p4}

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 5.  TRADER CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════

def cluster_traders(acct: pd.DataFrame, n_clusters: int = 4):
    """K-Means clustering on trader profiles."""
    features = ["total_pnl", "win_rate", "avg_leverage", "total_volume", "total_trades"]
    sub = acct.dropna(subset=features).copy()

    X = sub[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    sub["cluster"] = km.fit_predict(X_scaled)

    # Silhouette score
    sil = silhouette_score(X_scaled, sub["cluster"])
    print(f"[Clustering]    K={n_clusters}  Silhouette={sil:.3f}")

    # PCA for 2-D visualisation
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    sub["pca_x"] = coords[:, 0]
    sub["pca_y"] = coords[:, 1]

    return sub, sil


# ══════════════════════════════════════════════════════════════════════════════
# 6.  STRATEGY SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def backtest_sentiment_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate a simple rule-based strategy:
      - During Fear/Extreme Fear: LONG only
      - During Greed/Extreme Greed: SHORT only
      - Neutral: no position
    Compare cumulative PnL vs. the actual (naive) approach.
    """
    strat = df.dropna(subset=["sentiment", "closedpnl", "side"]).copy()
    strat["side_upper"] = strat["side"].str.strip().str.title()

    def strategy_pnl(row):
        if row["is_fear"]  and row["side_upper"] == "Buy":
            return row["closedpnl"]
        if row["is_greed"] and row["side_upper"] == "Sell":
            return row["closedpnl"]
        return 0.0

    strat["strategy_pnl"] = strat.apply(strategy_pnl, axis=1)
    strat = strat.sort_values("time")
    strat["cum_strategy"] = strat["strategy_pnl"].cumsum()
    strat["cum_naive"]    = strat["closedpnl"].cumsum()

    return strat


# ══════════════════════════════════════════════════════════════════════════════
# 7.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def _save(name: str):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[Fig] saved → {path}")


def plot_fear_greed_distribution(fg: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fear & Greed Index — Distribution Overview", fontsize=14, fontweight="bold")

    counts = fg["classification"].value_counts().reindex(SENTIMENT_ORDER).fillna(0)
    colors = [PALETTE[s] for s in SENTIMENT_ORDER]

    axes[0].bar(SENTIMENT_ORDER, counts.values, color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title("Days per Sentiment Class")
    axes[0].set_ylabel("Number of Days")
    axes[0].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")

    axes[1].hist(fg["value"] if "value" in fg.columns else fg["sentiment_score"],
                 bins=30, color="#4c72b0", edgecolor="white", alpha=0.85)
    axes[1].set_title("Sentiment Score Distribution")
    axes[1].set_xlabel("Score (0 = Extreme Fear, 100 = Extreme Greed)")

    plt.tight_layout()
    _save("01_fear_greed_distribution.png")


def plot_sentiment_timeline(fg: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(16, 4))
    score = fg["value"] if "value" in fg.columns else fg["sentiment_score"]
    ax.fill_between(fg["date"], score, alpha=0.3, color="#4c72b0")
    ax.plot(fg["date"], score, color="#4c72b0", linewidth=0.8)
    ax.axhline(50, color="grey", linestyle="--", linewidth=0.8, label="Neutral (50)")
    ax.set_title("Bitcoin Fear & Greed Index Over Time", fontsize=13, fontweight="bold")
    ax.set_ylabel("Sentiment Score")
    ax.legend()
    plt.tight_layout()
    _save("02_sentiment_timeline.png")


def plot_pnl_by_sentiment(sp: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Trader Performance by Market Sentiment", fontsize=14, fontweight="bold")
    colors = [PALETTE[s] for s in sp["sentiment"]]

    # Avg PnL
    axes[0].bar(sp["sentiment"], sp["avg_pnl"], color=colors, edgecolor="white")
    axes[0].set_title("Average Closed PnL per Trade")
    axes[0].set_ylabel("USD")
    axes[0].set_xticklabels(sp["sentiment"], rotation=20, ha="right")
    axes[0].axhline(0, color="black", linewidth=0.8)

    # Win rate
    axes[1].bar(sp["sentiment"], sp["win_rate"] * 100, color=colors, edgecolor="white")
    axes[1].set_title("Win Rate (%)")
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_xticklabels(sp["sentiment"], rotation=20, ha="right")
    axes[1].axhline(50, color="grey", linestyle="--", linewidth=0.8)

    # Trade count
    axes[2].bar(sp["sentiment"], sp["trades"], color=colors, edgecolor="white")
    axes[2].set_title("Number of Trades")
    axes[2].set_ylabel("Trades")
    axes[2].set_xticklabels(sp["sentiment"], rotation=20, ha="right")

    plt.tight_layout()
    _save("03_pnl_by_sentiment.png")


def plot_leverage_vs_pnl(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    sample = df.dropna(subset=["leverage", "closedpnl"]).sample(min(5000, len(df)), random_state=42)
    scatter = ax.scatter(
        sample["leverage"], sample["closedpnl"],
        c=sample["sentiment_score"], cmap="RdYlGn",
        alpha=0.5, s=15, edgecolors="none"
    )
    plt.colorbar(scatter, ax=ax, label="Sentiment Score")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Leverage")
    ax.set_ylabel("Closed PnL (USD)")
    ax.set_title("Leverage vs PnL — Coloured by Sentiment", fontsize=13, fontweight="bold")
    ax.set_ylim(sample["closedpnl"].quantile(0.01), sample["closedpnl"].quantile(0.99))
    plt.tight_layout()
    _save("04_leverage_vs_pnl.png")


def plot_symbol_performance(df: pd.DataFrame):
    sym = (
        df.groupby("symbol")
        .agg(total_pnl=("closedpnl","sum"), trades=("closedpnl","count"), win_rate=("is_win","mean"))
        .sort_values("total_pnl", ascending=True)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in sym["total_pnl"]]
    ax.barh(sym["symbol"], sym["total_pnl"], color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Total PnL (USD)")
    ax.set_title("Total PnL by Symbol", fontsize=13, fontweight="bold")
    for i, row in sym.iterrows():
        ax.text(row["total_pnl"] + (sym["total_pnl"].abs().max() * 0.01),
                i, f"{row['win_rate']*100:.0f}%", va="center", fontsize=8)
    plt.tight_layout()
    _save("05_symbol_performance.png")


def plot_heatmap_sentiment_symbol(df: pd.DataFrame):
    pivot = (
        df.dropna(subset=["sentiment"])
        .groupby(["sentiment", "symbol"])["closedpnl"]
        .mean()
        .unstack(fill_value=0)
        .reindex(SENTIMENT_ORDER)
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(pivot, cmap="RdYlGn", center=0, annot=True, fmt=".0f",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Avg PnL (USD)"})
    ax.set_title("Average PnL per Trade — Sentiment × Symbol", fontsize=13, fontweight="bold")
    ax.set_xlabel("Symbol")
    ax.set_ylabel("Sentiment")
    plt.tight_layout()
    _save("06_heatmap_sentiment_symbol.png")


def plot_winrate_heatmap_hour_sentiment(df: pd.DataFrame):
    pivot = (
        df.dropna(subset=["sentiment"])
        .groupby(["hour", "sentiment"])["is_win"]
        .mean()
        .unstack(fill_value=np.nan)
        .reindex(columns=SENTIMENT_ORDER)
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(pivot * 100, cmap="RdYlGn", center=50, annot=True, fmt=".0f",
                linewidths=0.4, ax=ax, cbar_kws={"label": "Win Rate (%)"})
    ax.set_title("Win Rate (%) by Hour of Day × Sentiment", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Hour of Day (UTC)")
    plt.tight_layout()
    _save("07_winrate_hour_sentiment.png")


def plot_cluster_scatter(clustered: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 7))
    palette_c = sns.color_palette("tab10", clustered["cluster"].nunique())
    for cl, grp in clustered.groupby("cluster"):
        ax.scatter(grp["pca_x"], grp["pca_y"], label=f"Cluster {cl}",
                   color=palette_c[cl], alpha=0.7, s=40, edgecolors="white", linewidth=0.5)
    ax.set_title("Trader Clusters (PCA Projection)", fontsize=13, fontweight="bold")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend(title="Cluster")
    plt.tight_layout()
    _save("08_trader_clusters.png")


def plot_cluster_profiles(clustered: pd.DataFrame):
    features = ["total_pnl", "win_rate", "avg_leverage", "total_volume", "total_trades"]
    profiles = clustered.groupby("cluster")[features].mean()

    fig, axes = plt.subplots(1, len(features), figsize=(18, 5))
    fig.suptitle("Cluster Profiles — Mean Feature Values", fontsize=14, fontweight="bold")

    palette_c = sns.color_palette("tab10", len(profiles))
    for i, feat in enumerate(features):
        axes[i].bar(profiles.index.astype(str), profiles[feat], color=palette_c, edgecolor="white")
        axes[i].set_title(feat.replace("_", " ").title())
        axes[i].set_xlabel("Cluster")
        if i == 0:
            axes[i].set_ylabel("Mean Value")

    plt.tight_layout()
    _save("09_cluster_profiles.png")


def plot_strategy_backtest(strat: pd.DataFrame):
    # Resample to daily for readability
    daily = strat.set_index("time").resample("D").last()[["cum_strategy", "cum_naive"]].dropna()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily.index, daily["cum_naive"],    label="Naive (all trades)", color="#4c72b0", linewidth=1.2)
    ax.plot(daily.index, daily["cum_strategy"], label="Sentiment Strategy",  color="#2ca02c", linewidth=1.5, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(daily.index, daily["cum_strategy"], alpha=0.1, color="#2ca02c")
    ax.set_title("Cumulative PnL: Sentiment-Aware Strategy vs. Naive", fontsize=13, fontweight="bold")
    ax.set_ylabel("Cumulative PnL (USD)")
    ax.legend()
    plt.tight_layout()
    _save("10_strategy_backtest.png")


def plot_side_sentiment(df: pd.DataFrame):
    sub = df.dropna(subset=["sentiment"]).copy()
    sub["side_clean"] = sub["side"].str.strip().str.title()
    ct = pd.crosstab(sub["sentiment"], sub["side_clean"]).reindex(SENTIMENT_ORDER)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(11, 5))
    ct_pct.plot(kind="bar", ax=ax, color=["#d62728","#2ca02c"], edgecolor="white", width=0.6)
    ax.set_title("Buy vs Sell Mix by Market Sentiment", fontsize=13, fontweight="bold")
    ax.set_ylabel("Percentage of Trades (%)")
    ax.set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    ax.axhline(50, color="grey", linestyle="--", linewidth=0.8)
    ax.legend(title="Side")
    plt.tight_layout()
    _save("11_side_sentiment.png")


def plot_rolling_correlation(df: pd.DataFrame):
    daily = (
        df.dropna(subset=["sentiment_score", "closedpnl"])
        .groupby("date")
        .agg(avg_pnl=("closedpnl","mean"), sentiment=("sentiment_score","mean"))
        .sort_index()
    )
    roll_corr = daily["avg_pnl"].rolling(30).corr(daily["sentiment"])

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(roll_corr.index, roll_corr, color="#9467bd", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(roll_corr.index, roll_corr, where=(roll_corr>0), alpha=0.2, color="#2ca02c", label="Positive corr")
    ax.fill_between(roll_corr.index, roll_corr, where=(roll_corr<0), alpha=0.2, color="#d62728", label="Negative corr")
    ax.set_title("30-Day Rolling Correlation: Sentiment Score vs. Average Daily PnL", fontsize=13, fontweight="bold")
    ax.set_ylabel("Pearson r")
    ax.legend()
    plt.tight_layout()
    _save("12_rolling_correlation.png")


# ══════════════════════════════════════════════════════════════════════════════
# 8.  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_full_analysis(
    trades_path: str = "data/hyperliquid_trades.csv",
    fg_path:     str = "data/fear_greed_index.csv",
):
    print("\n" + "="*60)
    print("  TRADER–SENTIMENT ANALYSIS  |  Primetrade.ai Assignment")
    print("="*60 + "\n")

    # Load
    fg     = load_fear_greed(fg_path)
    trades = load_trades(trades_path)

    # Merge & engineer
    merged = merge_datasets(trades, fg)
    merged = engineer_features(merged)

    # Aggregations
    acct_profiles = build_account_profiles(merged)
    sent_perf     = build_sentiment_performance(merged)

    # Stats
    print("\n── Statistical Tests ──")
    stats_results = run_statistical_tests(merged)
    for k, v in stats_results.items():
        print(f"  {k}: {v}")

    # Clustering
    print("\n── Trader Clustering ──")
    clustered, sil = cluster_traders(acct_profiles)

    # Strategy
    strat = backtest_sentiment_strategy(merged)

    # ── Visualisations ──────────────────────────────────────────────────────
    print("\n── Generating Figures ──")
    plot_fear_greed_distribution(fg)
    plot_sentiment_timeline(fg)
    plot_pnl_by_sentiment(sent_perf)
    plot_leverage_vs_pnl(merged)
    plot_symbol_performance(merged)
    plot_heatmap_sentiment_symbol(merged)
    plot_winrate_heatmap_hour_sentiment(merged)
    plot_cluster_scatter(clustered)
    plot_cluster_profiles(clustered)
    plot_strategy_backtest(strat)
    plot_side_sentiment(merged)
    plot_rolling_correlation(merged)

    print("\n[✓] All figures saved to reports/figures/")
    return {
        "fg":            fg,
        "trades":        trades,
        "merged":        merged,
        "acct_profiles": acct_profiles,
        "sent_perf":     sent_perf,
        "stats":         stats_results,
        "clustered":     clustered,
        "strat":         strat,
    }


if __name__ == "__main__":
    results = run_full_analysis()
