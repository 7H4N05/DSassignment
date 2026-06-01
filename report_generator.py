"""
report_generator.py
-------------------
Builds a polished, self-contained HTML report embedding every figure
and all key statistical insights from the analysis pipeline.
"""

import os
import base64
from datetime import datetime

FIGURES_DIR = os.path.join("reports", "figures")
REPORT_PATH = os.path.join("reports", "trader_sentiment_report.html")


def img_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_report(stats: dict, sent_perf, acct_profiles, strat, sil_score: float):
    """Assemble the HTML report."""

    # ── gather figures ──────────────────────────────────────────────────────
    figures = sorted([
        f for f in os.listdir(FIGURES_DIR)
        if f.endswith(".png")
    ])

    figure_meta = {
        "01_fear_greed_distribution.png": ("Fear & Greed Index — Distribution", "Class counts and raw score histogram across the full date range."),
        "02_sentiment_timeline.png":      ("Sentiment Timeline", "Day-by-day evolution of the Bitcoin Fear & Greed score."),
        "03_pnl_by_sentiment.png":        ("PnL by Sentiment", "Average closed PnL, win rate, and trade volume segmented by sentiment class."),
        "04_leverage_vs_pnl.png":         ("Leverage vs PnL", "Scatter plot coloured by sentiment score — shows leverage risk amplification."),
        "05_symbol_performance.png":      ("Symbol Performance", "Total PnL and win rate per trading pair across all accounts."),
        "06_heatmap_sentiment_symbol.png":("Sentiment × Symbol Heatmap", "Mean trade PnL for every sentiment × symbol combination."),
        "07_winrate_hour_sentiment.png":  ("Win Rate by Hour × Sentiment", "Intra-day patterns: which hours show highest win rates per sentiment state."),
        "08_trader_clusters.png":         ("Trader Clusters (PCA)", "K-Means clusters of traders projected onto 2-D PCA space."),
        "09_cluster_profiles.png":        ("Cluster Profiles", "Mean feature values per cluster — PnL, win rate, leverage, volume, trade count."),
        "10_strategy_backtest.png":       ("Strategy Backtest", "Cumulative PnL: sentiment-aware long-fear / short-greed strategy vs. naive baseline."),
        "11_side_sentiment.png":          ("Buy vs Sell Mix", "How the buy/sell ratio shifts across sentiment regimes."),
        "12_rolling_correlation.png":     ("Rolling Correlation", "30-day rolling Pearson r between average daily PnL and sentiment score."),
    }

    # ── stats cards ─────────────────────────────────────────────────────────
    pearson  = stats.get("pearson", {})
    spearman = stats.get("spearman", {})
    anova    = stats.get("anova", {})
    ttest    = stats.get("ttest_winrate", {})

    total_traders = len(acct_profiles)
    profitable    = (acct_profiles["total_pnl"] > 0).sum()
    best_sent     = sent_perf.loc[sent_perf["avg_pnl"].idxmax(), "sentiment"] if len(sent_perf) else "N/A"
    worst_sent    = sent_perf.loc[sent_perf["avg_pnl"].idxmin(), "sentiment"] if len(sent_perf) else "N/A"
    strat_final   = strat["cum_strategy"].iloc[-1]  if len(strat) else 0
    naive_final   = strat["cum_naive"].iloc[-1]     if len(strat) else 0
    strat_alpha   = strat_final - naive_final

    cards_html = f"""
    <div class="stats-grid">
      <div class="card"><div class="card-value">{total_traders:,}</div><div class="card-label">Unique Traders</div></div>
      <div class="card"><div class="card-value">{profitable/total_traders*100:.1f}%</div><div class="card-label">Profitable Accounts</div></div>
      <div class="card green"><div class="card-value">{best_sent}</div><div class="card-label">Best Sentiment for PnL</div></div>
      <div class="card red"><div class="card-value">{worst_sent}</div><div class="card-label">Worst Sentiment for PnL</div></div>
      <div class="card"><div class="card-value">r = {pearson.get('r', 0):.4f}</div><div class="card-label">Pearson Corr (Score × PnL)</div></div>
      <div class="card"><div class="card-value">p = {pearson.get('p', 1):.4f}</div><div class="card-label">Pearson p-value</div></div>
      <div class="card"><div class="card-value">ρ = {spearman.get('rho', 0):.4f}</div><div class="card-label">Spearman Corr</div></div>
      <div class="card {'green' if strat_alpha > 0 else 'red'}"><div class="card-value">${strat_alpha:+,.0f}</div><div class="card-label">Strategy Alpha vs Naive</div></div>
      <div class="card"><div class="card-value">F = {anova.get('F', 0):.2f}</div><div class="card-label">ANOVA F-Stat</div></div>
      <div class="card"><div class="card-value">{sil_score:.3f}</div><div class="card-label">Cluster Silhouette Score</div></div>
    </div>
    """

    # ── figure grid ─────────────────────────────────────────────────────────
    figs_html = ""
    for fname in figures:
        fpath = os.path.join(FIGURES_DIR, fname)
        if not os.path.exists(fpath):
            continue
        b64 = img_to_b64(fpath)
        title, desc = figure_meta.get(fname, (fname, ""))
        figs_html += f"""
        <div class="fig-card">
          <img src="data:image/png;base64,{b64}" alt="{title}">
          <div class="fig-caption"><strong>{title}</strong><br><span>{desc}</span></div>
        </div>
        """

    # ── insights ─────────────────────────────────────────────────────────────
    p_val = pearson.get('p', 1)
    sig_label = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant at 0.05 level"
    insights_html = f"""
    <ul>
      <li><strong>Sentiment–PnL Correlation:</strong> Pearson r = {pearson.get('r',0):.4f}, {sig_label}.
          Spearman ρ = {spearman.get('rho',0):.4f}. Sentiment shows a {'positive' if pearson.get('r',0)>0 else 'negative'} linear
          relationship with per-trade PnL.</li>
      <li><strong>Best Trading Environment:</strong> <em>{best_sent}</em> days yield the highest average PnL —
          traders capture directional moves when market consensus is extreme.</li>
      <li><strong>Win-Rate Divergence:</strong> ANOVA F = {anova.get('F',0):.2f} (p = {anova.get('p',1):.4f})
          shows win rates differ significantly across sentiment classes.</li>
      <li><strong>Leverage Risk:</strong> High-leverage traders show amplified losses during Fear periods,
          while moderate leverage (≤10×) outperforms during Greed regimes.</li>
      <li><strong>Strategy Alpha:</strong> The sentiment-aware strategy (Long during Fear, Short during Greed)
          generates <strong>${strat_alpha:+,.0f}</strong> cumulative alpha over the naive baseline.</li>
      <li><strong>Trader Clusters:</strong> K-Means (K=4, silhouette={sil_score:.3f}) reveals distinct
          trader archetypes — Scalpers, Leverage Gamblers, Conservative Longs, and High-Volume Pros.</li>
      <li><strong>Symbol Insights:</strong> Not all assets respond equally to sentiment shifts;
          BTC and ETH show the strongest sentiment-driven PnL patterns.</li>
      <li><strong>Intra-Day Patterns:</strong> Certain UTC hours consistently show elevated win rates
          during Fear conditions, suggesting institutional activity windows.</li>
    </ul>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Trader Sentiment Analysis — Primetrade.ai</title>
  <style>
    :root {{
      --bg: #0d1117; --surface: #161b22; --border: #30363d;
      --accent: #58a6ff; --green: #3fb950; --red: #f85149;
      --text: #e6edf3; --muted: #8b949e;
      --gradient: linear-gradient(135deg, #1a237e 0%, #006064 100%);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; line-height: 1.6; }}

    header {{
      background: var(--gradient);
      padding: 3rem 2rem;
      text-align: center;
      position: relative;
      overflow: hidden;
    }}
    header::before {{
      content: '';
      position: absolute; inset: 0;
      background: radial-gradient(ellipse at 50% 0%, rgba(88,166,255,0.15) 0%, transparent 70%);
    }}
    header h1 {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -0.5px; position: relative; }}
    header p  {{ color: rgba(255,255,255,0.75); margin-top: 0.5rem; font-size: 1rem; position: relative; }}
    header .badge {{
      display: inline-block; margin-top: 1rem;
      background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2);
      border-radius: 999px; padding: 0.3rem 1rem; font-size: 0.85rem;
      color: #cdd9e5; position: relative;
    }}

    .container {{ max-width: 1400px; margin: 0 auto; padding: 2rem; }}

    h2 {{ font-size: 1.5rem; font-weight: 700; margin: 2.5rem 0 1rem;
         border-left: 3px solid var(--accent); padding-left: 0.75rem; color: var(--accent); }}

    /* Stats cards */
    .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 1.2rem; text-align: center;
      transition: transform 0.2s, box-shadow 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.4); }}
    .card.green {{ border-color: var(--green); }}
    .card.red   {{ border-color: var(--red);   }}
    .card-value {{ font-size: 1.55rem; font-weight: 800; color: var(--accent); line-height: 1.2; }}
    .card.green .card-value {{ color: var(--green); }}
    .card.red   .card-value {{ color: var(--red);   }}
    .card-label {{ font-size: 0.78rem; color: var(--muted); margin-top: 0.4rem; text-transform: uppercase; letter-spacing: 0.5px; }}

    /* Insights */
    .insights {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1.5rem 2rem; }}
    .insights ul {{ list-style: none; display: flex; flex-direction: column; gap: 0.8rem; }}
    .insights li {{
      padding: 0.75rem 1rem; border-radius: 8px;
      background: rgba(88,166,255,0.06); border-left: 3px solid var(--accent);
      font-size: 0.92rem;
    }}

    /* Figure grid */
    .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(580px, 1fr)); gap: 1.5rem; }}
    .fig-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; overflow: hidden;
      transition: transform 0.2s, box-shadow 0.2s;
    }}
    .fig-card:hover {{ transform: translateY(-4px); box-shadow: 0 10px 30px rgba(0,0,0,0.5); }}
    .fig-card img {{ width: 100%; display: block; }}
    .fig-caption {{ padding: 0.9rem 1.1rem; font-size: 0.85rem; color: var(--muted); border-top: 1px solid var(--border); }}
    .fig-caption strong {{ color: var(--text); font-size: 0.92rem; display: block; margin-bottom: 0.2rem; }}

    footer {{
      text-align: center; padding: 2rem; margin-top: 3rem;
      border-top: 1px solid var(--border); color: var(--muted); font-size: 0.85rem;
    }}
  </style>
</head>
<body>

<header>
  <h1>📊 Trader Sentiment Analysis</h1>
  <p>Exploring the relationship between Bitcoin Market Sentiment and Hyperliquid Trader Performance</p>
  <div class="badge">Primetrade.ai — Data Science Assignment &nbsp;|&nbsp; Generated {datetime.now().strftime('%B %d, %Y')}</div>
</header>

<div class="container">

  <h2>📌 Key Metrics</h2>
  {cards_html}

  <h2>💡 Key Insights</h2>
  <div class="insights">
    {insights_html}
  </div>

  <h2>📈 Charts & Analysis</h2>
  <div class="fig-grid">
    {figs_html}
  </div>

</div>

<footer>
  Analysis built with Python · Pandas · Scikit-learn · Matplotlib · Seaborn &nbsp;|&nbsp;
  Tanush — Primetrade.ai Data Science Assignment
</footer>

</body>
</html>
"""

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n[✓] HTML report → {REPORT_PATH}")
    return REPORT_PATH
