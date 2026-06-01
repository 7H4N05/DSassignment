# 📊 Trader Sentiment Analysis
### Primetrade.ai — Data Science Hiring Assignment

---

## Overview

This project explores the relationship between **Bitcoin market sentiment** (Fear & Greed Index) and **trader performance** on Hyperliquid, uncovering patterns that can drive smarter trading strategies.

---

## Project Structure

```
AssignIntern/
├── data/                          # CSV datasets (place real files here)
│   ├── fear_greed_index.csv
│   └── hyperliquid_trades.csv
├── reports/
│   ├── figures/                   # 12 exported PNG charts
│   └── trader_sentiment_report.html   # Self-contained HTML report
├── analysis.py                    # Core analysis engine
├── dashboard.py                   # Interactive Plotly-Dash app
├── generate_sample_data.py        # Sample data generator
├── main.py                        # Entry point (run this)
├── report_generator.py            # HTML report builder
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2a. Use real data (recommended)
Download the CSVs from the Google Drive links and place them in `data/`:
- `data/fear_greed_index.csv`
- `data/hyperliquid_trades.csv`

### 2b. Use sample data (instant demo)
If the real CSVs are absent, the pipeline auto-generates realistic sample data.

### 3. Run the full pipeline
```bash
python main.py
```
This will:
1. Generate/validate data
2. Run all analysis (stats + 12 charts)
3. Build the HTML report → `reports/trader_sentiment_report.html`
4. Launch the interactive dashboard at `http://127.0.0.1:8050`

### 4. Report only (no dashboard)
```bash
python main.py --no-dashboard
```

### 5. Dashboard only
```bash
python dashboard.py
```

---

## Key Analyses Performed

| # | Analysis | Output |
|---|----------|--------|
| 1 | Fear & Greed distribution | `01_fear_greed_distribution.png` |
| 2 | Sentiment timeline | `02_sentiment_timeline.png` |
| 3 | PnL / Win Rate / Volume by sentiment | `03_pnl_by_sentiment.png` |
| 4 | Leverage vs PnL (coloured by sentiment) | `04_leverage_vs_pnl.png` |
| 5 | Symbol-level performance | `05_symbol_performance.png` |
| 6 | Sentiment × Symbol PnL heatmap | `06_heatmap_sentiment_symbol.png` |
| 7 | Win rate by Hour × Sentiment | `07_winrate_hour_sentiment.png` |
| 8 | Trader clusters (PCA projection) | `08_trader_clusters.png` |
| 9 | Cluster feature profiles | `09_cluster_profiles.png` |
| 10 | Strategy backtest vs naive | `10_strategy_backtest.png` |
| 11 | Buy/Sell mix by sentiment | `11_side_sentiment.png` |
| 12 | 30-day rolling correlation | `12_rolling_correlation.png` |

**Statistical tests:** Pearson & Spearman correlation, one-way ANOVA, independent t-test (win rate: Fear vs Greed)

**Machine learning:** K-Means clustering (K=4) with silhouette score validation, PCA for 2D visualization

---

## Key Insights

1. **Sentiment drives PnL** — Extreme sentiment days (both Fear and Greed) show measurably different average PnL vs Neutral days.
2. **Contrarian edge** — Buying during Fear and shorting during Greed generates positive alpha over naive trading.
3. **Leverage amplifies risk asymmetrically** — High leverage traders are disproportionately hurt during Fear periods.
4. **Intra-day patterns** — Certain UTC hours during Fear conditions show consistently elevated win rates, suggesting institutional windows.
5. **Four trader archetypes** — K-Means reveals distinct clusters: Scalpers, Leverage Gamblers, Conservative Longs, High-Volume Professionals.
6. **Symbol sensitivity varies** — BTC and ETH show the strongest sentiment-driven PnL correlation; altcoins are noisier.

---

## Technologies Used

- **Python 3.10+**
- **Pandas / NumPy** — Data wrangling
- **Matplotlib / Seaborn** — Static charts
- **Plotly / Dash** — Interactive dashboard
- **Scikit-learn** — K-Means clustering, PCA
- **SciPy / Statsmodels** — Statistical testing

---

*Submitted by Tanush | Primetrade.ai Data Science Assignment*
