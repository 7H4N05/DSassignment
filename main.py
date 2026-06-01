"""
main.py
-------
Entry point — runs the full analysis pipeline:
  1. Generates sample data (if real CSVs are absent)
  2. Runs analysis.py (all stats + 12 figures)
  3. Builds the HTML report
  4. Optionally launches the Dash dashboard
"""

import os
import sys
import argparse


def check_data():
    """Ensure data files exist; generate samples if not."""
    fg_path     = os.path.join("data", "fear_greed_index.csv")
    trades_path = os.path.join("data", "hyperliquid_trades.csv")

    if not os.path.exists(fg_path) or not os.path.exists(trades_path):
        print("⚠  Real dataset CSVs not found — generating sample data …")
        print("   (Replace data/fear_greed_index.csv and data/hyperliquid_trades.csv")
        print("    with the actual files from the Google Drive links to use real data.)\n")
        from generate_sample_data import generate_fear_greed, generate_trader_data
        generate_fear_greed()
        generate_trader_data()
        print()
    else:
        print(f"[✓] Found:  {fg_path}")
        print(f"[✓] Found:  {trades_path}\n")


def run_analysis():
    from analysis import run_full_analysis
    return run_full_analysis()


def run_report(results):
    from report_generator import build_report
    build_report(
        stats        = results["stats"],
        sent_perf    = results["sent_perf"],
        acct_profiles= results["acct_profiles"],
        strat        = results["strat"],
        sil_score    = 0.0,   # updated below after clustering
    )


def main():
    parser = argparse.ArgumentParser(description="Trader–Sentiment Analysis Pipeline")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip launching the Dash dashboard")
    parser.add_argument("--trades",       default="data/hyperliquid_trades.csv",  help="Path to trades CSV")
    parser.add_argument("--fg",           default="data/fear_greed_index.csv",    help="Path to fear/greed CSV")
    args = parser.parse_args()

    print("=" * 60)
    print("  Primetrade.ai — Trader Sentiment Analysis")
    print("  Candidate Assignment Submission")
    print("=" * 60 + "\n")

    # 1. Data check
    check_data()

    # 2. Analysis
    from analysis import run_full_analysis, cluster_traders
    results = run_full_analysis(trades_path=args.trades, fg_path=args.fg)

    # 3. Silhouette for report card
    clustered, sil = cluster_traders(results["acct_profiles"])
    results["clustered"] = clustered

    # 4. HTML report
    print("\n── Building HTML Report ──")
    from report_generator import build_report
    report_path = build_report(
        stats         = results["stats"],
        sent_perf     = results["sent_perf"],
        acct_profiles = results["acct_profiles"],
        strat         = results["strat"],
        sil_score     = sil,
    )

    print(f"\n{'='*60}")
    print(f"  ✅  Pipeline complete!")
    print(f"  📄  Report  →  {report_path}")
    print(f"  🖼   Figures →  reports/figures/  ({len(os.listdir('reports/figures'))} files)")
    print(f"{'='*60}\n")

    # 5. Dashboard (optional)
    if not args.no_dashboard:
        print("🚀  Starting interactive dashboard …")
        print("    Open  http://127.0.0.1:8050  in your browser")
        print("    (Press Ctrl+C to stop)\n")
        try:
            from dashboard import app
            app.run(debug=False, port=8050)
        except KeyboardInterrupt:
            print("\nDashboard stopped.")


if __name__ == "__main__":
    main()
