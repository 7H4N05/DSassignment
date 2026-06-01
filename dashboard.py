"""
dashboard.py
------------
Interactive Plotly-Dash dashboard for the Trader–Sentiment analysis.
Run:  python dashboard.py
Then open  http://127.0.0.1:8050  in a browser.
"""

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc

# ── Colour map ────────────────────────────────────────────────────────────────
SENTIMENT_ORDER  = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
SENTIMENT_COLORS = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#8c8c8c",
    "Greed":        "#2ca02c",
    "Extreme Greed":"#1f77b4",
}

# ── Load data (generated or real) ────────────────────────────────────────────
def load_data():
    from analysis import (
        load_fear_greed, load_trades, merge_datasets, engineer_features,
        build_account_profiles, build_sentiment_performance,
        backtest_sentiment_strategy
    )
    fg     = load_fear_greed()
    trades = load_trades()
    merged = merge_datasets(trades, fg)
    merged = engineer_features(merged)
    acct   = build_account_profiles(merged)
    sp     = build_sentiment_performance(merged)
    strat  = backtest_sentiment_strategy(merged)
    return fg, merged, acct, sp, strat

print("Loading data …")
fg, merged, acct, sp, strat = load_data()
print("Data loaded ✓")

# ══════════════════════════════════════════════════════════════════════════════
# DASH APP
# ══════════════════════════════════════════════════════════════════════════════

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    title="Trader Sentiment Dashboard | Primetrade.ai",
    suppress_callback_exceptions=True,
)

CARD_STYLE = {
    "background": "#161b22",
    "border": "1px solid #30363d",
    "borderRadius": "12px",
    "padding": "1.2rem",
    "textAlign": "center",
}

def stat_card(value, label, color="#58a6ff"):
    return html.Div([
        html.Div(str(value), style={"fontSize": "1.8rem", "fontWeight": "800", "color": color}),
        html.Div(label, style={"fontSize": "0.75rem", "color": "#8b949e", "textTransform": "uppercase",
                               "letterSpacing": "0.5px", "marginTop": "4px"}),
    ], style=CARD_STYLE)


# ── Pre-build static figures ──────────────────────────────────────────────────

def fig_sentiment_timeline():
    df = fg.sort_values("date")
    score_col = "value" if "value" in df.columns else "sentiment_score"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df[score_col],
        mode="lines", fill="tozeroy",
        line=dict(color="#58a6ff", width=1.5),
        fillcolor="rgba(88,166,255,0.15)",
        name="Sentiment Score",
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="#8b949e", annotation_text="Neutral")
    fig.update_layout(
        title="Bitcoin Fear & Greed Index Over Time",
        xaxis_title="Date", yaxis_title="Score",
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        margin=dict(t=50, b=40),
    )
    return fig


def fig_pnl_by_sentiment():
    fig = make_subplots(rows=1, cols=3,
        subplot_titles=["Avg PnL per Trade (USD)", "Win Rate (%)", "Trade Count"])
    for col_i, (col, mult) in enumerate([("avg_pnl", 1), ("win_rate", 100), ("trades", 1)], 1):
        vals = sp[col] * mult if col == "win_rate" else sp[col]
        fig.add_trace(go.Bar(
            x=sp["sentiment"], y=vals,
            marker_color=[SENTIMENT_COLORS[s] for s in sp["sentiment"]],
            showlegend=False,
        ), row=1, col=col_i)
    fig.update_layout(
        title="Trader Performance by Market Sentiment",
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        margin=dict(t=60, b=40),
    )
    return fig


def fig_backtest():
    strat_daily = (
        strat.set_index("time")
        .resample("D")[["cum_strategy","cum_naive"]]
        .last().dropna().reset_index()
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=strat_daily["time"], y=strat_daily["cum_naive"],
        name="Naive", line=dict(color="#58a6ff", width=1.5)))
    fig.add_trace(go.Scatter(x=strat_daily["time"], y=strat_daily["cum_strategy"],
        name="Sentiment Strategy", line=dict(color="#3fb950", width=2, dash="dash"),
        fill="tonexty", fillcolor="rgba(63,185,80,0.07)"))
    fig.add_hline(y=0, line_color="#8b949e", line_dash="dot")
    fig.update_layout(
        title="Cumulative PnL — Sentiment Strategy vs. Naive",
        xaxis_title="Date", yaxis_title="Cumulative PnL (USD)",
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        legend=dict(x=0.01, y=0.99),
        margin=dict(t=50, b=40),
    )
    return fig


def fig_leverage_scatter():
    sample = merged.dropna(subset=["leverage", "closedpnl", "sentiment_score"]).sample(
        min(4000, len(merged)), random_state=42)
    fig = px.scatter(
        sample, x="leverage", y="closedpnl",
        color="sentiment_score", color_continuous_scale="RdYlGn",
        opacity=0.55, size_max=8,
        title="Leverage vs Closed PnL (coloured by Sentiment)",
        labels={"leverage": "Leverage", "closedpnl": "Closed PnL (USD)", "sentiment_score": "Sentiment"},
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        margin=dict(t=50, b=40),
    )
    # Clip y-axis to 1st–99th percentile
    lo = sample["closedpnl"].quantile(0.01)
    hi = sample["closedpnl"].quantile(0.99)
    fig.update_yaxes(range=[lo, hi])
    return fig


def fig_symbol_pnl():
    sym = (
        merged.groupby("symbol")
        .agg(total_pnl=("closedpnl", "sum"), win_rate=("is_win","mean"))
        .sort_values("total_pnl")
        .reset_index()
    )
    fig = px.bar(
        sym, x="total_pnl", y="symbol", orientation="h",
        color="total_pnl", color_continuous_scale="RdYlGn",
        title="Total PnL by Symbol",
        labels={"total_pnl": "Total PnL (USD)", "symbol": "Symbol"},
        text=sym["win_rate"].map(lambda v: f"{v*100:.0f}% WR"),
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        coloraxis_showscale=False, margin=dict(t=50, b=40),
    )
    return fig


# ── Layout ────────────────────────────────────────────────────────────────────

total_traders = len(acct)
profitable    = (acct["total_pnl"] > 0).sum()
best_sent     = sp.loc[sp["avg_pnl"].idxmax(), "sentiment"] if len(sp) else "N/A"
strat_alpha   = strat["cum_strategy"].iloc[-1] - strat["cum_naive"].iloc[-1] if len(strat) else 0
total_trades  = len(merged)

app.layout = dbc.Container([

    # Header
    html.Div([
        html.H1("📊 Trader Sentiment Dashboard",
                style={"fontWeight": "900", "fontSize": "2.2rem", "marginBottom": "0.3rem"}),
        html.P("Bitcoin Fear & Greed × Hyperliquid Historical Trades — Primetrade.ai Assignment",
               style={"color": "#8b949e", "fontSize": "0.95rem"}),
    ], style={
        "background": "linear-gradient(135deg, #1a237e 0%, #006064 100%)",
        "padding": "2.5rem 2rem", "marginBottom": "2rem",
        "borderRadius": "0 0 16px 16px", "textAlign": "center",
    }),

    # KPI row
    dbc.Row([
        dbc.Col(stat_card(f"{total_traders:,}", "Unique Traders"), width=3),
        dbc.Col(stat_card(f"{profitable/total_traders*100:.1f}%", "Profitable Accounts", "#3fb950"), width=3),
        dbc.Col(stat_card(f"{total_trades:,}", "Total Trades"), width=3),
        dbc.Col(stat_card(f"${strat_alpha:+,.0f}", "Strategy Alpha", "#3fb950" if strat_alpha > 0 else "#f85149"), width=3),
    ], className="mb-4 g-3"),

    # Tab-based navigation
    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="📈 Overview",          value="overview"),
        dcc.Tab(label="🧠 Sentiment Analysis", value="sentiment"),
        dcc.Tab(label="🔬 Strategy & Backtest",value="backtest"),
        dcc.Tab(label="👥 Trader Explorer",   value="traders"),
    ], style={"marginBottom": "1.5rem"}),

    html.Div(id="tab-content"),

], fluid=True, style={"minHeight": "100vh", "backgroundColor": "#0d1117", "color": "#e6edf3"})


# ── Tab callbacks ─────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "overview":
        return dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_sentiment_timeline(), style={"height": "320px"}), width=12),
            dbc.Col(dcc.Graph(figure=fig_pnl_by_sentiment(),  style={"height": "360px"}), width=12),
            dbc.Col(dcc.Graph(figure=fig_symbol_pnl(),        style={"height": "380px"}), width=6),
            dbc.Col(dcc.Graph(figure=fig_leverage_scatter(),  style={"height": "380px"}), width=6),
        ], className="g-3")

    elif tab == "sentiment":
        # Dynamic: filter by symbol
        symbols = sorted(merged["symbol"].dropna().unique())
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.Label("Filter by Symbol", style={"color": "#8b949e", "fontSize": "0.85rem"}),
                    dcc.Dropdown(
                        id="sym-filter",
                        options=[{"label": "All Symbols", "value": "ALL"}] +
                                [{"label": s, "value": s} for s in symbols],
                        value="ALL",
                        style={"backgroundColor": "#161b22", "color": "#000"},
                    ),
                ], width=4),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="sentiment-pnl-bar",  style={"height": "350px"}), width=6),
                dbc.Col(dcc.Graph(id="sentiment-winrate-bar", style={"height": "350px"}), width=6),
            ], className="g-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="sentiment-volume-bar", style={"height": "350px"}), width=6),
                dbc.Col(dcc.Graph(id="sentiment-leverage-bar", style={"height": "350px"}), width=6),
            ], className="g-3"),
        ])

    elif tab == "backtest":
        return dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_backtest(), style={"height": "420px"}), width=12),
            dbc.Col([
                html.Div([
                    html.H5("Strategy Rules", style={"color": "#58a6ff"}),
                    html.Ul([
                        html.Li("LONG-only during Extreme Fear or Fear days"),
                        html.Li("SHORT-only during Extreme Greed or Greed days"),
                        html.Li("Neutral days: no position taken"),
                    ]),
                    html.Hr(style={"borderColor": "#30363d"}),
                    html.P(f"Final Strategy PnL:  ${strat['cum_strategy'].iloc[-1]:+,.2f}" if len(strat) else ""),
                    html.P(f"Final Naive PnL:      ${strat['cum_naive'].iloc[-1]:+,.2f}"   if len(strat) else ""),
                    html.P(f"Alpha Generated:      ${strat_alpha:+,.2f}", style={"color": "#3fb950" if strat_alpha>0 else "#f85149", "fontWeight": "700"}),
                ], style={**CARD_STYLE, "textAlign":"left", "height":"100%"}),
            ], width=4),
        ], className="g-3")

    elif tab == "traders":
        top_n = acct.nlargest(20, "total_pnl")
        fig = px.bar(top_n, x="account", y="total_pnl",
            color="win_rate", color_continuous_scale="RdYlGn",
            title="Top 20 Traders by Total PnL",
            labels={"account": "Account", "total_pnl": "Total PnL (USD)", "win_rate": "Win Rate"},
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            xaxis=dict(tickangle=30, tickfont=dict(size=9)),
        )
        bottom_n = acct.nsmallest(20, "total_pnl")
        fig2 = px.bar(bottom_n, x="account", y="total_pnl",
            color="win_rate", color_continuous_scale="RdYlGn",
            title="Bottom 20 Traders by Total PnL",
            labels={"account": "Account", "total_pnl": "Total PnL (USD)", "win_rate": "Win Rate"},
        )
        fig2.update_layout(
            template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            xaxis=dict(tickangle=30, tickfont=dict(size=9)),
        )
        return dbc.Row([
            dbc.Col(dcc.Graph(figure=fig,  style={"height": "400px"}), width=6),
            dbc.Col(dcc.Graph(figure=fig2, style={"height": "400px"}), width=6),
        ], className="g-3")

    return html.Div("Select a tab.")


# ── Sentiment tab dynamic callbacks ──────────────────────────────────────────

def make_sentiment_bar(df_sub, y_col, title, ylabel, mult=1):
    sp_sub = (
        df_sub.dropna(subset=["sentiment"])
        .groupby("sentiment")
        .agg(**{y_col: (y_col, "mean") if y_col != "trades" else ("closedpnl","count")})
        .reindex(SENTIMENT_ORDER)
        .reset_index()
    )
    sp_sub[y_col] = sp_sub[y_col] * mult
    fig = px.bar(sp_sub, x="sentiment", y=y_col,
        color="sentiment", color_discrete_map=SENTIMENT_COLORS,
        title=title, labels={"sentiment":"Sentiment", y_col: ylabel},
        category_orders={"sentiment": SENTIMENT_ORDER},
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        showlegend=False, margin=dict(t=50, b=40))
    return fig


@app.callback(
    Output("sentiment-pnl-bar",     "figure"),
    Output("sentiment-winrate-bar", "figure"),
    Output("sentiment-volume-bar",  "figure"),
    Output("sentiment-leverage-bar","figure"),
    Input("sym-filter", "value"),
)
def update_sentiment_charts(symbol):
    df_sub = merged if symbol == "ALL" else merged[merged["symbol"] == symbol]
    f1 = make_sentiment_bar(df_sub, "closedpnl",   "Avg PnL per Trade",   "Avg PnL (USD)")
    f2 = make_sentiment_bar(df_sub, "is_win",       "Win Rate",             "Win Rate (%)", mult=100)
    f3 = make_sentiment_bar(df_sub, "notional_usd", "Avg Trade Volume",    "Avg Notional (USD)")
    f4 = make_sentiment_bar(df_sub, "leverage",     "Avg Leverage",         "Leverage")
    return f1, f2, f3, f4


if __name__ == "__main__":
    print("\n🚀  Dashboard running at  http://127.0.0.1:8050\n")
    app.run(debug=False, port=8050)
