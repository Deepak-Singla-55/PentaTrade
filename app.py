"""PentaTrade — Professional Explainable 5-Factor Financial Analytics Dashboard.

HISTORICAL SIMULATION ONLY: No real-money trading, live brokerage execution,
paid APIs, or investment advice.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.backtester import BacktestResult, run_backtest
from src.data_loader import (
    DEFAULT_RAW_CSV,
    DEFAULT_SPLIT_RATIO,
    DEFAULT_SYMBOL,
    EXCHANGE_LABEL,
    load_and_prepare_dataset,
)
from src.decision_engine import (
    CONTRIBUTION_COLUMNS,
    DEFAULT_FACTOR_WEIGHTS,
    DecisionConfig,
    summarize_factor_breakdown,
)
from src.factors import FACTOR_KEYS, FACTOR_LABELS, FactorConfig
from src.reporting import (
    build_html_report,
    build_markdown_report,
    compute_monthly_pnl_table,
    run_factor_ablation,
)
from src.risk_manager import RiskConfig

# ---------------------------------------------------------------------------
# Color palette & theme tokens (accessible dark financial theme)
# ---------------------------------------------------------------------------
BG_CANVAS = "#0a0f1c"
BG_CARD = "#111827"
BG_ELEVATED = "#162032"
BORDER = "#1e293b"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#f43f5e"
ACCENT_AMBER = "#f59e0b"

st.set_page_config(
    page_title="PentaTrade — Quantitative Decision Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {BG_CANVAS};
        color: {TEXT_PRIMARY};
    }}
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.2rem;
        max-width: 1480px;
    }}
    [data-testid="stSidebar"] {{
        background-color: #0d1424;
        border-right: 1px solid {BORDER};
    }}
    .pt-hero {{
        background: linear-gradient(125deg, #0d172a 0%, #112240 60%, #102a43 100%);
        border: 1px solid #243b55;
        border-radius: 14px;
        padding: 1.2rem 1.6rem;
        margin-bottom: 1rem;
    }}
    .pt-hero-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }}
    .pt-title {{
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff;
        margin: 0;
    }}
    .pt-sub {{
        color: #cbd5e1;
        font-size: 0.94rem;
        margin: 0.25rem 0 0 0;
    }}
    .pt-pill-sim {{
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid {ACCENT_AMBER};
        color: #fde68a;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
    }}
    .pt-pill-ok {{
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid {ACCENT_GREEN};
        color: #6ee7b7;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        display: inline-block;
    }}
    .pt-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        height: 100%;
    }}
    .pt-card-buy {{ border-left: 4px solid {ACCENT_GREEN}; }}
    .pt-card-sell {{ border-left: 4px solid {ACCENT_RED}; }}
    .pt-card-neutral {{ border-left: 4px solid #64748b; }}
    .pt-card-dev {{ border-left: 4px solid {ACCENT_CYAN}; }}
    .pt-card-test {{ border-left: 4px solid {ACCENT_AMBER}; }}
    .pt-lbl {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-bottom: 0.25rem;
    }}
    .pt-val {{
        font-size: 1.38rem;
        font-weight: 750;
        color: {TEXT_PRIMARY};
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }}
    .pt-delta {{
        font-size: 0.82rem;
        color: {TEXT_MUTED};
        margin-top: 0.25rem;
        font-variant-numeric: tabular-nums;
    }}
    .pt-pos {{ color: #34d399; }}
    .pt-neg {{ color: #fb7185; }}
    .pt-warn {{ color: #fcd34d; }}
    div[data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 11px;
        padding: 0.78rem 0.95rem;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {TEXT_MUTED};
        font-size: 0.78rem;
    }}
    div[data-testid="stMetricValue"] {{
        color: {TEXT_PRIMARY};
        font-variant-numeric: tabular-nums;
    }}
    div[data-baseweb="tab-list"] {{
        gap: 0.25rem;
        border-bottom: 1px solid {BORDER};
        margin-bottom: 0.65rem;
    }}
    button[data-baseweb="tab"] {{
        color: {TEXT_MUTED};
        font-weight: 600;
        font-size: 0.87rem;
        padding: 0.55rem 0.9rem;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {ACCENT_CYAN};
    }}
    .pt-section-note {{
        color: {TEXT_MUTED};
        font-size: 0.84rem;
        margin-bottom: 0.6rem;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly dark theme helper & formatters
# ---------------------------------------------------------------------------
def _style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_CARD,
        plot_bgcolor="#0e1627",
        font={"color": TEXT_PRIMARY, "family": "Inter, system-ui, sans-serif", "size": 12},
        height=height,
        margin={"l": 16, "r": 18, "t": 50 if title else 34, "b": 22},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1.0, "xanchor": "right", "font": {"size": 11}},
    )
    if title:
        fig.update_layout(title={"text": title, "x": 0.015, "font": {"size": 14.5, "color": TEXT_PRIMARY}})
    fig.update_xaxes(gridcolor="#1a2538", zerolinecolor="#25344d", showline=False)
    fig.update_yaxes(gridcolor="#1a2538", zerolinecolor="#25344d", showline=False)
    return fig


def _fmt_inr(value: float, decimals: int = 2, signed: bool = False) -> str:
    if signed:
        return f"{'+' if value > 0 else ('-' if value < 0 else '')}₹{abs(value):,.{decimals}f}"
    return f"₹{value:,.{decimals}f}"


def _fmt_pf(value: float | None) -> str:
    return "∞" if value is None else f"{value:.2f}"


def _kpi_card(label: str, value: str, sub: str, tone: str = "neutral") -> str:
    cls = {"pos": "pt-pos", "neg": "pt-neg", "warn": "pt-warn"}.get(tone, "")
    return (
        f'<div class="pt-card">'
        f'<div class="pt-lbl">{label}</div>'
        f'<div class="pt-val {cls}">{value}</div>'
        f'<div class="pt-delta">{sub}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Cached offline data loading & factor ablation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_load(
    csv_path_str: str,
    symbol: str,
    adjust_prices: bool,
    drop_zero_volume: bool,
    train_ratio: float,
    csv_modified_ns: int,  # Invalidate cached data after a file refresh.
):
    return load_and_prepare_dataset(
        csv_path=Path(csv_path_str),
        symbol=symbol,
        allow_download=False,
        adjust_prices=adjust_prices,
        drop_zero_volume=drop_zero_volume,
        train_ratio=train_ratio,
    )


@st.cache_data(show_spinner=False)
def _cached_ablation(
    dev_df: pd.DataFrame,
    weights_tuple: tuple[tuple[str, float], ...],
    buy_threshold: float,
    sell_threshold: float,
    risk_tuple: tuple,
) -> pd.DataFrame:
    d_cfg = DecisionConfig(
        weights=dict(weights_tuple),
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        factor_config=FactorConfig(),
    )
    r_cfg = RiskConfig(
        initial_capital=risk_tuple[0],
        max_risk_per_trade_pct=risk_tuple[1],
        stop_loss_pct=risk_tuple[2],
        use_atr_stop=risk_tuple[3],
        take_profit_pct=risk_tuple[4],
        max_drawdown_pct=risk_tuple[5],
        monthly_profit_target_pct=risk_tuple[6],
        transaction_cost_pct=risk_tuple[7],
        slippage_pct=risk_tuple[8],
    )
    return run_factor_ablation(dev_df, decision_config=d_cfg, risk_config=r_cfg)


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def _build_candlestick_with_trades(df: pd.DataFrame, trades_df: pd.DataFrame, symbol: str, title_suffix: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=f"{symbol} OHLC",
            increasing_line_color=ACCENT_GREEN,
            increasing_fillcolor=ACCENT_GREEN,
            decreasing_line_color=ACCENT_RED,
            decreasing_fillcolor=ACCENT_RED,
        )
    )
    if not trades_df.empty:
        entry_dates = pd.to_datetime(trades_df["entry_date"])
        exit_dates = pd.to_datetime(trades_df["exit_date"])
        fig.add_trace(
            go.Scatter(
                x=entry_dates,
                y=trades_df["entry_price"],
                mode="markers",
                name="Trade Entry (BUY)",
                marker={"symbol": "triangle-up", "size": 12, "color": "#22d3ee", "line": {"width": 1, "color": "#083344"}},
                text=[
                    f"Trade #{r.trade_id} BUY | {r.shares} sh @ ₹{r.entry_price:,.2f} (Score {r.entry_score:+.1f})"
                    for r in trades_df.itertuples()
                ],
                hovertemplate="%{text}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
            )
        )
        exit_colors = [ACCENT_GREEN if p >= 0 else ACCENT_RED for p in trades_df["net_pnl_inr"]]
        fig.add_trace(
            go.Scatter(
                x=exit_dates,
                y=trades_df["exit_price"],
                mode="markers",
                name="Trade Exit",
                marker={"symbol": "triangle-down", "size": 12, "color": exit_colors, "line": {"width": 1, "color": "#0f172a"}},
                text=[
                    f"Trade #{r.trade_id} {r.exit_category} | Net ₹{r.net_pnl_inr:+,.0f} ({r.return_pct:+.2f}%)"
                    for r in trades_df.itertuples()
                ],
                hovertemplate="%{text}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
            )
        )

    _style_fig(fig, height=440, title=f"{symbol} Candlestick with Executed Entries & Exits ({title_suffix})")
    fig.update_layout(xaxis_rangeslider_visible=False, yaxis_title="Price (INR ₹)")
    fig.update_xaxes(
        rangeselector={
            "bgcolor": BG_ELEVATED,
            "activecolor": "#0284c7",
            "font": {"color": TEXT_PRIMARY, "size": 11},
            "buttons": [
                {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                {"count": 3, "label": "3Y", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "ALL"},
            ],
        }
    )
    return fig


def _build_factor_contrib_bar(breakdown: dict, weights: dict[str, float]) -> go.Figure:
    labels = [f"{it['label']} ({weights[it['key']]:.0f}%)" for it in breakdown["factors"]]
    contribs = [0.0 if it["contribution"] is None else it["contribution"] for it in breakdown["factors"]]
    scores = [0.0 if it["score"] is None else it["score"] for it in breakdown["factors"]]
    colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in contribs]
    fig = go.Figure(
        data=[
            go.Bar(
                x=contribs,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{c:+.1f} pts (score {s:+.0f})" for c, s in zip(contribs, scores)],
                textposition="outside",
                hovertemplate="%{y}<br>Weighted contribution: %{x:+.2f} pts<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0, line_color="#475569", line_width=1)
    _style_fig(fig, height=290, title=f"Weighted Factor Contributions — {breakdown['date']}")
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis_title="Points toward composite [-100, +100]")
    return fig


def _build_composite_chart(decisions_df: pd.DataFrame, buy_t: float, sell_t: float) -> go.Figure:
    active = decisions_df.loc[~decisions_df["is_warmup"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=active.index,
            y=active["composite_score"],
            mode="lines",
            name="Aggregate Score",
            line={"color": ACCENT_CYAN, "width": 1.8},
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Score: %{y:+.1f}<extra></extra>",
        )
    )
    fig.add_hline(y=buy_t, line_dash="dash", line_color=ACCENT_GREEN, annotation_text=f"BUY ({buy_t:+.0f})")
    fig.add_hline(y=sell_t, line_dash="dash", line_color=ACCENT_RED, annotation_text=f"SELL ({sell_t:+.0f})")
    fig.add_hline(y=0, line_color="#475569", line_width=1)
    _style_fig(fig, height=300, title="Weighted Aggregate 5-Factor Score (Post Warm-Up)")
    fig.update_layout(yaxis_range=[-105, 105], yaxis_title="Score")
    return fig


def _build_equity_drawdown_chart(equity_df: pd.DataFrame, max_dd_limit: float, title_label: str) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.66, 0.34],
        subplot_titles=(f"{title_label}: Strategy vs Buy-and-Hold (₹)", "Drawdown from Peak (%)"),
    )
    fig.add_trace(
        go.Scatter(x=equity_df.index, y=equity_df["equity"], name="PentaTrade Strategy", line={"color": ACCENT_CYAN, "width": 2.2}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=equity_df.index, y=equity_df["benchmark_equity"], name="Buy & Hold Benchmark", line={"color": "#94a3b8", "width": 1.6, "dash": "dot"}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df.index, y=-equity_df["drawdown_pct"], name="Drawdown %",
            fill="tozeroy", line={"color": ACCENT_RED, "width": 1.4}, fillcolor="rgba(244, 63, 94, 0.18)",
        ),
        row=2, col=1,
    )
    fig.add_shape(type="line", xref="x2 domain", x0=0, x1=1, yref="y2",
                  y0=-max_dd_limit, y1=-max_dd_limit, line_dash="dash", line_color=ACCENT_AMBER)
    fig.add_annotation(xref="x2 domain", x=1, yref="y2", y=-max_dd_limit, showarrow=False,
                       text=f"DD Limit (-{max_dd_limit:.1f}%)", yanchor="bottom")
    _style_fig(fig, height=460)
    fig.update_yaxes(title_text="Equity (₹)", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1)
    return fig


def _build_monthly_pnl_chart(monthly_pnl_df: pd.DataFrame, title: str) -> go.Figure:
    colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in monthly_pnl_df["PnL_INR"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=monthly_pnl_df["Period"],
                y=monthly_pnl_df["PnL_INR"],
                marker_color=colors,
                text=[f"{r:+.1f}%" for r in monthly_pnl_df["ReturnPct"]],
                textposition="outside",
                hovertemplate="Month: %{x}<br>P&L: ₹%{y:+,.0f}<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1)
    _style_fig(fig, height=320, title=title)
    fig.update_layout(yaxis_title="Monthly P&L (INR ₹)", xaxis_tickangle=-45)
    return fig


def _build_win_loss_chart(trades_df: pd.DataFrame) -> go.Figure:
    colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in trades_df["net_pnl_inr"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"#{int(t)}" for t in trades_df["trade_id"]],
                y=trades_df["net_pnl_inr"],
                marker_color=colors,
                hovertemplate="Trade %{x}<br>Net P&L: ₹%{y:+,.2f}<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1)
    _style_fig(fig, height=300, title="Net P&L per Closed Trade (INR ₹)")
    fig.update_layout(yaxis_title="Net P&L (₹)", xaxis_title="Trade #")
    return fig


def _build_ablation_chart(ablation_df: pd.DataFrame) -> go.Figure:
    colors = [ACCENT_CYAN if r == "None" else (ACCENT_GREEN if d >= 0 else ACCENT_RED) for r, d in zip(ablation_df["Removed Factor"], ablation_df["Delta vs Baseline (pp)"])]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ablation_df["Total Return (%)"],
                y=ablation_df["Configuration"],
                orientation="h",
                marker_color=colors,
                text=[f"{r:+.2f}% (Δ {d:+.2f} pp)" if rem != "None" else f"{r:+.2f}% (base)" for r, d, rem in zip(ablation_df["Total Return (%)"], ablation_df["Delta vs Baseline (pp)"], ablation_df["Removed Factor"])],
                textposition="outside",
                hovertemplate="%{y}<br>Return: %{x:+.2f}%<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0, line_color="#475569", line_width=1)
    _style_fig(fig, height=320, title="Factor Ablation — Total Return on Development Split (%)")
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis_title="Total Return (%)")
    return fig


def _build_avg_factor_chart(decisions_df: pd.DataFrame) -> go.Figure:
    active = decisions_df.loc[~decisions_df["is_warmup"]]
    labels = [FACTOR_LABELS[k] for k in FACTOR_KEYS]
    mean_abs = [float(active[CONTRIBUTION_COLUMNS[k]].abs().mean()) for k in FACTOR_KEYS]
    mean_signed = [float(active[CONTRIBUTION_COLUMNS[k]].mean()) for k in FACTOR_KEYS]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Avg |Contribution| (Impact)", x=labels, y=mean_abs, marker_color=ACCENT_CYAN))
    fig.add_trace(go.Bar(name="Avg Signed Contribution (Bias)", x=labels, y=mean_signed, marker_color=[ACCENT_GREEN if v >= 0 else ACCENT_RED for v in mean_signed]))
    _style_fig(fig, height=320, title="Average Factor Impact & Directional Bias (Development Split)")
    fig.update_layout(barmode="group", yaxis_title="Contribution Points")
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls (all functional & wired directly to engine)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### PentaTrade")
    st.caption("Explainable 5-Factor Trading Simulator")
    st.text_input("Instrument", value=f"{DEFAULT_SYMBOL} · {EXCHANGE_LABEL}", disabled=True)

    active_partition = st.radio(
        "Active Inspection Partition",
        options=["Development (70%)", "Final Test (30% — Prior evaluation)"],
        index=0,
        help="Strategy parameters should only be tuned using Development (70%).",
    )

    adjust_prices = st.toggle("Corporate-action adjusted OHLC", value=True)
    drop_zero_volume = st.toggle("Exclude zero-volume placeholders", value=True, disabled=True)

    st.divider()
    with st.expander("5-Factor Weights (Total = 100%)", expanded=False):
        weights_input: dict[str, float] = {}
        for key in FACTOR_KEYS:
            weights_input[key] = float(
                st.slider(FACTOR_LABELS[key], 0, 100, int(DEFAULT_FACTOR_WEIGHTS[key]), 5)
            )
        w_sum = sum(weights_input.values())
        if abs(w_sum - 100.0) < 1e-6:
            st.success(f"Weights sum to {w_sum:.0f}%")
        else:
            st.error(f"Weights sum to {w_sum:.0f}% (must equal 100%)")

    with st.expander("Signal Thresholds", expanded=False):
        buy_threshold = float(st.slider("BUY threshold (>=)", 5, 60, 20, 5))
        sell_threshold = float(st.slider("SELL threshold (<=)", -60, -5, -20, 5))

    with st.expander("Risk Management & Costs", expanded=False):
        initial_capital = float(st.number_input("Starting Capital (₹)", min_value=10000, value=100000, step=10000))
        max_risk_per_trade_pct = float(st.slider("Max Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5))
        stop_loss_pct = float(st.slider("Stop-Loss Ceiling (%)", 1.0, 15.0, 5.0, 0.5))
        use_atr_stop = st.toggle("Use tighter ATR stop (2.0× ATR)", value=True)
        enable_tp = st.toggle("Enable Take-Profit Target", value=True)
        take_profit_pct = float(st.slider("Take-Profit Target (%)", 4.0, 30.0, 12.0, 1.0)) if enable_tp else None
        max_drawdown_pct = float(st.slider("Max Overall Drawdown (%)", 5.0, 40.0, 15.0, 1.0))
        enable_monthly = st.toggle("Enable Monthly Profit Target", value=True)
        monthly_profit_target_pct = (
            float(st.slider("Monthly Profit Target (%)", 2.0, 20.0, 8.0, 1.0)) if enable_monthly else None
        )
        transaction_cost_pct = float(st.number_input("Transaction Fee (% / side)", 0.0, 2.0, 0.10, 0.05, format="%.2f"))
        slippage_pct = float(st.number_input("Slippage (% / side)", 0.0, 2.0, 0.05, 0.05, format="%.2f"))

    st.divider()
    st.warning("Historical simulation only. No live trading or investment advice.")


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="pt-hero">
      <div class="pt-hero-row">
        <div>
          <p class="pt-title">PentaTrade</p>
          <p class="pt-sub">Five Factors. One Informed Decision. · Offline NSE Quantitative Research &amp; Simulation Platform</p>
        </div>
        <span class="pt-pill-sim">Historical Simulation Only</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load Offline Data & Run Both Separate Backtests (Dev & Final Test)
# ---------------------------------------------------------------------------
if not DEFAULT_RAW_CSV.exists():
    st.error(f"Offline dataset not found at `{DEFAULT_RAW_CSV}`.")
    st.stop()

try:
    _, dev_df, test_df, quality_report, split_info = _cached_load(
        str(DEFAULT_RAW_CSV), DEFAULT_SYMBOL, adjust_prices, drop_zero_volume, DEFAULT_SPLIT_RATIO, DEFAULT_RAW_CSV.stat().st_mtime_ns
    )
except Exception as exc:
    st.error(f"Data loading error: {exc}")
    st.stop()

try:
    decision_cfg = DecisionConfig(
        weights=weights_input,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        factor_config=FactorConfig(),
    )
    risk_cfg = RiskConfig(
        initial_capital=initial_capital,
        max_risk_per_trade_pct=max_risk_per_trade_pct,
        stop_loss_pct=stop_loss_pct,
        use_atr_stop=use_atr_stop,
        take_profit_pct=take_profit_pct,
        max_drawdown_pct=max_drawdown_pct,
        monthly_profit_target_pct=monthly_profit_target_pct,
        transaction_cost_pct=transaction_cost_pct,
        slippage_pct=slippage_pct,
    )
    dev_result: BacktestResult = run_backtest(dev_df, decision_config=decision_cfg, risk_config=risk_cfg)
    replay = active_partition.startswith("Final Test")
    defaults = decision_cfg == DecisionConfig() and risk_cfg == RiskConfig() and adjust_prices
    if replay and not defaults:
        st.warning("Final Test uses the original defaults. Restore sidebar defaults or switch to Development.")
    test_result = run_backtest(test_df) if replay and defaults else None
except Exception as exc:
    st.error(f"Invalid configuration — adjust sidebar controls: {exc}")
    st.stop()

is_test_view = test_result is not None
active_df = test_df if is_test_view else dev_df
active_result = test_result if test_result is not None else dev_result
active_label = "Final Test (30%)" if is_test_view else "Development (70%)"
am = active_result.metrics

if is_test_view:
    st.info(
        "Viewing **Final Test (30% — Prior evaluation)** standalone results "
        f"({split_info['test_start']} to {split_info['test_end']}). Do not tune parameters based on this period."
    )

# ---------------------------------------------------------------------------
# 7 Phase 5 Dashboard Tabs
# ---------------------------------------------------------------------------
tabs = st.tabs(
    [
        "1. Overview",
        "2. Decision Analysis",
        "3. Backtest Performance",
        "4. Risk Management",
        "5. Trade History",
        "6. Factor Analysis",
        "7. Reporting",
    ]
)

# ================= TAB 1: OVERVIEW =========================================
with tabs[0]:
    st.markdown(
        f'<div class="pt-section-note">Showing <b>{active_label}</b> · '
        f'{quality_report["symbol"]} ({EXCHANGE_LABEL}) · '
        f'Dataset: {quality_report["start_date"]} to {quality_report["end_date"]} ({quality_report["clean_row_count"]:,} clean sessions, {quality_report["raw_row_count"]:,} raw)</div>',
        unsafe_allow_html=True,
    )

    monthly_hits = [e for e in active_result.events if e["type"] == "MONTHLY_TARGET_REACHED"]
    dd_hits = [e for e in active_result.events if e["type"] == "DRAWDOWN_LIMIT_TRIGGERED"]
    if risk_cfg.monthly_profit_target_pct is None:
        pt_status = "Disabled"
        pt_sub = "No monthly cap active"
        pt_tone = "neutral"
    elif monthly_hits:
        pt_status = f"Hit {len(monthly_hits)}×"
        pt_sub = f"Last: {monthly_hits[-1]['date']} (Target +{risk_cfg.monthly_profit_target_pct:.1f}%)"
        pt_tone = "pos"
    else:
        latest_mret = float(active_result.equity_curve["monthly_return_pct"].iloc[-1])
        pt_status = f"{latest_mret:+.2f}%"
        pt_sub = f"Current month vs +{risk_cfg.monthly_profit_target_pct:.1f}% target"
        pt_tone = "warn"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(_kpi_card("Starting → Ending Capital", _fmt_inr(am["final_equity"], 0), f"From {_fmt_inr(am['initial_capital'], 0)}"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Total Return / Net P&L", f"{am['total_return_pct']:+.2f}%", _fmt_inr(am["net_profit_inr"], 2, signed=True), "pos" if am["total_return_pct"] >= 0 else "neg"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Win Rate", f"{am['win_rate_pct']:.1f}%", f"{am['winning_trades']}W / {am['losing_trades']}L"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Max Drawdown", f"-{am['max_drawdown_pct']:.2f}%", f"Limit -{risk_cfg.max_drawdown_pct:.1f}% · {'BREACHED' if dd_hits else 'Safe'}", "neg" if dd_hits else "neutral"), unsafe_allow_html=True)
    c5.markdown(_kpi_card("Total Trades", f"{am['total_trades']}", f"PF {_fmt_pf(am['profit_factor'])} · Exposure {am['exposure_pct']:.1f}%"), unsafe_allow_html=True)
    c6.markdown(_kpi_card("Monthly Profit Target", pt_status, pt_sub, pt_tone), unsafe_allow_html=True)

    st.write("")
    sc1, sc2 = st.columns(2)
    dm = dev_result.metrics
    with sc1:
        st.markdown(
            f"""<div class="pt-card pt-card-dev">
              <div class="pt-lbl">Development Split ({split_info['dev_pct']:.1f}% · {split_info['dev_rows']:,} sessions)</div>
              <div class="pt-val {'pt-pos' if dm['total_return_pct'] >= 0 else 'pt-neg'}">{dm['total_return_pct']:+.2f}% <span style="font-size:0.9rem;color:{TEXT_MUTED};font-weight:500;">(vs B&amp;H {dm['benchmark_return_pct']:+.2f}%)</span></div>
              <div class="pt-delta">{split_info['dev_start']} → {split_info['dev_end']} · Max DD -{dm['max_drawdown_pct']:.2f}% · {dm['total_trades']} trades · PF {_fmt_pf(dm['profit_factor'])}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with sc2:
        if test_result is None:
            st.info("Select Final Test with default settings to replay the prior evaluation.")
        else:
            tm = test_result.metrics
            st.markdown(
                f"""<div class="pt-card pt-card-test">
                  <div class="pt-lbl">Final Test Split — Prior evaluation ({split_info['test_pct']:.1f}% · {split_info['test_rows']:,} sessions)</div>
                  <div class="pt-val {'pt-pos' if tm['total_return_pct'] >= 0 else 'pt-neg'}">{tm['total_return_pct']:+.2f}% <span style="font-size:0.9rem;color:{TEXT_MUTED};font-weight:500;">(vs B&amp;H {tm['benchmark_return_pct']:+.2f}%)</span></div>
                  <div class="pt-delta">{split_info['test_start']} → {split_info['test_end']} · Max DD -{tm['max_drawdown_pct']:.2f}% · {tm['total_trades']} trades · PF {_fmt_pf(tm['profit_factor'])}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.write("")
    st.plotly_chart(_build_equity_drawdown_chart(active_result.equity_curve, risk_cfg.max_drawdown_pct, active_label), width="stretch", key="ov_equity_dd")

    with st.expander("Dataset Quality Audit (Offline CSV)", expanded=False):
        ri = quality_report["raw_issues"]
        ac = quality_report["actions_taken"]
        fc = quality_report["final_checks"]
        st.dataframe(
            pd.DataFrame(
                [
                    {"Check": "Missing OHLCV values", "Raw": str(ri["total_missing_values"]), "Final": str(fc["total_missing_values"]), "Status": "PASS" if fc["total_missing_values"] == 0 else "WARN"},
                    {"Check": "Duplicate dates", "Raw": str(ri["duplicate_date_count"]), "Final": str(fc["duplicate_date_count"]), "Status": "PASS" if fc["duplicate_date_count"] == 0 else "FAIL"},
                    {"Check": "OHLC consistency", "Raw": str(ri["ohlc_violations"]["total"]), "Final": str(fc["ohlc_violations_total"]), "Status": "PASS" if fc["ohlc_violations_total"] == 0 else "FAIL"},
                    {"Check": "Zero-volume placeholders", "Raw": str(ri["zero_volume_rows"]), "Final": str(fc["zero_volume_rows"]), "Status": "PASS" if fc["zero_volume_rows"] == 0 else "INFO"},
                    {"Check": "Removed zero-volume dates", "Raw": ", ".join(ac["zero_volume_removed_dates"]) or "None", "Final": "Preserved in raw CSV", "Status": "INFO"},
                    {"Check": "Corporate-action policy", "Raw": quality_report["adjustment"]["policy"], "Final": f"Factor {quality_report['adjustment']['min_adj_factor']}–{quality_report['adjustment']['max_adj_factor']}", "Status": "PASS"},
                ]
            ),
            width="stretch",
            hide_index=True,
        )


# ================= TAB 2: DECISION ANALYSIS ================================
with tabs[1]:
    dec_df = active_result.decisions
    sig_counts = dec_df["decision"].value_counts().to_dict()
    warmup_n = int(dec_df["is_warmup"].sum())
    ready_n = int((~dec_df["is_warmup"]).sum())

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Active Signal Sessions", f"{ready_n:,}", f"{warmup_n} warm-up", delta_color="off")
    s2.metric("BUY Signals", f"{sig_counts.get('BUY', 0):,}")
    s3.metric("SELL Signals", f"{sig_counts.get('SELL', 0):,}")
    s4.metric("STAY OUT Signals", f"{sig_counts.get('STAY OUT', 0):,}")

    st.plotly_chart(_build_candlestick_with_trades(active_df, active_result.trades, quality_report["symbol"], active_label), width="stretch", key="dec_candlestick_trades")

    date_options = [d.strftime("%Y-%m-%d") for d in dec_df.index[::-1]]
    selected_date = st.selectbox("Inspect Decision Explanation for Trading Date", options=date_options, index=0)
    bd = summarize_factor_breakdown(dec_df, date=selected_date)
    card_cls = "pt-card-buy" if bd["decision"] == "BUY" else ("pt-card-sell" if bd["decision"] == "SELL" else "pt-card-neutral")
    score_txt = f"{bd['composite_score']:+.2f} / 100" if bd["composite_score"] is not None else "Warm-up (N/A)"
    st.markdown(
        f"""<div class="pt-card {card_cls}">
          <div class="pt-lbl">Session {bd['date']} · {active_label}</div>
          <div class="pt-val">{bd['decision']} · Aggregate Score: {score_txt}</div>
          <div class="pt-delta" style="color:{TEXT_PRIMARY};font-size:0.9rem;margin-top:0.4rem;">{bd['explanation']}</div>
        </div>""",
        unsafe_allow_html=True,
    )

    if not bd["is_warmup"]:
        col_chart, col_tbl = st.columns([1.35, 1])
        with col_chart:
            st.plotly_chart(_build_factor_contrib_bar(bd, decision_cfg.weights), width="stretch", key="dec_factor_contrib")
        with col_tbl:
            st.markdown("##### Factor Breakdown Table")
            bd_rows = [
                {
                    "Factor": it["label"],
                    "Weight": f"{decision_cfg.weights[it['key']]:.0f}%",
                    "Norm Score": f"{it['score']:+.2f}",
                    "Contribution": f"{it['contribution']:+.2f} pts",
                }
                for it in bd["factors"]
            ]
            st.dataframe(pd.DataFrame(bd_rows), width="stretch", hide_index=True)

    st.plotly_chart(_build_composite_chart(dec_df, buy_threshold, sell_threshold), width="stretch", key="dec_composite_series")


# ================= TAB 3: BACKTEST PERFORMANCE =============================
with tabs[2]:
    if test_result is not None:
        st.markdown("#### Separate Results: Development (70%) vs Final Test (30%)")
        st.caption(
            "This test period was evaluated previously. "
            "Final Test runs standalone starting fresh with identical frozen parameters."
        )
        dm, tm = dev_result.metrics, test_result.metrics
        comp_rows = [
            {"Metric": "Date Range", "Development (70%)": f"{split_info['dev_start']} to {split_info['dev_end']}", "Final Test (30%)": f"{split_info['test_start']} to {split_info['test_end']}"},
            {"Metric": "Ending Capital", "Development (70%)": _fmt_inr(dm["final_equity"]), "Final Test (30%)": _fmt_inr(tm["final_equity"])},
            {"Metric": "Net Profit / Loss", "Development (70%)": _fmt_inr(dm["net_profit_inr"], signed=True), "Final Test (30%)": _fmt_inr(tm["net_profit_inr"], signed=True)},
            {"Metric": "Total Return", "Development (70%)": f"{dm['total_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['total_return_pct']:+.2f}%"},
            {"Metric": "Buy-and-Hold Return", "Development (70%)": f"{dm['benchmark_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['benchmark_return_pct']:+.2f}%"},
            {"Metric": "Excess Return vs B&H", "Development (70%)": f"{dm['excess_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['excess_return_pct']:+.2f}%"},
            {"Metric": "CAGR / Volatility", "Development (70%)": f"{dm['cagr_pct']:+.2f}% / {dm['annualized_volatility_pct']:.2f}%", "Final Test (30%)": f"{tm['cagr_pct']:+.2f}% / {tm['annualized_volatility_pct']:.2f}%"},
            {"Metric": "Max Drawdown", "Development (70%)": f"-{dm['max_drawdown_pct']:.2f}%", "Final Test (30%)": f"-{tm['max_drawdown_pct']:.2f}%"},
            {"Metric": "Sharpe / Sortino (Rf=6%)", "Development (70%)": f"{dm['sharpe_ratio']:.2f} / {dm['sortino_ratio']:.2f}", "Final Test (30%)": f"{tm['sharpe_ratio']:.2f} / {tm['sortino_ratio']:.2f}"},
            {"Metric": "Win Rate (Trades)", "Development (70%)": f"{dm['win_rate_pct']:.1f}% ({dm['total_trades']})", "Final Test (30%)": f"{tm['win_rate_pct']:.1f}% ({tm['total_trades']})"},
            {"Metric": "Profit Factor", "Development (70%)": _fmt_pf(dm["profit_factor"]), "Final Test (30%)": _fmt_pf(tm["profit_factor"])},
            {"Metric": "Transaction Costs", "Development (70%)": _fmt_inr(dm["total_transaction_costs_inr"]), "Final Test (30%)": _fmt_inr(tm["total_transaction_costs_inr"])},
            {"Metric": "Slippage Estimate", "Development (70%)": _fmt_inr(dm["total_slippage_inr"]), "Final Test (30%)": _fmt_inr(tm["total_slippage_inr"])},
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    eq1, eq2 = st.columns(2)
    with eq1:
        st.plotly_chart(_build_equity_drawdown_chart(dev_result.equity_curve, risk_cfg.max_drawdown_pct, "Development (70%)"), width="stretch", key="bt_dev_equity_dd")
    if test_result is not None:
        with eq2:
            st.plotly_chart(_build_equity_drawdown_chart(test_result.equity_curve, risk_cfg.max_drawdown_pct, "Final Test (30%)"), width="stretch", key="bt_test_equity_dd")

    st.markdown(f"#### Monthly Profit & Loss — {active_label}")
    mpnl = compute_monthly_pnl_table(active_result.equity_curve["equity"], risk_cfg.initial_capital)
    if not mpnl.empty:
        st.plotly_chart(_build_monthly_pnl_chart(mpnl, f"Monthly P&L in INR ({active_label})"), width="stretch", key="bt_monthly_pnl")
        with st.expander("View Monthly P&L Table", expanded=False):
            st.dataframe(mpnl, width="stretch", hide_index=True)

    st.markdown(f"#### Winning & Losing Trades — {active_label}")
    if not active_result.trades.empty:
        w1, w2 = st.columns([1.4, 1])
        with w1:
            st.plotly_chart(_build_win_loss_chart(active_result.trades), width="stretch", key="bt_win_loss")
        with w2:
            st.metric("Winning Trades", f"{am['winning_trades']}", f"Avg {_fmt_inr(am['avg_win_inr'], signed=True)}", delta_color="off")
            st.metric("Losing Trades", f"{am['losing_trades']}", f"Avg {_fmt_inr(am['avg_loss_inr'], signed=True)}", delta_color="off")
            st.metric("Expectancy / Trade", _fmt_inr(am["expectancy_inr"], signed=True), f"Avg hold {am['avg_holding_sessions']:.1f} sessions", delta_color="off")
    else:
        st.caption("No closed trades in this partition.")


# ================= TAB 4: RISK MANAGEMENT ==================================
with tabs[3]:
    st.markdown(f"#### Risk Controls & Simulated Compliance — {active_label}")
    worst_loss = min(0.0, float(active_result.trades["net_pnl_inr"].min())) if not active_result.trades.empty else 0.0
    max_risk_inr = risk_cfg.initial_capital * (risk_cfg.max_risk_per_trade_pct / 100.0)
    avg_shares = float(active_result.trades["shares"].mean()) if not active_result.trades.empty else 0.0
    max_shares = int(active_result.trades["shares"].max()) if not active_result.trades.empty else 0

    rk1, rk2, rk3, rk4 = st.columns(4)
    rk1.metric("Risk Budget / Trade", f"{risk_cfg.max_risk_per_trade_pct:.1f}%", f"{_fmt_inr(max_risk_inr, 0)} on initial capital", delta_color="off")
    rk2.metric("Stop-Loss Policy", f"-{risk_cfg.stop_loss_pct:.1f}%", "Tighter of fixed / 2× ATR" if risk_cfg.use_atr_stop else "Fixed % only", delta_color="off")
    rk3.metric("Position Sizing", f"Avg {avg_shares:.0f} sh", f"Max {max_shares} sh · Cap {risk_cfg.max_position_pct:.0f}%", delta_color="off")
    rk4.metric("Worst Realized Trade", _fmt_inr(worst_loss, signed=True), f"DD limit -{risk_cfg.max_drawdown_pct:.1f}%", delta_color="off")

    st.write("")
    p1, p2 = st.columns(2)
    with p1:
        dd_ratio = min(am["max_drawdown_pct"] / max(risk_cfg.max_drawdown_pct, 1e-6), 1.0)
        st.markdown(f"**Max Drawdown Utilization:** `-{am['max_drawdown_pct']:.2f}%` of `-{risk_cfg.max_drawdown_pct:.1f}%` limit")
        st.progress(dd_ratio)
        if dd_hits:
            st.error("Drawdown circuit breaker triggered during this period.")
        else:
            st.success(f"Headroom remaining: {risk_cfg.max_drawdown_pct - am['max_drawdown_pct']:.2f}% before circuit breaker.")

    with p2:
        if risk_cfg.monthly_profit_target_pct is not None:
            latest_mret = float(active_result.equity_curve["monthly_return_pct"].iloc[-1])
            m_progress = min(max(latest_mret / risk_cfg.monthly_profit_target_pct, 0.0), 1.0)
            st.markdown(f"**Latest Month Profit Target Progress:** `{latest_mret:+.2f}%` vs `+{risk_cfg.monthly_profit_target_pct:.1f}%`")
            st.progress(m_progress)
            m_hits = sum(1 for e in active_result.events if e["type"] == "MONTHLY_TARGET_REACHED")
            st.caption(f"Monthly target reached in **{m_hits}** month(s) during {active_label}.")
        else:
            st.markdown("**Monthly Profit Target:** Disabled")

    st.write("")
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("##### Position Sizing Constraint Breakdown")
        if not active_result.trades.empty:
            cs_df = active_result.trades["size_constraint"].value_counts().reset_index()
            cs_df.columns = ["Binding Constraint", "Trades"]
            st.dataframe(cs_df, width="stretch", hide_index=True)
        else:
            st.caption("No executed trades.")

    with c_b:
        st.markdown("##### Risk-Limit Events & Violations")
        if active_result.events:
            st.dataframe(pd.DataFrame(active_result.events), width="stretch", hide_index=True)
        else:
            st.success("No drawdown violations, blocked entries, or target pauses occurred.")

    st.caption("Opening gaps can exceed planned trade losses. Drawdown exits occur at the next open.")


# ================= TAB 5: TRADE HISTORY ====================================
with tabs[4]:
    st.markdown(f"#### Executed Trade History — {active_label}")
    if active_result.trades.empty:
        st.info("No closed trades executed under the current settings and partition.")
    else:
        t_df = active_result.trades.copy()
        exit_filter = st.multiselect(
            "Filter by Exit Category",
            options=sorted(t_df["exit_category"].unique().tolist()),
            default=sorted(t_df["exit_category"].unique().tolist()),
        )
        filtered = t_df.loc[t_df["exit_category"].isin(exit_filter)]
        show_cols = [
            "trade_id", "entry_date", "exit_date", "entry_price", "exit_price",
            "shares", "net_pnl_inr", "return_pct", "total_fees_inr",
            "exit_category", "entry_reason", "exit_reason",
        ]
        st.dataframe(filtered[show_cols].round(2), width="stretch", hide_index=True)
        st.download_button(
            label=f"Download {active_label} Trade History (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name=f"pentatrade_trades_{'test' if is_test_view else 'dev'}_{DEFAULT_SYMBOL.replace('.', '_')}.csv",
            mime="text/csv",
        )


# ================= TAB 6: FACTOR ANALYSIS ==================================
with tabs[5]:
    st.markdown("#### Five-Factor Contribution & Ablation Analysis (Development Split Only)")
    st.caption(
        "Ablation runs exclusively on Development (70%) so factor evaluation never peeks at the Final Test set. "
        "Removing a factor sets its weight to 0% and proportionally redistributes the remaining four weights to 100%."
    )
    st.plotly_chart(_build_avg_factor_chart(dev_result.decisions), width="stretch", key="fa_avg_contrib")

    risk_tuple = (
        risk_cfg.initial_capital,
        risk_cfg.max_risk_per_trade_pct,
        risk_cfg.stop_loss_pct,
        risk_cfg.use_atr_stop,
        risk_cfg.take_profit_pct,
        risk_cfg.max_drawdown_pct,
        risk_cfg.monthly_profit_target_pct,
        risk_cfg.transaction_cost_pct,
        risk_cfg.slippage_pct,
    )
    weights_tuple = tuple((k, float(decision_cfg.weights[k])) for k in FACTOR_KEYS)
    ablation_df = _cached_ablation(dev_df, weights_tuple, buy_threshold, sell_threshold, risk_tuple)

    st.plotly_chart(_build_ablation_chart(ablation_df), width="stretch", key="fa_ablation")
    st.dataframe(ablation_df, width="stretch", hide_index=True)


# ================= TAB 7: REPORTING ========================================
with tabs[6]:
    st.markdown("#### Downloadable Backtest Report")
    if test_result is None:
        st.info("The combined report is available in Final Test with default settings.")
    if test_result is not None:
        st.caption(
            "Generated live from current configuration, Development results, standalone Final Test results, "
            "and Development factor ablation. Includes methodology, assumptions, and limitations."
        )

        md_report = build_markdown_report(quality_report, split_info, dev_result, test_result, ablation_df)
        html_report = build_html_report(quality_report, split_info, dev_result, test_result, ablation_df)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="Download Full Report (Markdown .md)",
                data=md_report.encode("utf-8"),
                file_name="PentaTrade_Backtest_Report.md",
                mime="text/markdown",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="Download Printable Report (HTML .html)",
                data=html_report.encode("utf-8"),
                file_name="PentaTrade_Backtest_Report.html",
                mime="text/html",
                width="stretch",
            )

        with st.expander("Preview Report Content", expanded=True):
            st.markdown(md_report)

st.divider()
st.caption(
    "PentaTrade — Historical Simulation Only · Offline NSE Dataset (RELIANCE.NS) · "
    "No Real-Money Trading or Paid APIs"
)
