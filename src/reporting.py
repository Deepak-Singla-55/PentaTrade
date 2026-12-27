"""Factor ablation analysis, monthly P&L tables, and downloadable backtest reports."""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any

import pandas as pd

from src.backtester import BacktestResult, run_backtest
from src.decision_engine import DecisionConfig
from src.factors import FACTOR_KEYS, FACTOR_LABELS
from src.risk_manager import RiskConfig


def compute_monthly_pnl_table(
    equity_series: pd.Series, initial_capital: float
) -> pd.DataFrame:
    """Compute calendar-month P&L in INR and percentage return from daily equity."""
    if equity_series.empty:
        return pd.DataFrame(
            columns=["Period", "Year", "Month", "StartEquity", "EndEquity", "PnL_INR", "ReturnPct"]
        )

    month_end = equity_series.resample("ME").last().dropna()
    rows: list[dict[str, Any]] = []
    prev_equity = float(initial_capital)
    for dt, end_val in zip(pd.DatetimeIndex(month_end.index), month_end.to_numpy()):
        end_eq = float(end_val)
        pnl_inr = end_eq - prev_equity
        ret_pct = ((end_eq / prev_equity) - 1.0) * 100.0 if prev_equity > 0 else 0.0
        rows.append(
            {
                "Period": dt.strftime("%Y-%m"),
                "Year": int(dt.year),
                "Month": dt.strftime("%b"),
                "StartEquity": round(prev_equity, 2),
                "EndEquity": round(end_eq, 2),
                "PnL_INR": round(pnl_inr, 2),
                "ReturnPct": round(ret_pct, 2),
            }
        )
        prev_equity = end_eq

    return pd.DataFrame(rows)


def _redistribute_weights_without(
    base_weights: dict[str, float], drop_key: str
) -> dict[str, float]:
    """Set ``drop_key`` weight to 0 and proportionally re-normalize remaining factors to 100%."""
    remaining_keys = [k for k in FACTOR_KEYS if k != drop_key]
    remaining_sum = sum(base_weights[k] for k in remaining_keys)

    new_weights: dict[str, float] = {}
    if remaining_sum <= 1e-9:
        share = 100.0 / len(remaining_keys)
        for k in FACTOR_KEYS:
            new_weights[k] = 0.0 if k == drop_key else share
    else:
        for k in FACTOR_KEYS:
            if k == drop_key:
                new_weights[k] = 0.0
            else:
                new_weights[k] = (base_weights[k] / remaining_sum) * 100.0

    # Correct floating-point drift on the largest remaining weight
    drift = 100.0 - sum(new_weights.values())
    largest_key = max(remaining_keys, key=lambda k: new_weights[k])
    new_weights[largest_key] += drift
    return new_weights


def run_factor_ablation(
    df: pd.DataFrame,
    decision_config: DecisionConfig,
    risk_config: RiskConfig,
) -> pd.DataFrame:
    """Measure leave-one-out impact of removing each of the 5 factors.

    For each factor, its weight is set to 0% and the remaining four factors are
    proportionally re-normalized to total 100%. All other thresholds, risk
    controls, execution rules, and fees are kept identical.
    """
    base_weights = decision_config.validate()
    baseline_res = run_backtest(df, decision_config=decision_config, risk_config=risk_config)
    bm = baseline_res.metrics

    rows: list[dict[str, Any]] = [
        {
            "Configuration": "All 5 Factors (Baseline)",
            "Removed Factor": "None",
            "Total Return (%)": bm["total_return_pct"],
            "Net P&L (INR)": bm["net_profit_inr"],
            "Delta vs Baseline (pp)": 0.0,
            "Max Drawdown (%)": bm["max_drawdown_pct"],
            "Sharpe": bm["sharpe_ratio"],
            "Profit Factor": bm["profit_factor"],
            "Win Rate (%)": bm["win_rate_pct"],
            "Total Trades": bm["total_trades"],
            "Total Fees (INR)": bm["total_transaction_costs_inr"],
        }
    ]

    for key in FACTOR_KEYS:
        ablated_weights = _redistribute_weights_without(base_weights, key)
        ablated_cfg = DecisionConfig(
            weights=ablated_weights,
            buy_threshold=decision_config.buy_threshold,
            sell_threshold=decision_config.sell_threshold,
            factor_config=decision_config.factor_config,
        )
        res = run_backtest(df, decision_config=ablated_cfg, risk_config=risk_config)
        m = res.metrics
        rows.append(
            {
                "Configuration": f"Without {FACTOR_LABELS[key]}",
                "Removed Factor": FACTOR_LABELS[key],
                "Total Return (%)": m["total_return_pct"],
                "Net P&L (INR)": m["net_profit_inr"],
                "Delta vs Baseline (pp)": round(100 * (res.equity_curve["equity"].iloc[-1] - baseline_res.equity_curve["equity"].iloc[-1]) / risk_config.initial_capital, 2),
                "Max Drawdown (%)": m["max_drawdown_pct"],
                "Sharpe": m["sharpe_ratio"],
                "Profit Factor": m["profit_factor"],
                "Win Rate (%)": m["win_rate_pct"],
                "Total Trades": m["total_trades"],
                "Total Fees (INR)": m["total_transaction_costs_inr"],
            }
        )

    return pd.DataFrame(rows)


def _fmt_pf(value: float | None) -> str:
    return "∞" if value is None else f"{value:.2f}"


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Simple dependency-free Markdown table renderer (no tabulate required)."""
    if df.empty:
        return "_No records._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body_lines = [
        "| " + " | ".join(str(v) if pd.notna(v) else "—" for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *body_lines])


def build_markdown_report(
    quality_report: dict[str, Any],
    split_info: dict[str, Any],
    dev_result: BacktestResult,
    test_result: BacktestResult,
    ablation_df: pd.DataFrame,
) -> str:
    """Generate a complete, auditable Markdown backtest report."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    d_cfg = dev_result.decision_config
    r_cfg = dev_result.risk_config
    dm = dev_result.metrics
    tm = test_result.metrics

    weights_rows = [
        {"Factor": FACTOR_LABELS[k], "Weight (%)": f"{d_cfg.weights[k]:.1f}%"}
        for k in FACTOR_KEYS
    ]

    comparison_df = pd.DataFrame(
        [
            {"Metric": "Date Range", "Development (70%)": f"{split_info['dev_start']} to {split_info['dev_end']}", "Final Test (30%)": f"{split_info['test_start']} to {split_info['test_end']}"},
            {"Metric": "Sessions Evaluated", "Development (70%)": dm["sessions_evaluated"], "Final Test (30%)": tm["sessions_evaluated"]},
            {"Metric": "Starting Capital (INR)", "Development (70%)": f"₹{dm['initial_capital']:,.2f}", "Final Test (30%)": f"₹{tm['initial_capital']:,.2f}"},
            {"Metric": "Ending Capital (INR)", "Development (70%)": f"₹{dm['final_equity']:,.2f}", "Final Test (30%)": f"₹{tm['final_equity']:,.2f}"},
            {"Metric": "Net Profit / Loss (INR)", "Development (70%)": f"₹{dm['net_profit_inr']:+,.2f}", "Final Test (30%)": f"₹{tm['net_profit_inr']:+,.2f}"},
            {"Metric": "Total Return (%)", "Development (70%)": f"{dm['total_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['total_return_pct']:+.2f}%"},
            {"Metric": "Buy-and-Hold Return (%)", "Development (70%)": f"{dm['benchmark_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['benchmark_return_pct']:+.2f}%"},
            {"Metric": "Excess Return vs Benchmark", "Development (70%)": f"{dm['excess_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['excess_return_pct']:+.2f}%"},
            {"Metric": "CAGR (%)", "Development (70%)": f"{dm['cagr_pct']:+.2f}%", "Final Test (30%)": f"{tm['cagr_pct']:+.2f}%"},
            {"Metric": "Max Drawdown (%)", "Development (70%)": f"-{dm['max_drawdown_pct']:.2f}%", "Final Test (30%)": f"-{tm['max_drawdown_pct']:.2f}%"},
            {"Metric": "Annualized Volatility (%)", "Development (70%)": f"{dm['annualized_volatility_pct']:.2f}%", "Final Test (30%)": f"{tm['annualized_volatility_pct']:.2f}%"},
            {"Metric": "Sharpe Ratio (Rf=6.0%)", "Development (70%)": f"{dm['sharpe_ratio']:.2f}", "Final Test (30%)": f"{tm['sharpe_ratio']:.2f}"},
            {"Metric": "Sortino Ratio", "Development (70%)": f"{dm['sortino_ratio']:.2f}", "Final Test (30%)": f"{tm['sortino_ratio']:.2f}"},
            {"Metric": "Closed Trades", "Development (70%)": dm["total_trades"], "Final Test (30%)": tm["total_trades"]},
            {"Metric": "Win Rate (%)", "Development (70%)": f"{dm['win_rate_pct']:.1f}%", "Final Test (30%)": f"{tm['win_rate_pct']:.1f}%"},
            {"Metric": "Profit Factor", "Development (70%)": _fmt_pf(dm["profit_factor"]), "Final Test (30%)": _fmt_pf(tm["profit_factor"])},
            {"Metric": "Transaction Costs (INR)", "Development (70%)": f"₹{dm['total_transaction_costs_inr']:,.2f}", "Final Test (30%)": f"₹{tm['total_transaction_costs_inr']:,.2f}"},
            {"Metric": "Slippage Estimate (INR)", "Development (70%)": f"₹{dm['total_slippage_inr']:,.2f}", "Final Test (30%)": f"₹{tm['total_slippage_inr']:,.2f}"},
            {"Metric": "Market Exposure (%)", "Development (70%)": f"{dm['exposure_pct']:.1f}%", "Final Test (30%)": f"{tm['exposure_pct']:.1f}%"},
        ]
    )

    sections = [
        "# PentaTrade — Backtest & Explainability Report",
        "",
        f"> **Generated:** {generated_at}  ",
        "> **Disclaimer:** **Historical simulation only.** No real-money trading, live brokerage execution, or investment advice.",
        "",
        "## 1. Dataset & Chronological Split",
        "",
        f"- **Instrument:** `{quality_report['symbol']}` ({quality_report['exchange']})",
        f"- **Source:** Offline local CSV (`data/RELIANCE_NS_raw.csv`, originally downloaded via `yfinance` with `auto_adjust=False`)",
        f"- **Date Range:** `{quality_report['start_date']}` to `{quality_report['end_date']}` ({quality_report['calendar_span_years']} years)",
        f"- **Raw / Clean Sessions:** `{quality_report['raw_row_count']:,}` raw rows / `{quality_report['clean_row_count']:,}` active sessions",
        f"- **Zero-Volume Bars Removed:** `{quality_report['actions_taken']['zero_volume_rows_removed']}` ({', '.join(quality_report['actions_taken']['zero_volume_removed_dates']) or 'None'})",
        f"- **Corporate-Action Policy:** `{quality_report['adjustment']['policy']}` (factor range `{quality_report['adjustment']['min_adj_factor']}` to `{quality_report['adjustment']['max_adj_factor']}`)",
        f"- **Development Split (70%):** `{split_info['dev_start']}` to `{split_info['dev_end']}` (`{split_info['dev_rows']:,}` sessions)",
        f"- **Final Test Split (30%, previously evaluated):** `{split_info['test_start']}` to `{split_info['test_end']}` (`{split_info['test_rows']:,}` sessions)",
        "",
        "## 2. Methodology & Risk Configuration",
        "",
        "- **Five Causal Factors (Normalized to `[-100, +100]`):** Moving Averages (Trend), RSI (Momentum), MACD (Trend Strength), ATR (Volatility Regime), Volume-Weighted Trend Consistency (Custom).",
        f"- **Decision Thresholds:** `BUY >= {d_cfg.buy_threshold:+.1f}`, `SELL <= {d_cfg.sell_threshold:+.1f}`, else `STAY OUT`.",
        f"- **Starting Capital:** ₹{r_cfg.initial_capital:,.2f} (long-only, no leverage).",
        "- **Execution Rule:** Next-session open (`t` close signal → `t+1` open fill) with conservative stop-loss-before-take-profit intraday checking.",
        f"- **Risk Controls:** Max risk/trade `{r_cfg.max_risk_per_trade_pct:.1f}%`, stop-loss ceiling `-{r_cfg.stop_loss_pct:.1f}%` ({f'tighter of fixed/{r_cfg.atr_stop_multiplier:g}x ATR' if r_cfg.use_atr_stop else 'fixed only'}), take-profit `{f'+{r_cfg.take_profit_pct:.1f}%' if r_cfg.take_profit_pct is not None else 'disabled'}`, max overall drawdown `{r_cfg.max_drawdown_pct:.1f}%`, monthly profit target `{f'+{r_cfg.monthly_profit_target_pct:.1f}%' if r_cfg.monthly_profit_target_pct is not None else 'disabled'}`.",
        f"- **Costs:** Transaction fee `{r_cfg.transaction_cost_pct:.2f}%` per side, slippage `{r_cfg.slippage_pct:.2f}%` per side.",
        "",
        "### Factor Weights",
        "",
        _df_to_markdown(pd.DataFrame(weights_rows)),
        "",
        "## 3. Separate Performance Results: Development vs Final Test",
        "",
        "Each split starts with fresh capital and its own warm-up. Final Test was previously viewed. Treat this as a replay.",
        "",
        _df_to_markdown(comparison_df),
        "",
        "## 4. Factor Ablation Analysis (Development Split Only)",
        "",
        "_Each row removes one factor (weight = 0%) and proportionally redistributes the remaining four weights to sum to 100%. A zero remaining total uses equal weights. Deltas use unrounded returns in percentage points. ATR stops stay active when the ATR score is removed if enabled._",
        "",
        _df_to_markdown(ablation_df),
        "",
        "## 5. Portfolio Risk Guard Events",
        "",
        "### Development Split Events",
        _df_to_markdown(pd.DataFrame(dev_result.events)) if dev_result.events else "_No risk-guard violations or pauses triggered._",
        "",
        "### Final Test Split Events",
        _df_to_markdown(pd.DataFrame(test_result.events)) if test_result.events else "_No risk-guard violations or pauses triggered._",
        "",
        "## 6. Assumptions & Limitations",
        "",
        "- **Historical simulation only:** Past simulated performance does not guarantee future returns.",
        "- **Daily OHLCV resolution:** Intraday tick order is unknown; when an open between levels is followed by touches of both levels, stop-loss is executed conservatively first.",
        "- **Single-instrument scope:** Currently evaluated on `RELIANCE.NS`; multi-stock portfolio diversification is not modeled.",
        "- **Standalone Final Test warm-up:** Running the Final Test partition standalone uses its initial 49 sessions for indicator warm-up before trading begins.",
        "- **Transaction cost approximation:** Flat percentage fee and slippage approximate Indian equity delivery charges without modeling variable SEBI/exchange slab caps, taxes on capital gains, or market impact on large orders.",
        "- **Data vendor caveat:** Yahoo Finance (`yfinance`) occasionally contains zero-volume placeholder bars (detected and excluded by default while preserved in the raw CSV).",
    ]
    sections += [
        "- Both portfolios liquidate at the final close with sell costs. Opening gaps precede intraday range checks and can exceed planned losses.",
        "- Gross trade P&L already includes slippage. Fees are deducted once. Exposure counts closing holdings.",
        "- The benchmark deploys all affordable cash. Strategy risk limits can reduce exposure.",
        "## 7. Monthly profit and target checks",
        "Target hits use daily closing equity, even if the gain later reverses. Partial months and warm-up are included.",
    ]
    for label, result in (("Development", dev_result), ("Final Test", test_result)):
        monthly = compute_monthly_pnl_table(result.equity_curve["equity"], result.risk_config.initial_capital)
        hits = {e["date"][:7] for e in result.events if e["type"] == "MONTHLY_TARGET_REACHED"}
        target = result.risk_config.monthly_profit_target_pct
        monthly["Target hit"] = monthly["Period"].isin(hits) if target is not None else "Disabled"
        summary = f"Monthly target reached in {len(hits)} of {len(monthly)} months." if target is not None else "Monthly target disabled."
        if not result.trades.empty:
            pnl = result.trades["net_pnl_inr"]
            before = result.risk_config.initial_capital + pnl.cumsum().shift(fill_value=0)
            losses = -100 * pnl / before
            over = int((losses > result.risk_config.max_risk_per_trade_pct + 1e-9).sum())
            summary += f" Worst trade loss {max(0, losses.max()):.3f}% of entry equity. Trades exceeding planned risk {over}."
        sections.extend(["", f"### {label}", "", summary, "", _df_to_markdown(monthly)])
    return "\n".join(sections) + "\n"


def build_html_report(
    quality_report: dict[str, Any],
    split_info: dict[str, Any],
    dev_result: BacktestResult,
    test_result: BacktestResult,
    ablation_df: pd.DataFrame,
) -> str:
    """Generate a self-contained dark-themed HTML report suitable for viewing or printing."""
    md_text = build_markdown_report(
        quality_report=quality_report,
        split_info=split_info,
        dev_result=dev_result,
        test_result=test_result,
        ablation_df=ablation_df,
    )

    dm = dev_result.metrics
    tm = test_result.metrics
    r_cfg = dev_result.risk_config

    def _html_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "<p class='muted'>No records.</p>"
        ths = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
        trs = []
        for row in df.itertuples(index=False, name=None):
            tds = "".join(f"<td>{escape('—' if pd.isna(v) else str(v))}</td>" for v in row)
            trs.append(f"<tr>{tds}</tr>")
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    comp_df = pd.DataFrame(
        [
            {"Metric": "Date Range", "Development (70%)": f"{split_info['dev_start']} to {split_info['dev_end']}", "Final Test (30%)": f"{split_info['test_start']} to {split_info['test_end']}"},
            {"Metric": "Ending Capital", "Development (70%)": f"₹{dm['final_equity']:,.2f}", "Final Test (30%)": f"₹{tm['final_equity']:,.2f}"},
            {"Metric": "Net Profit / Loss", "Development (70%)": f"₹{dm['net_profit_inr']:+,.2f}", "Final Test (30%)": f"₹{tm['net_profit_inr']:+,.2f}"},
            {"Metric": "Total Return", "Development (70%)": f"{dm['total_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['total_return_pct']:+.2f}%"},
            {"Metric": "Buy & Hold Benchmark", "Development (70%)": f"{dm['benchmark_return_pct']:+.2f}%", "Final Test (30%)": f"{tm['benchmark_return_pct']:+.2f}%"},
            {"Metric": "Max Drawdown", "Development (70%)": f"-{dm['max_drawdown_pct']:.2f}%", "Final Test (30%)": f"-{tm['max_drawdown_pct']:.2f}%"},
            {"Metric": "Sharpe / Sortino", "Development (70%)": f"{dm['sharpe_ratio']:.2f} / {dm['sortino_ratio']:.2f}", "Final Test (30%)": f"{tm['sharpe_ratio']:.2f} / {tm['sortino_ratio']:.2f}"},
            {"Metric": "Win Rate / Trades", "Development (70%)": f"{dm['win_rate_pct']:.1f}% ({dm['total_trades']})", "Final Test (30%)": f"{tm['win_rate_pct']:.1f}% ({tm['total_trades']})"},
            {"Metric": "Profit Factor", "Development (70%)": _fmt_pf(dm["profit_factor"]), "Final Test (30%)": _fmt_pf(tm["profit_factor"])},
            {"Metric": "Transaction Costs", "Development (70%)": f"₹{dm['total_transaction_costs_inr']:,.2f}", "Final Test (30%)": f"₹{tm['total_transaction_costs_inr']:,.2f}"},
        ]
    )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PentaTrade Backtest Report — {escape(quality_report['symbol'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0a0f1c; color:#f1f5f9; margin:0; padding:32px; line-height:1.5; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .header {{ background:#111827; border:1px solid #1e293b; border-radius:12px; padding:24px 28px; margin-bottom:24px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  .badge {{ background:rgba(245,158,11,0.16); color:#fcd34d; border:1px solid #f59e0b; padding:6px 12px; border-radius:999px; font-size:12px; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; }}
  h1 {{ margin:0; font-size:26px; }}
  h2 {{ color:#38bdf8; font-size:18px; margin-top:28px; border-bottom:1px solid #1e293b; padding-bottom:6px; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }}
  .card .lbl {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:0.04em; }}
  .card .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#111827; border:1px solid #1e293b; border-radius:8px; overflow:hidden; font-size:13px; margin:12px 0; }}
  th, td {{ padding:9px 12px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ background:#162032; color:#cbd5e1; font-weight:600; }}
  pre {{ background:#111827; border:1px solid #1e293b; padding:14px; border-radius:8px; white-space:pre-wrap; font-size:12px; color:#cbd5e1; }}
  @media print {{ body {{ background:#fff; color:#0f172a; }} .header,.card,table,pre {{ background:#fff; color:#0f172a; border-color:#cbd5e1; }} th {{ background:#f1f5f9; color:#0f172a; }} h2 {{ color:#0369a1; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>PentaTrade Backtest Report</h1>
      <div class="muted">{escape(quality_report['symbol'])} ({escape(quality_report['exchange'])}) · {escape(quality_report['start_date'])} to {escape(quality_report['end_date'])} · Generated {escape(generated)}</div>
    </div>
    <span class="badge">Historical Simulation Only</span>
  </div>

  <div class="grid">
    <div class="card"><div class="lbl">Dev Return (70%)</div><div class="val">{dm['total_return_pct']:+.2f}%</div><div class="muted">₹{dm['initial_capital']:,.0f} → ₹{dm['final_equity']:,.0f}</div></div>
    <div class="card"><div class="lbl">Final Test Return (30%)</div><div class="val">{tm['total_return_pct']:+.2f}%</div><div class="muted">₹{tm['initial_capital']:,.0f} → ₹{tm['final_equity']:,.0f}</div></div>
    <div class="card"><div class="lbl">Max Drawdown (Dev / Test)</div><div class="val">-{dm['max_drawdown_pct']:.2f}% / -{tm['max_drawdown_pct']:.2f}%</div><div class="muted">Limit -{r_cfg.max_drawdown_pct:.1f}%</div></div>
    <div class="card"><div class="lbl">Profit Factor (Dev / Test)</div><div class="val">{_fmt_pf(dm['profit_factor'])} / {_fmt_pf(tm['profit_factor'])}</div><div class="muted">{dm['total_trades']} / {tm['total_trades']} closed trades</div></div>
  </div>

  <h2>Development vs Final Test Comparison</h2>
  {_html_table(comp_df)}

  <h2>Factor Ablation Analysis (Development Split Only)</h2>
  {_html_table(ablation_df)}

  <h2>Full Report Narrative, Methodology & Limitations</h2>
  <pre>{escape(md_text)}</pre>
</div>
</body>
</html>
"""
