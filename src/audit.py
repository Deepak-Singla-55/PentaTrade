"""Regenerate the fixed historical replay and reconcile fills against daily marks."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtester import BacktestResult, run_backtest
from src.data_loader import DEFAULT_RAW_CSV, load_and_prepare_dataset
from src.metrics import compute_performance_metrics
from src.reporting import build_html_report, build_markdown_report, run_factor_ablation


def reconcile(result: BacktestResult) -> None:
    """Rebuild holdings and cash flows without using the execution loop."""
    cfg = result.risk_config
    bars = result.decisions
    fee, slip = cfg.transaction_cost_pct / 100, cfg.slippage_pct / 100
    flows = pd.Series(0.0, index=bars.index)
    orders = pd.Series(0, index=bars.index)
    for t in result.trades.to_dict("records"):
        start, end = str(t["entry_date"]), str(t["exit_date"])
        qty = t["shares"]
        buy = bars["Open"].loc[start] * (1 + slip)
        sell = t["exit_raw_price"] * (1 - slip)
        debit = qty * buy * (1 + fee)
        credit = qty * sell * (1 - fee)
        np.testing.assert_allclose(
            [buy, sell, credit - debit, qty * (buy + sell) * fee,
             qty * (t["entry_raw_open"] + t["exit_raw_price"]) * slip],
            [t["entry_price"], t["exit_price"], t["net_pnl_inr"],
             t["total_fees_inr"], t["total_slippage_inr"]], atol=1e-8, rtol=0)
        flows.loc[start] -= debit
        flows.loc[end] += credit
        orders.loc[start] += qty
        orders.loc[end] -= qty

    cash = cfg.initial_capital + flows.cumsum()
    holdings = orders.cumsum()
    equity = cash + holdings * bars["Close"]
    drawdown = 100 * (1 - equity / equity.cummax())
    curve = result.equity_curve
    for name, values in (("cash", cash), ("shares", holdings), ("equity", equity),
                         ("drawdown_pct", drawdown)):
        np.testing.assert_allclose(curve[name], values, atol=1e-7, rtol=0)
    if holdings.iloc[-1] or cash.min() < -1e-8 or holdings.min() < 0:
        raise ValueError("Unexpected closing inventory, negative cash or short position.")
    rebuilt = pd.DataFrame({"equity": equity, "in_position": holdings > 0})
    benchmark = pd.Series(float(cfg.initial_capital), index=bars.index)
    ready = np.flatnonzero(~bars["is_warmup"].to_numpy(dtype=bool))
    if ready.size and ready[0] + 1 < len(bars):
        i = int(ready[0]) + 1
        cost = bars["Open"].iloc[i] * (1 + slip) * (1 + fee)
        shares = int(cfg.initial_capital / cost)
        benchmark.iloc[i:] += shares * (bars["Close"].iloc[i:] - cost)
        benchmark.iloc[-1] -= shares * bars["Close"].iloc[-1] * (slip + fee - slip * fee)
    np.testing.assert_allclose(curve["benchmark_equity"], benchmark, atol=1e-7, rtol=0)
    rebuilt["benchmark_equity"] = benchmark
    if compute_performance_metrics(rebuilt, result.trades, cfg.initial_capital) != result.metrics:
        raise ValueError("Metrics disagree with reconstructed ledger.")


def main() -> None:
    _, dev, test, quality, split = load_and_prepare_dataset()
    folder = Path(__file__).resolve().parents[1] / "reports"
    folder.mkdir(exist_ok=True)
    baseline = run_backtest(dev)
    ablation = run_factor_ablation(dev, baseline.decision_config, baseline.risk_config)
    final = run_backtest(test)
    print(sha256(DEFAULT_RAW_CSV.read_bytes()).hexdigest(), split)
    for label, result in (("development", baseline), ("final", final)):
        reconcile(result)
        print(label, result.metrics, result.events)
        filename = "trades_dev.csv" if label == "development" else "trades_final_test.csv"
        result.trades.to_csv(folder / filename, index=False)
        daily = result.equity_curve.join(result.decisions[["Open", "High", "Low", "Close", "is_warmup"]])
        daily.to_csv(folder / f"{label}_daily.csv")
        (folder / f"{label}_metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf8")
    ablation.to_csv(folder / "factor_ablation_dev.csv", index=False)
    print(ablation.to_string(index=False))
    for ext, builder in (("md", build_markdown_report), ("html", build_html_report)):
        report = builder(quality, split, baseline, final, ablation)
        (folder / f"PentaTrade_Backtest_Report.{ext}").write_text(report, encoding="utf8")


if __name__ == "__main__":
    main()
