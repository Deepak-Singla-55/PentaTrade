# PentaTrade — Project Development Plan

> **Tagline:** Five Factors. One Informed Decision.
> **Scope Notice:** Historical simulation only. No real-money trading, live brokerage execution, or paid APIs.

---

## 1. Official requirements

Both pages were reviewed on 27 December 2026. See [the coverage matrix](CODE_REVIEW_REPORT.md) for current status. The remaining sections record the original development plan.

## 2. Existing Workspace Structure (Preserved)

Starter placeholder modules already present in the repository were preserved untouched for future phases:

- `src/__init__.py` — package marker (preserved)
- `src/data_loader.py` — **Implemented in Phase 2**
- `src/factors.py` — reserved placeholder (not yet implemented)
- `src/decision_engine.py` — reserved placeholder (not yet implemented)
- `src/risk_manager.py` — reserved placeholder (not yet implemented)
- `src/backtester.py` — reserved placeholder (not yet implemented)
- `src/metrics.py` — reserved placeholder (not yet implemented)
- `data/RELIANCE_NS_raw.csv` — **Saved original dataset (Phase 2)**
- `docs/PROJECT_PLAN.md`, `docs/AI_LOG.md` — **Created in Phases 1–2**
- `reports/` — reserved for future evaluation reports
- `tests/test_data_loader.py` — **Created in Phase 2**
- `app.py` — **Updated for Phase 2 initial dashboard**
- `requirements.txt`, `venv/` — preserved

---

## 3. Selected Stock & Dataset Summary

- **Ticker:** `RELIANCE.NS` (Reliance Industries Ltd.)
- **Exchange:** National Stock Exchange of India (`NSE`)
- **Data Source:** Yahoo Finance via `yfinance` (`auto_adjust=False` for raw preservation), saved locally to `data/RELIANCE_NS_raw.csv` for offline loading.
- **Justification:**
  - Largest Indian equity blue-chip / NIFTY 50 heavyweight with high average daily liquidity (~14.2M shares/day across 2021–2026), making simulated daily execution realistic.
  - Nearly 6 years of completed daily sessions (well above the 2-year minimum), covering diverse market regimes (uptrends, drawdowns, range-bound periods, and major volatility events such as June 2024 and November 2026).
  - Includes real corporate actions (1:1 bonus / 2.0 split on `2024-10-28` and 6 cash dividends), validating explicit corporate-action adjustment handling.
- **Raw Dataset:** `1,478` rows (`2021-01-01` to `2026-12-24`).
- **Cleaned Active Sessions:** `1,476` rows (`5.98` calendar years).
  - Two flat zero-volume placeholder bars (`2025-03-18` and `2026-01-15`) detected and excluded by default while remaining preserved in the untouched raw CSV.
- **Corporate-Action Policy:** Raw CSV stores split/bonus-adjusted OHLC plus dividend-and-split-adjusted `Adj Close`. When `adjust_prices=True` (default), all four OHLC columns are scaled uniformly by `Adj Close / Close` (range `0.977995` to `1.000000`). `Volume` is kept split-adjusted without dividend scaling.

---

## 4. Chronological Development / Final Test Split

Strict chronological order with **no random shuffling**, **zero date overlap**, and independent DataFrame copies to prevent future-data leakage:

| Partition | Share | Rows | Start Date | End Date | Usage Policy |
|---|---|---|---|---|---|
| Development | `69.99%` (~70%) | `1,033` | `2021-01-01` | `2025-03-05` | Allowed for factor design, rule development, and parameter selection |
| Final Test (Locked) | `30.01%` (~30%) | `443` | `2025-03-06` | `2026-12-24` | Untouched until final out-of-sample evaluation |
| **Total** | `100.00%` | `1,476` | `2021-01-01` | `2026-12-24` | Strictly increasing, unique dates |

---

## 5. Phased Roadmap

### Phase 1 — Project Understanding & Planning *(Complete except official PDF mapping)*
- Inspect existing repository structure and preserve starter files.
- Create `docs/PROJECT_PLAN.md` roadmap.
- **Open item:** Read the official hackathon problem statement PDF once placed in the workspace and complete the requirement-to-judging-criteria mapping table.

### Phase 2 — Historical Data, Validation, Split & Initial Dashboard *(Complete)*
- Select and justify `RELIANCE.NS` and download >= 3 years of completed daily OHLCV data (`2021-01-01` to `2026-12-24`).
- Save untouched raw dataset locally (`data/RELIANCE_NS_raw.csv`) for offline reproducibility.
- Implement `src/data_loader.py` (MultiIndex flattening, offline CSV loading, date parsing & sorting, duplicate handling, missing-value detection, OHLCV checks, completed-session filtering, corporate-action adjustment, chronological 70/30 split).
- Update `app.py` with branding, simulation-only disclaimer, KPIs, interactive Plotly price & volume charts, split boundary visualization, data quality summary, and preview tabs.
- Write and run automated pytest suite (`tests/test_data_loader.py`).
- Add `.gitignore`, `README.md`, and `docs/AI_LOG.md`.



### Phase 3 — Five-Factor Signal Engine & Explainable Decision System *(Complete)*
- Implemented exactly 5 causal factors in `src/factors.py` (`ma_trend`, `rsi_momentum`, `macd_strength`, `atr_volatility`, `volume_trend_consistency`) normalized to `[-100, +100]`.
- Implemented configurable weights totaling `100%`, BUY/SELL/STAY OUT thresholds, warm-up handling, and readable explanations in `src/decision_engine.py`.
- Documented all formulas and assumptions in `docs/FORMULAS_AND_ASSUMPTIONS.md`.
- Added strict causality (no look-ahead) and unit tests in `tests/test_factors_and_decisions.py`.

### Phase 4 — Risk Management & Backtesting *(Complete)*
- Implemented `src/risk_manager.py` (position sizing, fixed/ATR stop-loss, optional take-profit, max risk/trade, max drawdown circuit breaker, monthly profit target, transaction costs, slippage).
- Implemented next-session (`t` close → `t+1` open) conservative backtester in `src/backtester.py` and full metrics in `src/metrics.py`.
- Updated `app.py` with interactive tabs for Market Data, 5-Factor Decision Engine, Backtest & Risk Analysis, and Trade History (with CSV download).
- Added unit & integration tests in `tests/test_risk_and_backtester.py`.

### Phase 5 — Professional Dashboard, Final Out-of-Sample Evaluation & Reporting *(Complete)*
- Built dark-theme 7-tab Streamlit & Plotly analytics dashboard in `app.py` (`.streamlit/config.toml` + custom dark CSS + matching Plotly dark charts).
- Connected every tab directly to the real data loader, 5-factor engine, risk manager, backtester, and ablation analyzer (zero hardcoded/fake metrics).
- Executed frozen out-of-sample Final Test evaluation (`2025-03-06` to `2026-12-24`) separately from Development (`2021-01-01` to `2025-03-05`) with zero parameter tuning.
- Implemented leave-one-out factor ablation (`src/reporting.py`) on Development only and saved downloadable Markdown + HTML reports plus CSVs under `reports/`.

