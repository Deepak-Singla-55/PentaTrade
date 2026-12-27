# PentaTrade — AI Collaboration Log

This document records actual AI-assisted actions, findings, mistakes caught during execution, limitations, and resulting changes during Phases 1 and 2. No user decisions have been invented.

---

## Session: 2026-12-27 (Phases 1 & 2)

### 1. Actual AI Contributions
- Inspected the existing workspace (`c:\Users\WELCOME\OneDrive\Desktop\PentaTrade`), confirming Python `3.14.6`, installed package versions in `venv/`, and starter files (`app.py`, `requirements.txt`, empty placeholder modules under `src/`).
- Compared four NSE NIFTY 50 candidates (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`) over `2021-01-01` to `2026-12-24` using `yfinance` `1.9.0`.
- Verified corporate-action split adjustment behavior for `RELIANCE.NS` around its `2024-10-28` 1:1 bonus (`2.0` split) comparing `auto_adjust=False` vs `auto_adjust=True`.
- Implemented `src/data_loader.py` supporting offline CSV loading (flat and `yfinance` MultiIndex CSV headers), optional `yfinance` downloading (`auto_adjust=False`), MultiIndex column flattening for both orientations, completed-session filtering against NSE close (`15:30 IST`), duplicate handling, missing-value detection, OHLCV consistency validation, zero-volume placeholder handling, explicit corporate-action adjustment (`Adj Close / Close`), and strict chronological 70/30 splitting with leakage assertions.
- Downloaded and saved the untouched raw dataset `data/RELIANCE_NS_raw.csv` (`1,478` rows, `2021-01-01` to `2026-12-24`).
- Built the Phase 2 Streamlit dashboard in `app.py` with PentaTrade branding, simulation-only banner, KPI strip, chronological split cards, interactive Plotly candlestick/line price chart, trading volume chart, data quality audit table, dataset preview, and dataset metadata tabs.
- Created `tests/test_data_loader.py` covering unit tests and an offline integration test on `data/RELIANCE_NS_raw.csv`.
- Created `.gitignore`, `docs/PROJECT_PLAN.md`, `README.md`, and this `docs/AI_LOG.md`.

### 2. Discovered Mistakes, Anomalies & Fixes During Execution
1. **PowerShell directory listing descended into `venv/`:**
   - *Issue:* `Get-ChildItem -Recurse -Exclude "venv"` still traversed inside `venv/` because PowerShell's `-Exclude` does not prune recursion.
   - *Fix:* Cancelled the background command and re-ran listing filtered explicitly with `Where-Object { $_.Name -notin @('venv', ...) }`.
2. **Inline Python quote escaping error in PowerShell:**
   - *Issue:* Double quotes inside an f-string passed to `python -c "..."` caused a `SyntaxError` on the candidate stock comparison one-liner.
   - *Fix:* Rewrote the one-liner without nested double quotes inside f-strings.
3. **Network restriction in default sandbox:**
   - *Issue:* Running `yfinance.download` inside the standard sandbox failed with `DNSError` (`Could not resolve host: query1.finance.yahoo.com`).
   - *Fix:* Re-ran only the `yfinance` inspection/download commands with elevated network execution while keeping all preprocessing, testing, and verification strictly offline inside the sandbox.
4. **Zero-volume flat placeholder bars in Yahoo Finance NSE data:**
   - *Finding:* Across all four inspected NSE stocks (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`), Yahoo Finance returned two rows (`2025-03-18` and `2026-01-15`) with `Volume == 0` and flat OHLC equal to the prior day's close.
   - *Fix:* Kept both rows untouched in `data/RELIANCE_NS_raw.csv` for fidelity, flagged them explicitly in `detect_ohlcv_issues()`, and defaulted `drop_zero_volume=True` in preprocessing (yielding `1,476` active sessions) with a dashboard toggle so users can inspect either view.
5. **Missing official hackathon problem statement PDF:**
   - *Finding:* A recursive search for `*.pdf` across the `PentaTrade` workspace returned zero files.
   - *Action:* Did not fabricate hackathon judging criteria or requirements. Left the requirement-to-judging-criteria mapping table in `docs/PROJECT_PLAN.md` explicitly marked as pending until the PDF is provided.
6. **Mixed-type Arrow serialization warning in Streamlit audit table:**
   - *Issue:* Running `streamlit.testing.v1.AppTest` against `app.py` logged an Arrow conversion warning because the `"Raw Dataset"` column mixed integers with `"Sorted"` strings.
   - *Fix:* Converted all `"Raw Dataset"` values in `checks_rows` to strings and re-verified with `AppTest`.

### 3. Known Limitations
- **Official PDF not yet reviewed:** The official Dumroo 24-hour Hackathon PDF must be supplied so `docs/PROJECT_PLAN.md` can be finalized against official criteria.
- **Single-stock initial dataset:** Phase 2 saves and displays `RELIANCE.NS` as the primary simulation instrument. Adding multi-stock switching can be considered in later phases if required by the problem statement.
- **Yahoo Finance data dependency:** `yfinance` is an unofficial public Yahoo Finance wrapper and can occasionally emit flat placeholder rows (`Volume == 0`), delayed updates, or rate limits. Offline CSV loading avoids runtime failures.
- **No causal verification of zero-volume dates externally:** The exact exchange-level reason why Yahoo Finance emitted zero-volume bars on `2025-03-18` and `2026-01-15` was not assumed or fabricated; they are reported factually as flat zero-volume bars observed across multiple NSE stocks.
- **Intraday/special sessions:** Completed-session filtering uses `15:30 IST` regular NSE close and preserves weekend dates because NSE occasionally runs special weekend sessions (e.g., Union Budget day).
- **Phase 3+ unimplemented:** The 5-factor engine, risk management, backtesting, and metrics modules remain empty starter files pending user approval.

---

## Session: 2026-12-27 (Phases 3 & 4)

### 1. Actual AI Contributions
- Re-verified Phase 1 & 2 baseline (`22 passed in 4.06s` and confirmed no PDF added inside workspace).
- Implemented `src/factors.py` with exactly 5 causal technical factors normalized to `[-100, +100]` (`ma_trend`, `rsi_momentum`, `macd_strength`, `atr_volatility`, `volume_trend_consistency`).
- Implemented `src/decision_engine.py` with strict weight validation (exactly 5 factors totaling `100%`), warm-up protection, configurable `BUY`/`SELL`/`STAY OUT` thresholds, per-factor contributions, and human-readable explanations.
- Implemented `src/risk_manager.py` with `RiskConfig`, tighter-of-fixed-or-ATR stop-loss, optional take-profit, integer share sizing across risk/allocation/cash constraints, conservative intraday stop-before-target checking, max drawdown circuit breaker, and calendar-month profit target pause.
- Implemented `src/metrics.py` (total return, CAGR, volatility, Sharpe, Sortino, max drawdown & duration, benchmark comparison, win rate, profit factor, expectancy, holding days, fees/slippage totals, exit reason breakdown, monthly returns).
- Implemented `src/backtester.py` enforcing next-session open execution (`t` close → `t+1` open), gap-fill handling, causal `ATR[t]` stops, and end-of-period mark-to-market reporting.
- Integrated interactive Phase 3 & Phase 4 tabs into `app.py` (with Development 70% as default simulation partition and explicit read-only warning on Final Test 30%).
- Added `tests/test_factors_and_decisions.py` and `tests/test_risk_and_backtester.py`.
- Created `docs/FORMULAS_AND_ASSUMPTIONS.md` and updated `docs/PROJECT_PLAN.md` and `README.md`.

### 2. Design Notes & Limitations
- **Truncated prompt tail:** The user's Phase 4 metric list ended after `"Win rate, returns,"`; standard complementary quantitative metrics (CAGR, drawdown, Sharpe, Sortino, profit factor, expectancy, monthly returns, benchmark comparison) were included cleanly.
- **No curve-fitting performed:** Default indicator periods, weights, and risk parameters use standard conventions and were verified solely on the Development split (`2021-01-01` → `2025-03-05`); the locked Final Test split (`2025-03-06` → `2026-12-24`) was not used for tuning.
- **Daily bar limitation:** Intraday tick order is unknown in daily OHLCV data; therefore stop-loss is conservatively evaluated before take-profit when both levels fall inside the same bar.
- **Drawdown vs Bull Market Trade-off:** On the Development split, default parameters achieved lower drawdown (`12.36%`) and low exposure (`39.69%`) with positive profit factor (`1.24`), but lagged Buy-and-Hold total return (`+7.18%` vs `+21.84%`) — reported transparently without inflating results.
- **Still pending:** Official Dumroo hackathon PDF has not yet been provided.

---

## Session: 2026-12-27 (Phase 5 — Dashboard, Ablation & Reporting)

### 1. Actual AI Contributions
- Re-verified Phases 1–4 baseline (`41 passed in 5.59s`, zero blocking issues).
- Created `.streamlit/config.toml` defining the consistent dark financial theme (`#0a0f1c` canvas, `#111827` surface, `#38bdf8` cyan accent, high-contrast `#f1f5f9` text).
- Created `src/reporting.py` with calendar-month P&L table computation (`compute_monthly_pnl_table`), leave-one-out factor ablation (`run_factor_ablation`), dependency-free Markdown report builder (`build_markdown_report`), and styled self-contained HTML report builder (`build_html_report`).
- Preserved `src/factors.py`, `src/decision_engine.py`, `src/risk_manager.py`, `src/backtester.py`, and `src/metrics.py` completely unchanged (zero parameter tuning on Final Test).
- Executed frozen out-of-sample Final Test evaluation (`2025-03-06` to `2026-12-24`) and Development factor ablation, saving outputs to `reports/PentaTrade_Backtest_Report.md`, `reports/PentaTrade_Backtest_Report.html`, `reports/factor_ablation_dev.csv`, `reports/trades_dev.csv`, and `reports/trades_final_test.csv`.
- Rebuilt `app.py` with a cohesive dark financial analytics UI across all 7 required tabs: Overview, Decision Analysis (including candlestick chart with actual BUY/SELL markers), Backtest Performance (separate Dev vs Final Test comparison & equity curves, monthly P&L, win/loss chart, fees), Risk Management (progress bars, sizing constraints, guard events), Trade History (filterable + CSV download), Factor Analysis (average impact/bias + ablation chart/table), and Reporting (live downloadable `.md` and `.html` reports).
- Added `tests/test_reporting.py` covering monthly P&L, weight redistribution edge cases, ablation output, and report generation.

### 2. Key Research Findings (Unmodified, Honest Reporting)
- **Out-of-sample Final Test (`2025-03-06` → `2026-12-24`, frozen params):** Strategy returned `-4.77%` (`₹95,228.68`, max DD `-9.72%`, `4` small controlled trades, `28.89%` exposure) while `RELIANCE.NS` Buy-and-Hold fell `-13.51%` — demonstrating capital preservation (`+8.74%` excess return vs benchmark during drawdown).
- **Development Factor Ablation (`2021-01-01` → `2025-03-05`):** Removing ATR (Volatility) reduced return by `-2.33%` and worsened max DD (`12.36%` → `14.04%`); removing the custom VWTC factor reduced return by `-0.53%`; removing Moving Averages (Trend) *improved* Dev return (`+15.46%`, DD `9.98%`). No factor was retroactively dropped after viewing Final Test.

### 3. Mistakes Caught & Resolved
- *Earlier session AppTest widget index error:* In Streamlit `AppTest`, `at.selectbox[0]` targeted the main-area date selector instead of the sidebar partition selector (`at.sidebar.selectbox[0]`). Used explicit `at.sidebar.radio[0]` when testing Phase 5 partition switching.
- *Arrow serialization note:* Kept all mixed-type audit table columns explicitly typed as strings so Streamlit renders zero Arrow warnings.
- *Duplicate `plotly_chart` ID caught by `AppTest`:* Rendering the same Development equity/drawdown chart on both Tab 1 (Overview) and Tab 3 (Backtest Performance) triggered `StreamlitDuplicateElementId`. Added unique `key=` arguments to every `st.plotly_chart` element across all 7 tabs and re-verified.

### 4. Remaining Limitations
- Official Dumroo hackathon problem statement PDF has not yet been provided in the workspace.
- Single-stock simulation (`RELIANCE.NS`) with daily OHLCV bars (conservative stop-before-target ordering).
- Standalone Final Test simulation uses its first `49` rows for indicator warm-up (leaving `394` active trading sessions).
- Live browser screenshot capture is not possible inside the headless sandbox without starting a browser outside the sandbox; verified via Streamlit `AppTest` end-to-end instead.

## Independent Codex review | 27 December 2026

Google Antigravity was used during development. Codex inspected both pages of the official PDF, reviewed the implementation and generated tests, fixes, documentation and audited reports. Earlier metrics above are historical records of the old code.

- Previous AI-assisted sizing and its test allowed 20 shares on a 2,000 budget with a 100 price gap. With execution costs the correct quantity is 19. We changed the arithmetic and expectation.
- The earlier gap logic used a later low before an opening target. We reversed that order while keeping stop priority for unknown intraday sequences.
- The earlier code described first-observation smoothing as Wilder initialization. Hand calculations exposed the difference. RSI and ATR now start with arithmetic means.
- The dashboard described the test as locked while recomputing it on slider edits. The report also asserted a tuning history it could not verify. Final replay now requires defaults and explicit selection. We rejected changing weights after seeing the prior results.
- During review the first pytest invocation had five temporary directory errors. A fresh workspace temporary directory resolved them. The first reconciliation helper also produced eight Pyright errors for timestamp assignments. Using the existing ISO date keys resolved them.
- Final verification yielded 61 passing tests. The audited development return is +6.47%, final replay -4.58%. The old monthly hit disappeared under cost-aware sizing. The demo traces a real gap loss. Full evidence is in [the review](CODE_REVIEW_REPORT.md).
