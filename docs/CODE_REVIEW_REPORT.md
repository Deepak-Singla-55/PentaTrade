# PentaTrade independent code review | 27 December 2026

**Verdict — ready for a historical demonstration, with a qualification about unseen data.** The existing AI log and reports contain prior final results. A chronological replay cannot establish when the original parameters were chosen. No final-period optimization was performed during this review.

## Official requirements

Source — both pages of Dumroo-Hackathon-1-Trading-Decision-System.pdf in Downloads, Problem 1, 5-Factor Trading Decision System. The PDF requires at least two years of daily data. It allows AI and simulated trading and explicitly accepts missed targets when explained.

| Requirement | Status | Evidence |
|---|---|---|
| Exactly five factors, rationale and evidence of contribution | Complete | [Design](DESIGN.md), [formulas](FORMULAS_AND_ASSUMPTIONS.md), five development exclusions |
| Three decisions and reasons for each trade | Complete | Inclusive ±20 thresholds, ranked positive and negative contributions, dated entry and exit reasons |
| Strategy, entry, exit and size | Complete | Long only, next open, one position, integer sizing, protective orders and terminal liquidation |
| Periodic target | Complete | 8% monthly close-based gain pauses entries for the month. Zero hits reported |
| Trade and overall loss limits | Complete | 2% planned risk and 15% closing drawdown breaker, subject to execution gaps |
| Historical backtest including costs | Complete | Two-sided fees and adverse slippage, verified ledger |
| Keep some data unseen until final evaluation | Partial | Disjoint 70/30 partitions and independent warm-up. Prior viewing documented, original first-use history unverified |
| One product, one market, at least two years daily | Complete | NSE equity RELIANCE.NS, 1,476 active sessions over 2021-01-01 to 2026-12-24 |
| Working code and setup instructions | Complete | README, tests and Streamlit smoke checks |
| Report with period profit, win rate, largest drawdown and target comparison | Complete | [Markdown](../reports/PentaTrade_Backtest_Report.md) and HTML, including monthly tables |
| Short demo | Complete | [Interactive offline walkthrough](../reports/demo.html) of trade 10. The PDF does not specify video |
| One page of design, limits, omissions, reasons and AI use | Complete | [Design summary](DESIGN.md) plus detailed [AI log](AI_LOG.md) |
| Historical or simulated only, no real money | Complete | Local CSV, no brokerage code, synthetic fixtures confined to tests |
| Optional custom-factor bonus | Partial | VWTC construction and motivation documented. Independent authorship or uniqueness cannot be proven from the files |
| Finalist explanation and live change | Partial | Code and tests support rehearsal. The 15-minute call has not been observed |

No mandatory deliverable was wholly missing after review. Submission to the organizer and live performance are outside this audit.

| Judging criterion | Weight | Coverage | Assessment |
|---|---:|---|---|
| Decision system and factor rationale | 25 | Complete | Transparent scores and mixed development evidence |
| Backtest quality | 25 | Partial | Ledger reconciles. Prior exposure to the holdout limits independent validation |
| Code quality | 20 | Complete | Automated checks passed. Dashboard remains a large single file |
| Risk management | 15 | Complete | Active guards and gap disclosure, with deterministic tests |
| Demo and explanation including AI log | 15 | Complete | Demo and written explanation available for presentation |

Weights are from the PDF. Coverage is an engineering assessment, not an awarded score.

## Findings and corrections

| Severity | Finding and effect | Correction |
|---|---|---|
| High | Sidebar edits automatically exposed both periods, enabling repeated holdout feedback | Default development mode runs development only. Explicit final selection and matching defaults required. Prior exposure disclosed |
| High | Price-only stop distance omitted both fees and stop slippage, oversizing even normal losses | Size using entry debit less net stop proceeds. Apply cash and allocation limits, reject a stop already crossed at entry |
| High | A low later in the day could reverse a target already met at the open | Process opening gaps first, then assume stop first for ambiguous touches |
| High | Open terminal holdings could add unrealized returns while excluding exit costs and trades from win rate | Scheduled final-close sale for strategy and benchmark after protective exits. Original default runs happened to finish flat on the strategy side |
| High | Precomputed decisions could substitute execution bars or buy during warm-up | Validate aligned inputs, reject mismatches and invalid flags, execute against original bars and guard warm-up |
| Medium | RSI and ATR seeded on first observation. First range omitted. Flat ATR could prevent readiness | Arithmetic seed, first high minus low, neutral zero baseline. Corrected ATR and VWTC readiness documentation |
| Medium | Rounded prices, trades and balances could change tiny win classifications, month baselines and aggregate costs | Full precision in calculations and CSV. Round display only. Deltas use unrounded endpoints |
| Medium | A month-end pause could suppress an eligible next-month opening order | Apply pause at execution after resetting month baseline |
| Medium | Exports omitted monthly P&L, overstated test isolation and retained stale CSVs | Regenerate reports and original CSV paths, preserve old CSVs separately, include daily marks and target counts |
| Medium | Duplicate dates, impossible bars and nonfinite configuration could enter direct calls | Added validation, disabled trading on zero-volume placeholders and invalidated data cache after file updates |
| Low | Incorrect readiness labels, obsolete setup instructions, pandas typing ambiguity and Plotly line annotations | Updated docs, type annotations, chart calls, testing dependencies and removed unreachable open-trade display |

The original causal rolling windows, next-open signal timing, long-only cash accounting, positive-net win definition and proportional ablation logic were largely sound. STAY OUT leaves an existing position subject to its exit rules. No same-close strategy fills were found. Final liquidation is a scheduled exception independent of the final signal.

## Reproduction and results

Run `python -m src.audit` from the project root. Default input SHA-256 is `efb1dc97ae4a5d86d595ea23ee6c297b21786bdc498fb01b3a08e2b466d0b387`. The loader removes two zero-volume placeholders from 1,478 rows. Each partition starts with ₹100,000 and 49 warm-up sessions. Buy-and-hold buys all affordable shares at session 51 open. Both portfolios include 0.10% fee and 0.05% adverse slippage per side.

| Metric | Development | Final replay |
|---|---:|---:|
| Dates | 2021-01-01 to 2025-03-05 | 2025-03-06 to 2026-12-24 |
| Sessions | 1,033 | 443 |
| Ending equity | ₹106,473.58 | ₹95,418.92 |
| Net P&L | +₹6,473.58 | −₹4,581.08 |
| Return / benchmark | +6.47% / +21.65% | −4.58% / −13.64% |
| Largest drawdown / longest underwater streak | 11.63% / 553 sessions | 9.14% / 239 sessions |
| Wins / closed trades | 6/20 (30%) | 0/4 (0%) |
| Profit factor / Sharpe at assumed 6% | 1.23 / −0.58 | 0 / −1.66 |
| Fees / embedded slippage | ₹1,960.96 / ₹980.48 | ₹370.96 / ₹185.48 |
| Monthly target hits / months including partial periods | 0/51 | 0/22 |
| Best month-to-date gain at a close | 7.41% | 3.64% |
| Closing exposure | 39.69% | 28.89% |

Neither period triggered the drawdown breaker. On 2022-05-09 the market opened at ₹1,166.24 below the ₹1,172.43 stop. Selling 32 shares at ₹1,165.66 after slippage lost ₹2,268.18 including fees, **2.164% of pre-entry equity**. This was the only planned-risk overshoot. A gap can also exceed the portfolio limit before a next-open exit.

Development return changes in percentage points when removed were MA +7.92, RSI +1.35, MACD −0.96, ATR −2.34 and VWTC −0.50. Remaining weights are rescaled. Same warm-up, thresholds, costs, stops and benchmark apply. Removing ATR scoring retains ATR protection. These comparisons include interactions and do not isolate causation.

## Verification and limitations

- Original invocation had 39 passes and five fixture setup errors from Windows temporary directory permissions. A fresh workspace base directory yielded 44/44 baseline passes. Final command `python -m pytest -q -p no:cacheprovider --basetemp=.audit-temp4` gave **61 passed in 11.37 seconds**. Use a new, unused base path for future runs.
- Pyright against app.py, src and tests using the venv interpreter went from 124 diagnostics before pandas stubs to **0 errors, 0 warnings** after stubs and code changes. Interactive VS Code Pylance was not directly inspected.
- Streamlit AppTest rendered seven tabs in development and final modes. A changed threshold prevented final replay. The headless server returned HTTP 200 and ok at /_stcore/health and was stopped after verification.
- The audit reconstructs quantities, fees, slippage, net flows, closing holdings, equity, drawdown and benchmark independently from trades and price marks. Summary metrics are recomputed with the shared metrics function and checked against the original result. Tests separately hand-check representative metrics. Trade records alone cannot reconstruct intermediate daily drawdowns or benchmark returns. Keep the daily CSVs. Both runs end flat with no borrowing.
- Historical adjustment ratios may incorporate later corporate actions. Adjusted prices are research units, not contemporaneous executable quotes. Vendor accuracy and point-in-time revisions were not independently verified. The original snapshot and parameters were retained. Daily bars hide intraday order, liquidity and impact. Sizing at the observed open assumes immediate execution. Fixed costs are approximations.
- Four losing final trades and lower exposure provide little evidence of robustness. No optimization or new holdout was attempted. A genuinely prospective check requires subsequently unseen observations. Externally supplied signals remain a trusted test interface whose causal origin cannot be inferred from their contents.

## Files changed or added

- Application and environment — app.py, .gitignore, requirements.txt, requirements-dev.txt, README.md. Installed pandas-stubs in the existing venv and Pyright in ignored .audit-tools.
- Engine — src/backtester.py, data_loader.py, decision_engine.py, factors.py, metrics.py, reporting.py, risk_manager.py and new audit.py.
- Tests — tests/test_audit.py, test_data_loader.py, test_factors_and_decisions.py, test_reporting.py, test_risk_and_backtester.py.
- Documentation — docs/CODE_REVIEW_REPORT.md, DESIGN.md, AI_LOG.md, PROJECT_PLAN.md and FORMULAS_AND_ASSUMPTIONS.md.
- Outputs — reports/PentaTrade_Backtest_Report.md and .html, trades_dev.csv, trades_final_test.csv, factor_ablation_dev.csv, development and final daily CSV and metrics JSON files, demo.html and pre_review archive. The raw data file is unchanged.
