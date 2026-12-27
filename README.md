# PentaTrade

**Five Factors. One Informed Decision.**

An explainable historical trading decision simulation system built for the Dumroo 24-hour Hackathon.

> **Disclaimer — Historical Simulation Only:** PentaTrade is strictly for historical research, education, and simulation. It does **not** perform real-money trading, connect to any brokerage, execute live orders, or provide financial advice.

---

## Submission guide

- Read the [one-page design and AI summary](docs/DESIGN.md) and [independent review](docs/CODE_REVIEW_REPORT.md).
- Open [the short interactive demo](reports/demo.html) locally. The [report](reports/PentaTrade_Backtest_Report.md) includes monthly results and development ablations.
- Inspect signals in Decision Analysis and fills in Trade History. Experiments run on Development. Select Final Test at default settings to replay the prior evaluation and download the combined report.
- See [formulas](docs/FORMULAS_AND_ASSUMPTIONS.md) and [AI log](docs/AI_LOG.md). Pre-review exports are archived separately.

## Dataset Overview

| Property | Value |
|---|---|
| Instrument | `RELIANCE.NS` (Reliance Industries Ltd.) |
| Exchange | NSE (India) |
| Data Source | Yahoo Finance via `yfinance` (saved locally for offline use) |
| Raw CSV Path | `data/RELIANCE_NS_raw.csv` |
| Timeframe | Daily (`1D`), completed trading sessions only |
| Date Range | `2021-01-01` to `2026-12-24` (`5.98` calendar years) |
| Raw / Cleaned Sessions | `1,478` raw rows / `1,476` active trading sessions (`2` zero-volume placeholder bars removed by default: `2025-03-18`, `2026-01-15`) |
| Corporate-Action Handling | Raw CSV stores split-adjusted OHLC + `Adj Close`. Default preprocessing scales OHLC uniformly by `Adj Close / Close` (factor range `0.977995`–`1.000000`). `Volume` is left split-adjusted without dividend scaling. |

### Chronological Split (Never Shuffled)

| Partition | Rows | Share | Date Range |
|---|---|---|---|
| Development | `1,033` | `69.99%` | `2021-01-01` to `2025-03-05` |
| Final Test (previously evaluated) | `443` | `30.01%` | `2025-03-06` to `2026-12-24` |

---

## Setup & Startup Instructions (Windows PowerShell)

Use Python 3.14 as tested. On a fresh checkout create the environment with `py -3.14 -m venv venv`. Skip creation when reusing the existing environment.

1. **Activate the virtual environment**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   Install with `python -m pip install -r requirements-dev.txt` for tests, pandas type annotations and optional online downloads. For offline dashboard use only, install `requirements.txt`.

2. **Run the automated test suite**
   ```powershell
   .\venv\Scripts\python.exe -m pytest -v
   ```

3. **Launch the Streamlit dashboard (works completely offline)**
   ```powershell
   .\venv\Scripts\streamlit.exe run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`).

4. **Rebuild and verify the reports**
   ```powershell
   python -m src.audit
   ```
   The command uses the bundled CSV. It writes both reports, daily equity, trade records, summary JSON and development ablations. Keep this snapshot fixed for evaluation. Use a separate path for optional historical downloads via `src.data_loader.download_stock_data`.
