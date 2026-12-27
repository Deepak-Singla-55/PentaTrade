# PentaTrade — Backtest & Explainability Report

> **Generated:** 2026-12-27 20:51  
> **Disclaimer:** **Historical simulation only.** No real-money trading, live brokerage execution, or investment advice.

## 1. Dataset & Chronological Split

- **Instrument:** `RELIANCE.NS` (NSE (India))
- **Source:** Offline local CSV (`data/RELIANCE_NS_raw.csv`, originally downloaded via `yfinance` with `auto_adjust=False`)
- **Date Range:** `2021-01-01` to `2026-12-24` (5.98 years)
- **Raw / Clean Sessions:** `1,478` raw rows / `1,476` active sessions
- **Zero-Volume Bars Removed:** `2` (2025-03-18, 2026-01-15)
- **Corporate-Action Policy:** `total_return_ohlc_scaled_by_adj_close_ratio` (factor range `0.977995` to `1.0`)
- **Development Split (70%):** `2021-01-01` to `2025-03-05` (`1,033` sessions)
- **Final Test Split (30%, previously evaluated):** `2025-03-06` to `2026-12-24` (`443` sessions)

## 2. Methodology & Risk Configuration

- **Five Causal Factors (Normalized to `[-100, +100]`):** Moving Averages (Trend), RSI (Momentum), MACD (Trend Strength), ATR (Volatility Regime), Volume-Weighted Trend Consistency (Custom).
- **Decision Thresholds:** `BUY >= +20.0`, `SELL <= -20.0`, else `STAY OUT`.
- **Starting Capital:** ₹100,000.00 (long-only, no leverage).
- **Execution Rule:** Next-session open (`t` close signal → `t+1` open fill) with conservative stop-loss-before-take-profit intraday checking.
- **Risk Controls:** Max risk/trade `2.0%`, stop-loss ceiling `-5.0%` (tighter of fixed/2x ATR), take-profit `+12.0%`, max overall drawdown `15.0%`, monthly profit target `+8.0%`.
- **Costs:** Transaction fee `0.10%` per side, slippage `0.05%` per side.

### Factor Weights

| Factor | Weight (%) |
| --- | --- |
| Moving Averages (Trend) | 25.0% |
| RSI (Momentum) | 20.0% |
| MACD (Trend Strength) | 25.0% |
| ATR (Volatility) | 10.0% |
| Volume-Weighted Trend Consistency | 20.0% |

## 3. Separate Performance Results: Development vs Final Test

Each split starts with fresh capital and its own warm-up. Final Test was previously viewed. Treat this as a replay.

| Metric | Development (70%) | Final Test (30%) |
| --- | --- | --- |
| Date Range | 2021-01-01 to 2025-03-05 | 2025-03-06 to 2026-12-24 |
| Sessions Evaluated | 1033 | 443 |
| Starting Capital (INR) | ₹100,000.00 | ₹100,000.00 |
| Ending Capital (INR) | ₹106,473.58 | ₹95,418.92 |
| Net Profit / Loss (INR) | ₹+6,473.58 | ₹-4,581.08 |
| Total Return (%) | +6.47% | -4.58% |
| Buy-and-Hold Return (%) | +21.65% | -13.64% |
| Excess Return vs Benchmark | -15.18% | +9.06% |
| CAGR (%) | +1.51% | -2.57% |
| Max Drawdown (%) | -11.63% | -9.14% |
| Annualized Volatility (%) | 6.94% | 5.03% |
| Sharpe Ratio (Rf=6.0%) | -0.58 | -1.66 |
| Sortino Ratio | -0.85 | -2.10 |
| Closed Trades | 20 | 4 |
| Win Rate (%) | 30.0% | 0.0% |
| Profit Factor | 1.23 | 0.00 |
| Transaction Costs (INR) | ₹1,960.96 | ₹370.96 |
| Slippage Estimate (INR) | ₹980.48 | ₹185.48 |
| Market Exposure (%) | 39.7% | 28.9% |

## 4. Factor Ablation Analysis (Development Split Only)

_Each row removes one factor (weight = 0%) and proportionally redistributes the remaining four weights to sum to 100%. A zero remaining total uses equal weights. Deltas use unrounded returns in percentage points. ATR stops stay active when the ATR score is removed if enabled._

| Configuration | Removed Factor | Total Return (%) | Net P&L (INR) | Delta vs Baseline (pp) | Max Drawdown (%) | Sharpe | Profit Factor | Win Rate (%) | Total Trades | Total Fees (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All 5 Factors (Baseline) | None | 6.47 | 6473.58 | 0.0 | 11.63 | -0.58 | 1.23 | 30.0 | 20 | 1960.96 |
| Without Moving Averages (Trend) | Moving Averages (Trend) | 14.39 | 14394.0 | 7.92 | 9.37 | -0.32 | 1.54 | 33.33 | 21 | 2195.23 |
| Without RSI (Momentum) | RSI (Momentum) | 7.82 | 7823.86 | 1.35 | 11.71 | -0.53 | 1.3 | 28.57 | 21 | 2022.31 |
| Without MACD (Trend Strength) | MACD (Trend Strength) | 5.52 | 5516.88 | -0.96 | 12.58 | -0.62 | 1.19 | 28.57 | 21 | 1969.94 |
| Without ATR (Volatility) | ATR (Volatility) | 4.14 | 4138.05 | -2.34 | 13.31 | -0.64 | 1.14 | 27.27 | 22 | 2117.16 |
| Without Volume-Weighted Trend Consistency | Volume-Weighted Trend Consistency | 5.98 | 5976.85 | -0.5 | 10.28 | -0.59 | 1.21 | 28.57 | 21 | 2116.29 |

## 5. Portfolio Risk Guard Events

### Development Split Events
_No risk-guard violations or pauses triggered._

### Final Test Split Events
_No risk-guard violations or pauses triggered._

## 6. Assumptions & Limitations

- **Historical simulation only:** Past simulated performance does not guarantee future returns.
- **Daily OHLCV resolution:** Intraday tick order is unknown; when an open between levels is followed by touches of both levels, stop-loss is executed conservatively first.
- **Single-instrument scope:** Currently evaluated on `RELIANCE.NS`; multi-stock portfolio diversification is not modeled.
- **Standalone Final Test warm-up:** Running the Final Test partition standalone uses its initial 49 sessions for indicator warm-up before trading begins.
- **Transaction cost approximation:** Flat percentage fee and slippage approximate Indian equity delivery charges without modeling variable SEBI/exchange slab caps, taxes on capital gains, or market impact on large orders.
- **Data vendor caveat:** Yahoo Finance (`yfinance`) occasionally contains zero-volume placeholder bars (detected and excluded by default while preserved in the raw CSV).
- Both portfolios liquidate at the final close with sell costs. Opening gaps precede intraday range checks and can exceed planned losses.
- Gross trade P&L already includes slippage. Fees are deducted once. Exposure counts closing holdings.
- The benchmark deploys all affordable cash. Strategy risk limits can reduce exposure.
## 7. Monthly profit and target checks
Target hits use daily closing equity, even if the gain later reverses. Partial months and warm-up are included.

### Development

Monthly target reached in 0 of 51 months. Worst trade loss 2.164% of entry equity. Trades exceeding planned risk 1.

| Period | Year | Month | StartEquity | EndEquity | PnL_INR | ReturnPct | Target hit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021-01 | 2021 | Jan | 100000.0 | 100000.0 | 0.0 | 0.0 | False |
| 2021-02 | 2021 | Feb | 100000.0 | 100000.0 | 0.0 | 0.0 | False |
| 2021-03 | 2021 | Mar | 100000.0 | 98048.23 | -1951.77 | -1.95 | False |
| 2021-04 | 2021 | Apr | 98048.23 | 98048.23 | 0.0 | 0.0 | False |
| 2021-05 | 2021 | May | 98048.23 | 99242.94 | 1194.71 | 1.22 | False |
| 2021-06 | 2021 | Jun | 99242.94 | 98326.71 | -916.23 | -0.92 | False |
| 2021-07 | 2021 | Jul | 98326.71 | 97028.17 | -1298.54 | -1.32 | False |
| 2021-08 | 2021 | Aug | 97028.17 | 98632.87 | 1604.69 | 1.65 | False |
| 2021-09 | 2021 | Sep | 98632.87 | 104659.43 | 6026.56 | 6.11 | False |
| 2021-10 | 2021 | Oct | 104659.43 | 104411.06 | -248.36 | -0.24 | False |
| 2021-11 | 2021 | Nov | 104411.06 | 104411.06 | 0.0 | 0.0 | False |
| 2021-12 | 2021 | Dec | 104411.06 | 104411.06 | 0.0 | 0.0 | False |
| 2022-01 | 2022 | Jan | 104411.06 | 102345.46 | -2065.61 | -1.98 | False |
| 2022-02 | 2022 | Feb | 102345.46 | 102345.46 | 0.0 | 0.0 | False |
| 2022-03 | 2022 | Mar | 102345.46 | 104008.02 | 1662.56 | 1.62 | False |
| 2022-04 | 2022 | Apr | 104008.02 | 106548.44 | 2540.42 | 2.44 | False |
| 2022-05 | 2022 | May | 106548.44 | 102532.26 | -4016.17 | -3.77 | False |
| 2022-06 | 2022 | Jun | 102532.26 | 100484.98 | -2047.28 | -2.0 | False |
| 2022-07 | 2022 | Jul | 100484.98 | 100484.98 | 0.0 | 0.0 | False |
| 2022-08 | 2022 | Aug | 100484.98 | 101017.19 | 532.21 | 0.53 | False |
| 2022-09 | 2022 | Sep | 101017.19 | 98493.39 | -2523.81 | -2.5 | False |
| 2022-10 | 2022 | Oct | 98493.39 | 98493.39 | 0.0 | 0.0 | False |
| 2022-11 | 2022 | Nov | 98493.39 | 100751.96 | 2258.57 | 2.29 | False |
| 2022-12 | 2022 | Dec | 100751.96 | 96535.4 | -4216.57 | -4.19 | False |
| 2023-01 | 2023 | Jan | 96535.4 | 96535.4 | 0.0 | 0.0 | False |
| 2023-02 | 2023 | Feb | 96535.4 | 96535.4 | 0.0 | 0.0 | False |
| 2023-03 | 2023 | Mar | 96535.4 | 96535.4 | 0.0 | 0.0 | False |
| 2023-04 | 2023 | Apr | 96535.4 | 97397.16 | 861.77 | 0.89 | False |
| 2023-05 | 2023 | May | 97397.16 | 98519.52 | 1122.36 | 1.15 | False |
| 2023-06 | 2023 | Jun | 98519.52 | 100345.06 | 1825.54 | 1.85 | False |
| 2023-07 | 2023 | Jul | 100345.06 | 103510.16 | 3165.1 | 3.15 | False |
| 2023-08 | 2023 | Aug | 103510.16 | 99364.79 | -4145.37 | -4.0 | False |
| 2023-09 | 2023 | Sep | 99364.79 | 99364.79 | 0.0 | 0.0 | False |
| 2023-10 | 2023 | Oct | 99364.79 | 99364.79 | 0.0 | 0.0 | False |
| 2023-11 | 2023 | Nov | 99364.79 | 98795.15 | -569.64 | -0.57 | False |
| 2023-12 | 2023 | Dec | 98795.15 | 105458.55 | 6663.4 | 6.74 | False |
| 2024-01 | 2024 | Jan | 105458.55 | 111383.55 | 5925.01 | 5.62 | False |
| 2024-02 | 2024 | Feb | 111383.55 | 112970.64 | 1587.09 | 1.42 | False |
| 2024-03 | 2024 | Mar | 112970.64 | 114133.96 | 1163.32 | 1.03 | False |
| 2024-04 | 2024 | Apr | 114133.96 | 113258.57 | -875.39 | -0.77 | False |
| 2024-05 | 2024 | May | 113258.57 | 110790.37 | -2468.2 | -2.18 | False |
| 2024-06 | 2024 | Jun | 110790.37 | 112351.65 | 1561.29 | 1.41 | False |
| 2024-07 | 2024 | Jul | 112351.65 | 110455.32 | -1896.34 | -1.69 | False |
| 2024-08 | 2024 | Aug | 110455.32 | 108628.03 | -1827.28 | -1.65 | False |
| 2024-09 | 2024 | Sep | 108628.03 | 108628.03 | 0.0 | 0.0 | False |
| 2024-10 | 2024 | Oct | 108628.03 | 108628.03 | 0.0 | 0.0 | False |
| 2024-11 | 2024 | Nov | 108628.03 | 108628.03 | 0.0 | 0.0 | False |
| 2024-12 | 2024 | Dec | 108628.03 | 108628.03 | 0.0 | 0.0 | False |
| 2025-01 | 2025 | Jan | 108628.03 | 106473.58 | -2154.46 | -1.98 | False |
| 2025-02 | 2025 | Feb | 106473.58 | 106473.58 | 0.0 | 0.0 | False |
| 2025-03 | 2025 | Mar | 106473.58 | 106473.58 | 0.0 | 0.0 | False |

### Final Test

Monthly target reached in 0 of 22 months. Worst trade loss 1.999% of entry equity. Trades exceeding planned risk 0.

| Period | Year | Month | StartEquity | EndEquity | PnL_INR | ReturnPct | Target hit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-03 | 2025 | Mar | 100000.0 | 100000.0 | 0.0 | 0.0 | False |
| 2025-04 | 2025 | Apr | 100000.0 | 100000.0 | 0.0 | 0.0 | False |
| 2025-05 | 2025 | May | 100000.0 | 99579.67 | -420.33 | -0.42 | False |
| 2025-06 | 2025 | Jun | 99579.67 | 102108.23 | 2528.56 | 2.54 | False |
| 2025-07 | 2025 | Jul | 102108.23 | 99673.63 | -2434.6 | -2.38 | False |
| 2025-08 | 2025 | Aug | 99673.63 | 99673.63 | 0.0 | 0.0 | False |
| 2025-09 | 2025 | Sep | 99673.63 | 99673.63 | 0.0 | 0.0 | False |
| 2025-10 | 2025 | Oct | 99673.63 | 100383.04 | 709.4 | 0.71 | False |
| 2025-11 | 2025 | Nov | 100383.04 | 103935.01 | 3551.97 | 3.54 | False |
| 2025-12 | 2025 | Dec | 103935.01 | 104062.02 | 127.02 | 0.12 | False |
| 2026-01 | 2026 | Jan | 104062.02 | 99349.55 | -4712.47 | -4.53 | False |
| 2026-02 | 2026 | Feb | 99349.55 | 99349.55 | 0.0 | 0.0 | False |
| 2026-03 | 2026 | Mar | 99349.55 | 99349.55 | 0.0 | 0.0 | False |
| 2026-04 | 2026 | Apr | 99349.55 | 99349.55 | 0.0 | 0.0 | False |
| 2026-05 | 2026 | May | 99349.55 | 97363.38 | -1986.17 | -2.0 | False |
| 2026-06 | 2026 | Jun | 97363.38 | 97363.38 | 0.0 | 0.0 | False |
| 2026-07 | 2026 | Jul | 97363.38 | 97363.38 | 0.0 | 0.0 | False |
| 2026-08 | 2026 | Aug | 97363.38 | 97363.38 | 0.0 | 0.0 | False |
| 2026-09 | 2026 | Sep | 97363.38 | 97363.38 | 0.0 | 0.0 | False |
| 2026-10 | 2026 | Oct | 97363.38 | 97363.38 | 0.0 | 0.0 | False |
| 2026-11 | 2026 | Nov | 97363.38 | 98970.95 | 1607.57 | 1.65 | False |
| 2026-12 | 2026 | Dec | 98970.95 | 95418.92 | -3552.03 | -3.59 | False |
