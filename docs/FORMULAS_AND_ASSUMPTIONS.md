# PentaTrade — Mathematical Formulas & Modeling Assumptions

This document specifies every factor formula, normalization rule, decision threshold, risk control, execution assumption, and performance metric implemented in Phases 3 and 4.

> **Causality Rule:** Every indicator and decision on trading session `t` uses only market data with timestamps `<= t`. No centered rolling windows, no `.shift(-k)`, and no full-sample scaling are permitted.

---

## 1. Five-Factor Normalization (`src/factors.py`)

All five factors are normalized to a common scale of **`[-100, +100]`**, where `0.0` is neutral, positive values favor bullish entries, and negative values favor bearish exits / staying out.

### Factor 1 — Moving Averages (Trend) · Default weight: `25%`
- Parameters: `ma_fast = 20`, `ma_slow = 50`, `ma_scale_pct = 5.0`
- Formulas:
  - $\text{SMA}_{\text{fast}, t} = \frac{1}{20}\sum_{i=t-19}^{t} C_i$
  - $\text{SMA}_{\text{slow}, t} = \frac{1}{50}\sum_{i=t-49}^{t} C_i$
  - $\text{spread}_t = \frac{\text{SMA}_{\text{fast}, t} - \text{SMA}_{\text{slow}, t}}{\text{SMA}_{\text{slow}, t}} \times 100$
  - $\text{price\_vs\_slow}_t = \frac{C_t - \text{SMA}_{\text{slow}, t}}{\text{SMA}_{\text{slow}, t}} \times 100$
  - $\text{raw}_t = 0.6 \cdot \text{spread}_t + 0.4 \cdot \text{price\_vs\_slow}_t$
  - $\text{score}_t = 100 \cdot \tanh\!\left(\frac{\text{raw}_t}{5.0}\right)$
- Warm-up: First `49` rows (`NaN`); ready at bar index `49` (50th session).

### Factor 2 — RSI (Momentum) · Default weight: `20%`
- Parameters: `rsi_period = 14` (Wilder smoothing, `alpha = 1/14`)
- Formulas:
  - $\Delta C_t = C_t - C_{t-1}$
  - $G_t = \max(\Delta C_t, 0)$, $L_t = \max(-\Delta C_t, 0)$
  - $\bar{G}_t = \text{EMA}_{\alpha=1/14}(G_t)$, $\bar{L}_t = \text{EMA}_{\alpha=1/14}(L_t)$
  - $\text{RSI}_t = 100 - \frac{100}{1 + \bar{G}_t / \bar{L}_t}$ (with explicit edge cases: `100.0` if $\bar{L}_t = 0, \bar{G}_t > 0$; `50.0` if both `0`)
  - $\text{score}_t = \text{clip}((\text{RSI}_t - 50) \times 2, -100, +100)$
- Assumption: Linear momentum alignment is kept monotonic and beginner-readable; extreme zones (`RSI >= 70` overbought, `RSI <= 30` oversold) are surfaced as explicit text notes in explanations.
- Warm-up: Ready at bar index `14` (15th session).

### Factor 3 — MACD (Trend Strength) · Default weight: `25%`
- Parameters: `macd_fast = 12`, `macd_slow = 26`, `macd_signal = 9`, `macd_scale_pct = 2.0`
- Formulas:
  - $\text{MACD}_t = \text{EMA}_{12}(C_t) - \text{EMA}_{26}(C_t)$
  - $\text{Signal}_t = \text{EMA}_{9}(\text{MACD}_t)$
  - $\text{Hist}_t = \text{MACD}_t - \text{Signal}_t$
  - $\text{raw}_t = 0.6 \cdot \frac{\text{MACD}_t}{C_t} \times 100 + 0.4 \cdot \left(2 \cdot \frac{\text{Hist}_t}{C_t} \times 100\right)$
  - $\text{score}_t = 100 \cdot \tanh\!\left(\frac{\text{raw}_t}{2.0}\right)$
- Rationale: Normalizing by `Close` makes the score scale-invariant across different share prices.
- Warm-up: Ready at bar index `33` (34th session).

### Factor 4 — ATR (Volatility Regime) · Default weight: `10%`
- Parameters: `atr_period = 14` (Wilder smoothing), `atr_baseline_window = 30`, `atr_ratio_scale = 0.50`
- Formulas:
  - $\text{TR}_t = \max(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|)$
  - $\text{ATR}_t = \text{EMA}_{\alpha=1/14}(\text{TR}_t)$
  - $\text{ATR\%}_t = \frac{\text{ATR}_t}{C_t} \times 100$
  - $\text{vol\_ratio}_t = \frac{\text{ATR\%}_t}{\text{SMA}_{30}(\text{ATR\%})_t}$
  - $\text{score}_t = 100 \cdot \tanh\!\left(\frac{1.0 - \text{vol\_ratio}_t}{0.50}\right)$
- Interpretation: Calm/contracting volatility (`vol_ratio < 1.0`) scores positive (lower whipsaw risk); spiking volatility (`vol_ratio > 1.0`) scores negative.
- Warm-up: Ready at bar index `42` (43rd session).

### Factor 5 — Volume-Weighted Trend Consistency (Custom Factor) · Default weight: `20%`
- Parameters: `vwtc_window = 20`, `rel_vol` clipped to `[0.25, 3.00]`
- Formulas:
  - $d_t = \text{sign}(C_t - C_{t-1}) \in \{-1, 0, +1\}$
  - $v_t = \text{clip}\!\left(\frac{V_t}{\text{SMA}_{20}(V)_t},\ 0.25,\ 3.00\right)$
  - $\text{consistency}_t = \frac{\sum_{i=t-19}^{t} d_i \cdot v_i}{\sum_{i=t-19}^{t} v_i} \in [-1, +1]$
  - $\text{score}_t = \text{clip}(\text{consistency}_t \times 100, -100, +100)$
- Rationale: Rewards steady directional closes confirmed by healthy volume while capping single-day freak volume spikes (`3.0x`) so one news bar cannot dominate the entire 20-day window.
- Warm-up: Ready at bar index `38` (39th session).

### Combined Warm-Up Handling
- `factors_ready = True` starting at bar index **`49`** (50th session).
- On rows `0..48` (`is_warmup = True`), `composite_score` is `NaN`, `decision` is `"STAY OUT"`, and the explanation states the warm-up status explicitly.

---

## 2. Decision Engine (`src/decision_engine.py`)

- Weights must contain **exactly** the 5 factors, be non-negative and finite, and sum to **`100.0%`**.
- Weighted contribution:
  $$\text{contrib}_k = \text{score}_k \times \frac{w_k}{100}$$
- Composite score:
  $$\text{composite}_t = \sum_{k=1}^{5} \text{contrib}_{k, t} \in [-100, +100]$$
- Decision rules (defaults: `buy_threshold = +20.0`, `sell_threshold = -20.0`):
  - `BUY` if ready and `composite_t >= buy_threshold`
  - `SELL` if ready and `composite_t <= sell_threshold`
  - `STAY OUT` otherwise (or during warm-up)

---

## 3. Risk Management & Execution Assumptions (`src/risk_manager.py`, `src/backtester.py`)

| Control | Default | Behavior |
|---|---|---|
| Starting capital | `₹100,000` | Simulated cash balance; long-only, no leverage or shorting. |
| Transaction cost | `0.10%` per side | Approximates NSE delivery brokerage, STT, GST, exchange & stamp charges. |
| Slippage | `0.05%` per side | Buys fill at `raw * (1 + 0.0005)`; sells fill at `raw * (1 - 0.0005)`. |
| Next-session execution | Always enforced | Signal computed at close `t` executes no earlier than open `t+1`. |
| Stop-loss | Tighter of `-5.0%` fixed or `2.0 × ATR[t]` | Anchored to actual execution fill price using causal `ATR[t]` (never `ATR[t+1]`). |
| Take-profit | `+12.0%` (optional) | Check opening gaps first. Stop wins an ambiguous intraday tie. |
| Gap handling | Open fill | If a bar opens beyond stop-loss or take-profit, fill occurs at bar `Open` (with slippage). |
| Max risk per trade | `2.0%` of equity | Integer shares = `min(risk_shares, max_alloc_shares (95%), cash_shares)`. |
| Max overall drawdown | `15.0%` from peak | Once breached, halts new entries permanently and exits any open position at next open. |
| Monthly profit target | `+8.0%` (optional) | Once reached within a calendar month, pauses new BUY entries until next month; protective stops & SELL signals still execute. |
| End-of-period open trade | Scheduled sale | Both portfolios sell at the observed final close with fees and slippage. |

---

## 4. Performance Metrics (`src/metrics.py`)

- **Total Return (%)**: `(final_equity / initial_capital - 1) × 100`
- **CAGR (%)**: `(final_equity / initial_capital)^(1 / years) - 1` where `years = calendar_days / 365.25`
- **Annualized Volatility (%)**: `std(daily_returns) × sqrt(252) × 100`
- **Sharpe Ratio**: `(mean(daily_excess_return) / std(daily_returns)) × sqrt(252)` with default `risk_free_rate = 6.0%` p.a. (India T-bill proxy)
- **Sortino Ratio**: Uses downside deviation of negative excess returns relative to the same daily risk-free rate.
- **Max Drawdown (%) & Duration**: Largest peak-to-trough drop and longest consecutive underwater session streak.
- **Win Rate (%)**: `winning_trades / total_closed_trades × 100`
- **Profit Factor**: `gross_profit / abs(gross_loss)` (reported as `∞` if `gross_loss == 0` and `gross_profit > 0`).
- **Buy-and-Hold Benchmark**: Enters at the first post-warm-up execution open using identical starting capital, transaction cost, and slippage.

---

## 5. Audited conventions

RSI and ATR use the arithmetic mean of the first 14 changes or ranges, then update with weight 1/14. First true range equals high minus low. Zero ATR baseline scores neutral. MACD uses recursive EMAs seeded at the first available value. The first eligible signal is session 50 and earliest execution is session 51 in each partition.

Risk per share equals entry fill times (1 + fee) minus stop times (1 - slippage) times (1 - fee). Floor each quantity independently. Skip an order when slippage puts its stop at or above the open. A gap can exceed intended risk. At a queued sell the open determines execution even when it crosses a protective level. A monthly pause is checked on the execution date, so it resets before the first open of a new month.

Closing equity equals cash plus shares times adjusted close. Peak drawdown uses daily closing equity including initial capital. Holding sessions count overnights. Returns, exposure and ratios include warm-up cash days. Display rounding occurs after calculations. See [regenerated results](../reports/PentaTrade_Backtest_Report.md).
