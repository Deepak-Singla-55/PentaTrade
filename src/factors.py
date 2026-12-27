"""Five causal technical factors normalized to a common [-100, +100] scale.

All calculations are strictly backward-looking (no centered windows, no future
shifts, and no full-sample normalization), preventing future-data leakage.

Factors implemented
-------------------
1. ``ma_trend`` (Moving Averages — Trend)
   Uses fast and slow SMAs and close position relative to slow SMA.
2. ``rsi_momentum`` (RSI — Momentum)
   Wilder-smoothed RSI centered at 50 and scaled linearly to [-100, +100].
3. ``macd_strength`` (MACD — Trend Strength)
   Price-normalized MACD line and histogram mapped smoothly with ``tanh``.
4. ``atr_volatility`` (ATR — Volatility)
   Wilder-smoothed ATR% compared against its causal rolling baseline; calmer
   volatility scores positive, elevated chaotic volatility scores negative.
5. ``volume_trend_consistency`` (Custom Factor)
   Rolling volume-weighted directional consistency of daily closes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FACTOR_KEYS: tuple[str, ...] = (
    "ma_trend",
    "rsi_momentum",
    "macd_strength",
    "atr_volatility",
    "volume_trend_consistency",
)

FACTOR_LABELS: dict[str, str] = {
    "ma_trend": "Moving Averages (Trend)",
    "rsi_momentum": "RSI (Momentum)",
    "macd_strength": "MACD (Trend Strength)",
    "atr_volatility": "ATR (Volatility)",
    "volume_trend_consistency": "Volume-Weighted Trend Consistency",
}

FACTOR_SCORE_COLUMNS: dict[str, str] = {
    key: f"score_{key}" for key in FACTOR_KEYS
}


@dataclass(frozen=True)
class FactorConfig:
    """Configurable parameters for the five causal technical factors."""

    # 1. Moving Averages — Trend
    ma_fast: int = 20
    ma_slow: int = 50
    ma_scale_pct: float = 5.0

    # 2. RSI — Momentum
    rsi_period: int = 14

    # 3. MACD — Trend Strength
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    macd_scale_pct: float = 2.0

    # 4. ATR — Volatility
    atr_period: int = 14
    atr_baseline_window: int = 30
    atr_ratio_scale: float = 0.50

    # 5. Volume-weighted trend consistency (custom)
    vwtc_window: int = 20
    vwtc_rel_vol_min: float = 0.25
    vwtc_rel_vol_max: float = 3.00

    def validate(self) -> None:
        if not all(np.isfinite(v) for v in vars(self).values()):
            raise ValueError("Factor parameters must be finite.")
        if self.ma_fast < 1 or self.ma_slow <= self.ma_fast:
            raise ValueError("Require 1 <= ma_fast < ma_slow.")
        if self.ma_scale_pct <= 0:
            raise ValueError("ma_scale_pct must be > 0.")
        if self.rsi_period < 2:
            raise ValueError("rsi_period must be >= 2.")
        if self.macd_fast < 1 or self.macd_slow <= self.macd_fast or self.macd_signal < 1:
            raise ValueError("Require 1 <= macd_fast < macd_slow and macd_signal >= 1.")
        if self.macd_scale_pct <= 0:
            raise ValueError("macd_scale_pct must be > 0.")
        if self.atr_period < 2 or self.atr_baseline_window < 2:
            raise ValueError("atr_period and atr_baseline_window must be >= 2.")
        if self.atr_ratio_scale <= 0:
            raise ValueError("atr_ratio_scale must be > 0.")
        if self.vwtc_window < 2:
            raise ValueError("vwtc_window must be >= 2.")
        if not (0 < self.vwtc_rel_vol_min < self.vwtc_rel_vol_max):
            raise ValueError("Require 0 < vwtc_rel_vol_min < vwtc_rel_vol_max.")


def validate_ohlcv_input(df: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns for factor calculation: {missing}")
    if df.empty:
        raise ValueError("Cannot compute factors on an empty DataFrame.")
    if not df.index.is_unique or not df.columns.is_unique:
        raise ValueError("Duplicate dates or columns.")
    values = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV must be finite and positive.")
    opening, high, low, close, _ = values.T
    if (high < np.maximum(opening, close)).any() or (low > np.minimum(opening, close)).any():
        raise ValueError("Invalid OHLC range.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Input DataFrame must be sorted chronologically before computing factors.")


def compute_ma_trend(
    close: pd.Series,
    fast_window: int = 20,
    slow_window: int = 50,
    scale_pct: float = 5.0,
) -> pd.DataFrame:
    """Factor 1: Moving Averages — Trend.

    Formula:
        spread_pct = (SMA_fast - SMA_slow) / SMA_slow * 100
        price_vs_slow_pct = (Close - SMA_slow) / SMA_slow * 100
        raw = 0.6 * spread_pct + 0.4 * price_vs_slow_pct
        score = 100 * tanh(raw / scale_pct)
    """
    sma_fast = close.rolling(fast_window, min_periods=fast_window).mean()
    sma_slow = close.rolling(slow_window, min_periods=slow_window).mean()

    spread_pct = ((sma_fast - sma_slow) / sma_slow) * 100.0
    price_vs_slow_pct = ((close - sma_slow) / sma_slow) * 100.0
    raw_signal = 0.6 * spread_pct + 0.4 * price_vs_slow_pct
    score = 100.0 * np.tanh(raw_signal / scale_pct)

    return pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "ma_spread_pct": spread_pct,
            "price_vs_slow_pct": price_vs_slow_pct,
            "score_ma_trend": score,
        },
        index=close.index,
    )


def _wilder(values: pd.Series, period: int) -> pd.Series:
    """Seed with the first complete arithmetic mean, then smooth recursively."""
    data = values.dropna().astype(float)
    if len(data) < period:
        return pd.Series(np.nan, index=values.index)
    seeded = data.iloc[period - 1:].copy()
    seeded.iloc[0] = data.iloc[:period].mean()
    return seeded.ewm(alpha=1 / period, adjust=False).mean().reindex(values.index)


def compute_rsi_momentum(close: pd.Series, period: int = 14) -> pd.DataFrame:
    """Factor 2: RSI — Momentum (Wilder smoothing).

    Formula:
        delta = Close.diff()
        avg_gain = Wilder_RMA(max(delta, 0), period)
        avg_loss = Wilder_RMA(max(-delta, 0), period)
        RSI = 100 - 100 / (1 + avg_gain / avg_loss)  (edge cases handled cleanly)
        score = clip((RSI - 50) * 2, -100, +100)
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Mask the leading NaN from diff() so Wilder EMA starts on actual returns
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)

    rsi = pd.Series(np.nan, index=close.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    loss_zero = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + (avg_gain.loc[normal] / avg_loss.loc[normal])))
    rsi.loc[loss_zero] = 100.0
    rsi.loc[both_zero] = 50.0

    score = ((rsi - 50.0) * 2.0).clip(lower=-100.0, upper=100.0)
    return pd.DataFrame({"rsi": rsi, "score_rsi_momentum": score}, index=close.index)


def compute_macd_strength(
    close: pd.Series,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
    scale_pct: float = 2.0,
) -> pd.DataFrame:
    """Factor 3: MACD — Trend Strength (price-normalized for scale invariance).

    Formula:
        MACD = EMA(fast) - EMA(slow)
        Signal = EMA(MACD, signal)
        Hist = MACD - Signal
        raw = 0.6 * (MACD / Close * 100) + 0.4 * (2 * Hist / Close * 100)
        score = 100 * tanh(raw / scale_pct)
    """
    ema_fast = close.ewm(span=fast_span, min_periods=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, min_periods=slow_span, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_span, min_periods=signal_span, adjust=False).mean()
    macd_hist = macd_line - signal_line

    macd_pct = (macd_line / close) * 100.0
    hist_pct = (macd_hist / close) * 100.0
    raw_signal = 0.6 * macd_pct + 0.4 * (2.0 * hist_pct)
    score = 100.0 * np.tanh(raw_signal / scale_pct)

    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": macd_hist,
            "macd_pct": macd_pct,
            "score_macd_strength": score,
        },
        index=close.index,
    )


def compute_atr_volatility(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    baseline_window: int = 30,
    ratio_scale: float = 0.50,
) -> pd.DataFrame:
    """Factor 4: ATR — Volatility Regime (causal).

    Formula:
        TR = max(High - Low, |High - prev_Close|, |Low - prev_Close|)
        ATR = Wilder_RMA(TR, period)
        ATR% = ATR / Close * 100
        vol_ratio = ATR% / SMA(ATR%, baseline_window)
        score = 100 * tanh((1.0 - vol_ratio) / ratio_scale)

    Interpretation:
        Calm/contracting volatility (vol_ratio < 1) -> positive score (lower whipsaw risk).
        Elevated/spiking volatility (vol_ratio > 1) -> negative score (higher risk).
    """
    prev_close = close.shift(1)
    tr_components = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1, skipna=True)
    atr = _wilder(true_range, period)
    atr_pct = (atr / close) * 100.0
    atr_baseline = atr_pct.rolling(baseline_window, min_periods=baseline_window).mean()

    vol_ratio = (atr_pct / atr_baseline.replace(0.0, np.nan)).mask(atr_baseline == 0, 1.0)
    score = 100.0 * np.tanh((1.0 - vol_ratio) / ratio_scale)

    return pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "atr_vol_ratio": vol_ratio,
            "score_atr_volatility": score,
        },
        index=close.index,
    )


def compute_volume_trend_consistency(
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
    rel_vol_min: float = 0.25,
    rel_vol_max: float = 3.00,
) -> pd.DataFrame:
    """Factor 5 (Custom): Volume-Weighted Trend Consistency.

    Measures whether daily closing price direction is consistently backed by
    relative trading volume over the trailing ``window`` sessions.

    Formula:
        dir_t = sign(Close_t - Close_{t-1}) in {-1, 0, +1}
        rel_vol_t = clip(Volume_t / SMA(Volume, window)_t, rel_vol_min, rel_vol_max)
        consistency_t = sum_{i=t-W+1..t}(dir_i * rel_vol_i) / sum_{i=t-W+1..t}(rel_vol_i)
        score = clip(consistency_t * 100, -100, +100)
    """
    price_diff = close.diff()
    direction = pd.Series(np.sign(price_diff.to_numpy()), index=close.index, dtype=float)
    direction.loc[price_diff.isna()] = np.nan

    avg_vol = volume.rolling(window, min_periods=window).mean()
    rel_vol = (volume / avg_vol.replace(0.0, np.nan)).clip(
        lower=rel_vol_min, upper=rel_vol_max
    )

    weighted_dir = direction * rel_vol
    valid_weight = rel_vol.where(direction.notna(), np.nan)

    rolling_num = weighted_dir.rolling(window, min_periods=window).sum()
    rolling_den = valid_weight.rolling(window, min_periods=window).sum()
    consistency = rolling_num / rolling_den.replace(0.0, np.nan)
    score = (consistency * 100.0).clip(lower=-100.0, upper=100.0)

    return pd.DataFrame(
        {
            "rel_volume": rel_vol,
            "vwtc_raw": consistency,
            "score_volume_trend_consistency": score,
        },
        index=close.index,
    )


def compute_all_factors(
    df: pd.DataFrame, config: FactorConfig | None = None
) -> pd.DataFrame:
    """Compute all five causal factors and return a combined DataFrame.

    Adds ``factors_ready`` (bool) indicating rows where every factor has exited
    its warm-up period and contains a finite normalized score in ``[-100, +100]``.
    """
    cfg = config if config is not None else FactorConfig()
    cfg.validate()
    validate_ohlcv_input(df)

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    f1 = compute_ma_trend(close, cfg.ma_fast, cfg.ma_slow, cfg.ma_scale_pct)
    f2 = compute_rsi_momentum(close, cfg.rsi_period)
    f3 = compute_macd_strength(
        close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal, cfg.macd_scale_pct
    )
    f4 = compute_atr_volatility(
        high, low, close, cfg.atr_period, cfg.atr_baseline_window, cfg.atr_ratio_scale
    )
    f5 = compute_volume_trend_consistency(
        close, volume, cfg.vwtc_window, cfg.vwtc_rel_vol_min, cfg.vwtc_rel_vol_max
    )

    result = pd.concat([f1, f2, f3, f4, f5], axis=1)
    score_cols = [FACTOR_SCORE_COLUMNS[k] for k in FACTOR_KEYS]
    result["factors_ready"] = result[score_cols].notna().all(axis=1)
    return result
