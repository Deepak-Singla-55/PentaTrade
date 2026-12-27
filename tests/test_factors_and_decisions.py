"""Automated unit tests for Phase 3: src/factors.py and src/decision_engine.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_and_prepare_dataset
from src.decision_engine import (
    CONTRIBUTION_COLUMNS,
    DECISION_BUY,
    DECISION_SELL,
    DECISION_STAY_OUT,
    DEFAULT_FACTOR_WEIGHTS,
    DecisionConfig,
    generate_decisions,
    summarize_factor_breakdown,
    validate_weights,
)
from src.factors import (
    FACTOR_KEYS,
    FACTOR_SCORE_COLUMNS,
    FactorConfig,
    compute_all_factors,
    compute_rsi_momentum,
)


def _make_ohlcv(close_values: np.ndarray, volume_values: np.ndarray | None = None, spread: float = 1.5) -> pd.DataFrame:
    n = len(close_values)
    dates = pd.bdate_range("2023-01-02", periods=n, name="Date")
    vol = np.full(n, 1_000_000.0) if volume_values is None else volume_values.astype(float)
    return pd.DataFrame(
        {
            "Open": close_values - 0.3,
            "High": close_values + spread,
            "Low": np.maximum(close_values - spread, 0.1),
            "Close": close_values,
            "Volume": vol,
        },
        index=dates,
    )


def test_exactly_five_factors_and_bounded_scores():
    assert len(FACTOR_KEYS) == 5
    rng = np.random.default_rng(42)
    closes = 1000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, 160)))
    vols = rng.uniform(500_000, 3_000_000, 160)
    df = _make_ohlcv(closes, vols, spread=12.0)

    factors = compute_all_factors(df)
    ready = factors.loc[factors["factors_ready"]]
    assert len(ready) > 100
    for key in FACTOR_KEYS:
        col = FACTOR_SCORE_COLUMNS[key]
        assert col in factors.columns
        vals = ready[col]
        assert vals.notna().all()
        assert (vals >= -100.0).all() and (vals <= 100.0).all()


def test_warmup_rows_stay_out_with_explicit_explanation():
    closes = np.linspace(100.0, 160.0, 80)
    df = _make_ohlcv(closes)
    dec = generate_decisions(df)

    # Default slow MA is 50 -> first 49 rows (indices 0..48) are warm-up
    warmup = dec.iloc[:49]
    assert warmup["is_warmup"].all()
    assert warmup["composite_score"].isna().all()
    assert (warmup["decision"] == DECISION_STAY_OUT).all()
    assert warmup["explanation"].str.contains("Warm-up period").all()

    # Row 49 (50th session) should be ready
    assert bool(dec["factors_ready"].iloc[49]) is True
    assert pd.notna(dec["composite_score"].iloc[49])


def test_strict_causality_no_future_data_leakage():
    rng = np.random.default_rng(7)
    closes = 500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 140)))
    vols = rng.uniform(200_000, 2_000_000, 140)
    base_df = _make_ohlcv(closes, vols, spread=5.0)

    # Dramatically corrupt all rows strictly after index 90
    cut = 90
    perturbed_df = base_df.copy()
    perturbed_df.loc[perturbed_df.index[cut + 1:], "Open"] *= 10.0
    perturbed_df.loc[perturbed_df.index[cut + 1:], "High"] *= 10.0
    perturbed_df.loc[perturbed_df.index[cut + 1:], "Low"] *= 10.0
    perturbed_df.loc[perturbed_df.index[cut + 1:], "Close"] *= 10.0
    perturbed_df.loc[perturbed_df.index[cut + 1:], "Volume"] *= 50.0

    dec_base = generate_decisions(base_df)
    dec_pert = generate_decisions(perturbed_df)

    pd.testing.assert_frame_equal(dec_base.iloc[: cut + 1], dec_pert.iloc[: cut + 1])


def test_strong_uptrend_buy_and_downtrend_sell():
    up_closes = np.linspace(100.0, 220.0, 120)
    up_dec = generate_decisions(_make_ohlcv(up_closes))
    assert up_dec["decision"].iloc[-1] == DECISION_BUY
    assert up_dec["composite_score"].iloc[-1] > 20.0
    assert "BUY" in up_dec["explanation"].iloc[-1]

    down_closes = np.linspace(220.0, 100.0, 120)
    down_dec = generate_decisions(_make_ohlcv(down_closes))
    assert down_dec["decision"].iloc[-1] == DECISION_SELL
    assert down_dec["composite_score"].iloc[-1] < -20.0
    assert "SELL" in down_dec["explanation"].iloc[-1]


def test_constant_price_series_handles_zero_gain_loss_gracefully():
    closes = np.full(80, 100.0)
    rsi_df = compute_rsi_momentum(pd.Series(closes), period=14)
    assert np.isclose(rsi_df["rsi"].iloc[-1], 50.0)
    assert np.isclose(rsi_df["score_rsi_momentum"].iloc[-1], 0.0)


def test_validate_weights_rules():
    assert sum(validate_weights(DEFAULT_FACTOR_WEIGHTS).values()) == pytest.approx(100.0)

    # Not summing to 100
    bad_sum = dict(DEFAULT_FACTOR_WEIGHTS)
    bad_sum["ma_trend"] = 30.0
    with pytest.raises(ValueError, match="sum to 100.0%"):
        validate_weights(bad_sum)

    # Missing key
    missing = {k: v for k, v in DEFAULT_FACTOR_WEIGHTS.items() if k != "ma_trend"}
    with pytest.raises(ValueError, match="Missing"):
        validate_weights(missing)

    # Extra key
    extra = dict(DEFAULT_FACTOR_WEIGHTS)
    extra["extra_factor"] = 0.0
    with pytest.raises(ValueError, match="Extra"):
        validate_weights(extra)

    # Negative weight
    neg = dict(DEFAULT_FACTOR_WEIGHTS)
    neg["ma_trend"] = -10.0
    neg["rsi_momentum"] = 55.0
    with pytest.raises(ValueError, match="non-negative"):
        validate_weights(neg)


def test_contributions_sum_exactly_to_composite_score():
    rng = np.random.default_rng(123)
    closes = 1200.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, 130)))
    dec = generate_decisions(_make_ohlcv(closes, spread=10.0))

    ready = dec.loc[~dec["is_warmup"]]
    contrib_sum = ready[[CONTRIBUTION_COLUMNS[k] for k in FACTOR_KEYS]].sum(axis=1)
    np.testing.assert_allclose(contrib_sum.to_numpy(), ready["composite_score"].to_numpy(), atol=1e-10)


def test_decision_config_rejects_bad_thresholds():
    with pytest.raises(ValueError, match="sell_threshold < buy_threshold"):
        DecisionConfig(buy_threshold=10.0, sell_threshold=20.0).validate()


def test_summarize_factor_breakdown_on_dev_split():
    _, dev_df, _, _, _ = load_and_prepare_dataset()
    dec = generate_decisions(dev_df)
    summary = summarize_factor_breakdown(dec)
    assert summary["decision"] in {DECISION_BUY, DECISION_SELL, DECISION_STAY_OUT}
    assert len(summary["factors"]) == 5
    assert isinstance(summary["explanation"], str) and len(summary["explanation"]) > 15
    assert FactorConfig().ma_slow == 50
