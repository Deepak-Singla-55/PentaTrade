"""Explainable five-factor decision engine combining normalized scores into BUY/SELL/STAY OUT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.factors import (
    FACTOR_KEYS,
    FACTOR_LABELS,
    FACTOR_SCORE_COLUMNS,
    FactorConfig,
    compute_all_factors,
)

DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    "ma_trend": 25.0,
    "rsi_momentum": 20.0,
    "macd_strength": 25.0,
    "atr_volatility": 10.0,
    "volume_trend_consistency": 20.0,
}

CONTRIBUTION_COLUMNS: dict[str, str] = {
    key: f"contrib_{key}" for key in FACTOR_KEYS
}

DECISION_BUY = "BUY"
DECISION_SELL = "SELL"
DECISION_STAY_OUT = "STAY OUT"


def validate_weights(weights: dict[str, float]) -> dict[str, float]:
    """Validate that weights specify exactly the 5 factors and sum to 100%."""
    if not isinstance(weights, dict):
        raise ValueError("Weights must be provided as a dictionary.")

    expected_keys = set(FACTOR_KEYS)
    provided_keys = set(weights.keys())
    if provided_keys != expected_keys:
        missing = sorted(expected_keys - provided_keys)
        extra = sorted(provided_keys - expected_keys)
        raise ValueError(
            f"Weights must contain exactly the 5 PentaTrade factors. "
            f"Missing: {missing}, Extra: {extra}."
        )

    cleaned: dict[str, float] = {}
    for key in FACTOR_KEYS:
        val = float(weights[key])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Weight for '{key}' must be a finite non-negative number, got {val}.")
        cleaned[key] = val

    total = sum(cleaned.values())
    if not np.isclose(total, 100.0, rtol=0, atol=1e-6):
        raise ValueError(
            f"Factor weights must sum to 100.0%, got {total:.4f}%."
        )

    return cleaned


@dataclass(frozen=True)
class DecisionConfig:
    """Configuration for weighted scoring and decision thresholds."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FACTOR_WEIGHTS))
    buy_threshold: float = 20.0
    sell_threshold: float = -20.0
    factor_config: FactorConfig = field(default_factory=FactorConfig)

    def validate(self) -> dict[str, float]:
        weights = validate_weights(self.weights)
        if not (-100.0 < self.sell_threshold < self.buy_threshold < 100.0):
            raise ValueError(
                "Require -100 < sell_threshold < buy_threshold < 100, "
                f"got sell={self.sell_threshold}, buy={self.buy_threshold}."
            )
        self.factor_config.validate()
        return weights


def _build_row_explanation(
    row: pd.Series,
    weights: dict[str, float],
    buy_threshold: float,
    sell_threshold: float,
) -> str:
    """Generate a concise, transparent human-readable explanation for one session."""
    if not bool(row["factors_ready"]):
        return (
            "STAY OUT — Warm-up period: insufficient historical trading sessions "
            "to compute all five causal indicators."
        )

    decision = str(row["decision"])
    comp = float(row["composite_score"])

    if decision == DECISION_BUY:
        thresh_note = f"{comp:+.1f} >= {buy_threshold:+.1f}"
    elif decision == DECISION_SELL:
        thresh_note = f"{comp:+.1f} <= {sell_threshold:+.1f}"
    else:
        thresh_note = f"{sell_threshold:+.1f} < {comp:+.1f} < {buy_threshold:+.1f}"

    contribs = [
        (key, float(row[CONTRIBUTION_COLUMNS[key]]), float(row[FACTOR_SCORE_COLUMNS[key]]))
        for key in FACTOR_KEYS
    ]
    ranked_pos = sorted([c for c in contribs if c[1] > 0], key=lambda x: x[1], reverse=True)
    ranked_neg = sorted([c for c in contribs if c[1] < 0], key=lambda x: x[1])

    parts = [f"{decision} (score {thresh_note})."]
    if ranked_pos:
        top_pos = ", ".join(
            f"{FACTOR_LABELS[k]} ({c:+.1f} pts, norm {s:+.0f}, wt {weights[k]:.0f}%)"
            for k, c, s in ranked_pos[:2]
        )
        parts.append(f"Support: {top_pos}.")
    if ranked_neg:
        top_neg = ", ".join(
            f"{FACTOR_LABELS[k]} ({c:+.1f} pts, norm {s:+.0f}, wt {weights[k]:.0f}%)"
            for k, c, s in ranked_neg[:2]
        )
        parts.append(f"Drag: {top_neg}.")

    notes: list[str] = []
    rsi_val = row.get("rsi", np.nan)
    if pd.notna(rsi_val):
        if rsi_val >= 70.0:
            notes.append(f"RSI overbought ({rsi_val:.1f})")
        elif rsi_val <= 30.0:
            notes.append(f"RSI oversold ({rsi_val:.1f})")

    vol_ratio = row.get("atr_vol_ratio", np.nan)
    if pd.notna(vol_ratio):
        if vol_ratio >= 1.3:
            notes.append(f"Elevated volatility ({vol_ratio:.2f}x baseline)")
        elif vol_ratio <= 0.75:
            notes.append(f"Low volatility ({vol_ratio:.2f}x baseline)")

    if notes:
        parts.append("Notes: " + "; ".join(notes) + ".")

    return " ".join(parts)


def generate_decisions(
    df: pd.DataFrame, config: DecisionConfig | None = None
) -> pd.DataFrame:
    """Compute all 5 factors, weighted contributions, composite score, and decisions.

    Returns a DataFrame indexed identically to ``df`` containing original OHLCV,
    indicator raw values, normalized scores in ``[-100, +100]``, weighted
    contributions, ``composite_score``, ``decision``, ``is_warmup``, and
    ``explanation``.
    """
    cfg = config if config is not None else DecisionConfig()
    weights = cfg.validate()

    factors_df = compute_all_factors(df, config=cfg.factor_config)
    out = pd.concat([df.copy(), factors_df], axis=1)

    composite = pd.Series(0.0, index=out.index, dtype=float)
    for key in FACTOR_KEYS:
        score_col = FACTOR_SCORE_COLUMNS[key]
        contrib_col = CONTRIBUTION_COLUMNS[key]
        weight_frac = weights[key] / 100.0
        out[contrib_col] = out[score_col] * weight_frac
        composite = composite + out[contrib_col]

    ready = out["factors_ready"]
    out["is_warmup"] = ~ready
    out["composite_score"] = composite.where(ready, np.nan)

    decisions = pd.Series(DECISION_STAY_OUT, index=out.index, dtype=object)
    decisions.loc[ready & (out["composite_score"] >= cfg.buy_threshold)] = DECISION_BUY
    decisions.loc[ready & (out["composite_score"] <= cfg.sell_threshold)] = DECISION_SELL
    out["decision"] = decisions

    # Strongest bullish and bearish contributor names
    strongest_pos: list[str] = []
    strongest_neg: list[str] = []
    for idx in out.index:
        if not bool(ready.loc[idx]):
            strongest_pos.append("N/A (warm-up)")
            strongest_neg.append("N/A (warm-up)")
            continue
        row_vals = {k: float(out[CONTRIBUTION_COLUMNS[k]].loc[idx]) for k in FACTOR_KEYS}
        best_k = max(row_vals, key=lambda k: row_vals[k])
        worst_k = min(row_vals, key=lambda k: row_vals[k])
        strongest_pos.append(FACTOR_LABELS[best_k] if row_vals[best_k] > 0 else "None")
        strongest_neg.append(FACTOR_LABELS[worst_k] if row_vals[worst_k] < 0 else "None")

    out["strongest_bullish_factor"] = strongest_pos
    out["strongest_bearish_factor"] = strongest_neg
    out["explanation"] = [
        _build_row_explanation(out.loc[idx], weights, cfg.buy_threshold, cfg.sell_threshold)
        for idx in out.index
    ]

    return out


def summarize_factor_breakdown(
    decisions_df: pd.DataFrame, date: pd.Timestamp | str | None = None
) -> dict[str, Any]:
    """Return structured per-factor details for a single date (defaults to latest row)."""
    if decisions_df.empty:
        raise ValueError("decisions_df is empty.")

    row = decisions_df.iloc[-1] if date is None else decisions_df.loc[pd.Timestamp(date)]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]

    factors_list = [
        {
            "key": key,
            "label": FACTOR_LABELS[key],
            "score": None if pd.isna(row[FACTOR_SCORE_COLUMNS[key]]) else round(float(row[FACTOR_SCORE_COLUMNS[key]]), 2),
            "contribution": None if pd.isna(row[CONTRIBUTION_COLUMNS[key]]) else round(float(row[CONTRIBUTION_COLUMNS[key]]), 2),
        }
        for key in FACTOR_KEYS
    ]

    return {
        "date": pd.Timestamp(str(row.name)).strftime("%Y-%m-%d"),
        "decision": str(row["decision"]),
        "is_warmup": bool(row["is_warmup"]),
        "composite_score": None if pd.isna(row["composite_score"]) else round(float(row["composite_score"]), 2),
        "explanation": str(row["explanation"]),
        "factors": factors_list,
    }
