"""Automated unit and integration tests for src/data_loader.py."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DEFAULT_RAW_CSV,
    DEFAULT_SYMBOL,
    DataValidationError,
    apply_corporate_action_adjustment,
    download_stock_data,
    filter_completed_sessions,
    flatten_yfinance_columns,
    load_and_prepare_dataset,
    load_csv_data,
    preprocess_stock_data,
    split_time_series,
)

IST = ZoneInfo("Asia/Kolkata")


def _sample_ohlcv(rows: int = 10, start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=rows)
    base = np.linspace(100.0, 100.0 + rows - 1, rows)
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": base,
            "High": base + 2.0,
            "Low": base - 2.0,
            "Close": base + 0.5,
            "Adj Close": (base + 0.5) * 0.98,
            "Volume": np.full(rows, 1_000_000),
        }
    )


# ---------------------------------------------------------------------------
# MultiIndex flattening
# ---------------------------------------------------------------------------
def test_flatten_multiindex_price_ticker():
    cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["RELIANCE.NS"]],
        names=["Price", "Ticker"],
    )
    df = pd.DataFrame([[10, 12, 9, 11, 1000]], columns=cols)
    flat = flatten_yfinance_columns(df, symbol="RELIANCE.NS")
    assert list(flat.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_flatten_multiindex_ticker_price_selects_symbol():
    cols = pd.MultiIndex.from_product(
        [["TCS.NS", "RELIANCE.NS"], ["Open", "Close"]],
        names=["Ticker", "Price"],
    )
    df = pd.DataFrame([[3000, 3050, 1200, 1220]], columns=cols)
    flat = flatten_yfinance_columns(df, symbol="RELIANCE.NS")
    assert list(flat.columns) == ["Open", "Close"]
    assert flat["Close"].iloc[0] == 1220


def test_flatten_multiindex_multiple_tickers_without_symbol_raises():
    cols = pd.MultiIndex.from_product(
        [["Open", "Close"], ["TCS.NS", "RELIANCE.NS"]],
        names=["Price", "Ticker"],
    )
    df = pd.DataFrame([[3000, 1200, 3050, 1220]], columns=cols)
    with pytest.raises(DataValidationError, match="multiple tickers"):
        flatten_yfinance_columns(df)


# ---------------------------------------------------------------------------
# CSV loading & error handling
# ---------------------------------------------------------------------------
def test_load_csv_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_csv_data(tmp_path / "does_not_exist.csv")


def test_load_csv_empty_file_raises(tmp_path: Path):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        load_csv_data(empty)


def test_load_csv_headers_only_raises(tmp_path: Path):
    headers = tmp_path / "headers.csv"
    headers.write_text("Date,Open,High,Low,Close,Volume\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="zero data rows"):
        load_csv_data(headers)


def test_load_csv_yfinance_multiindex_format(tmp_path: Path):
    csv_text = "\n".join(
        [
            "Price,Adj Close,Close,High,Low,Open,Volume",
            "Ticker,RELIANCE.NS,RELIANCE.NS,RELIANCE.NS,RELIANCE.NS,RELIANCE.NS,RELIANCE.NS",
            "Date,,,,,,",
            "2024-01-02,1275.0,1300.0,1310.0,1290.0,1295.0,5000000",
            "2024-01-03,1284.8,1310.0,1320.0,1300.0,1302.0,6000000",
        ]
    )
    path = tmp_path / "yf_multi.csv"
    path.write_text(csv_text, encoding="utf-8")
    loaded = load_csv_data(path, symbol="RELIANCE.NS")
    clean, report = preprocess_stock_data(loaded, symbol="RELIANCE.NS")
    assert len(clean) == 2
    assert report["final_checks"]["total_missing_values"] == 0
    assert clean.index.min().strftime("%Y-%m-%d") == "2024-01-02"


def test_load_and_prepare_offline_missing_without_download_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="allow_download=False"):
        load_and_prepare_dataset(csv_path=tmp_path / "missing.csv", allow_download=False)


# ---------------------------------------------------------------------------
# Preprocessing, validation, and corporate-action adjustment
# ---------------------------------------------------------------------------
def test_preprocess_sorts_unsorted_and_deduplicates():
    df = _sample_ohlcv(5)
    # Reverse order and inject duplicate row for 2024-01-03 with updated close
    dup = df.iloc[[2]].copy()
    dup["Close"] = 104.0
    dup["High"] = 105.0
    dup["Adj Close"] = 104.0 * 0.98
    dirty = pd.concat([df.iloc[::-1], dup], ignore_index=True)

    clean, report = preprocess_stock_data(dirty, symbol="TEST.NS")
    assert clean.index.is_monotonic_increasing
    assert clean.index.is_unique
    assert report["raw_issues"]["was_chronologically_sorted"] is False
    assert report["raw_issues"]["duplicate_date_count"] == 1
    assert report["actions_taken"]["duplicates_removed"] == 1
    assert len(clean) == 5
    # Verify keep="last" retained updated record
    assert np.isclose(clean["Raw Close"].loc["2024-01-03"], 104.0)


def test_preprocess_duplicate_strict_raises():
    df = _sample_ohlcv(3)
    dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="Duplicate trading dates"):
        preprocess_stock_data(dirty, drop_duplicates=False)


def test_preprocess_missing_values_handled_or_raised():
    df = _sample_ohlcv(5)
    df.loc[2, "Close"] = np.nan

    clean, report = preprocess_stock_data(df, drop_missing_ohlcv=True)
    assert len(clean) == 4
    assert report["raw_issues"]["total_missing_values"] == 1
    assert report["actions_taken"]["missing_rows_removed"] == 1

    with pytest.raises(DataValidationError, match="Missing OHLCV values"):
        preprocess_stock_data(df, drop_missing_ohlcv=False)


def test_preprocess_missing_required_column_raises():
    df = _sample_ohlcv(3).drop(columns=["Volume"])
    with pytest.raises(DataValidationError, match="Missing required OHLCV columns"):
        preprocess_stock_data(df)


def test_preprocess_invalid_date_raises():
    df = _sample_ohlcv(3)
    df.loc[1, "Date"] = "not-a-real-date"
    with pytest.raises(DataValidationError, match="unparseable date"):
        preprocess_stock_data(df)


def test_preprocess_ohlc_violation_raises():
    df = _sample_ohlcv(3)
    df.loc[1, "High"] = df["Low"].iloc[1] - 5.0
    with pytest.raises(DataValidationError, match="OHLC consistency check failed"):
        preprocess_stock_data(df, strict_ohlc=True)


def test_preprocess_negative_volume_and_non_positive_price_raise():
    df_neg_vol = _sample_ohlcv(3)
    df_neg_vol.loc[0, "Volume"] = -10
    with pytest.raises(DataValidationError, match="Negative trading volume"):
        preprocess_stock_data(df_neg_vol)

    df_bad_price = _sample_ohlcv(3)
    df_bad_price.loc[0, "Open"] = 0.0
    with pytest.raises(DataValidationError, match="Non-positive prices"):
        preprocess_stock_data(df_bad_price)


def test_preprocess_infinite_values_raise():
    df = _sample_ohlcv(3)
    df.loc[0, "Close"] = np.inf
    with pytest.raises(DataValidationError, match="infinite"):
        preprocess_stock_data(df)


def test_filter_completed_sessions_respects_nse_close_ist():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-26", "2026-12-28"]),
            "Close": [100, 101, 102, 103],
        }
    )
    # Before market close on Dec 24 -> drop Dec 24 and future dates
    before_close = datetime(2026, 12, 24, 14, 0, tzinfo=IST)
    kept_before, dropped_before = filter_completed_sessions(df, now_ist=before_close)
    assert [d.strftime("%Y-%m-%d") for d in kept_before["Date"]] == ["2026-12-23"]
    assert dropped_before == ["2026-12-24", "2026-12-26", "2026-12-28"]

    # After market close on Dec 24 -> keep Dec 24, drop future dates
    after_close = datetime(2026, 12, 24, 16, 0, tzinfo=IST)
    kept_after, dropped_after = filter_completed_sessions(df, now_ist=after_close)
    assert [d.strftime("%Y-%m-%d") for d in kept_after["Date"]] == ["2026-12-23", "2026-12-24"]
    assert dropped_after == ["2026-12-26", "2026-12-28"]

    # Special weekend session (e.g., Sat Dec 26) should be preserved once past
    after_weekend = datetime(2026, 12, 27, 10, 0, tzinfo=IST)
    kept_wknd, _ = filter_completed_sessions(df, now_ist=after_weekend)
    assert "2026-12-26" in [d.strftime("%Y-%m-%d") for d in kept_wknd["Date"]]


def test_corporate_action_adjustment_preserves_ohlc_and_volume():
    df = _sample_ohlcv(5)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    df["Adj Close"] = df["Close"] * 0.90  # Simulate 10% cumulative dividend adjustment

    adjusted, info = apply_corporate_action_adjustment(df, adjust_prices=True)
    assert info["adjusted_prices"] is True
    assert np.isclose(info["min_adj_factor"], 0.9)
    assert np.allclose(adjusted["Close"], df["Adj Close"])
    assert np.allclose(adjusted["Open"], df["Open"] * 0.90)
    assert np.allclose(adjusted["Volume"], df["Volume"])
    assert np.allclose(adjusted["Raw Close"], df["Close"])
    assert (adjusted["High"] >= adjusted[["Open", "Close"]].max(axis=1)).all()
    assert (adjusted["Low"] <= adjusted[["Open", "Close"]].min(axis=1)).all()

    unadjusted, unadj_info = apply_corporate_action_adjustment(df, adjust_prices=False)
    assert unadj_info["adjusted_prices"] is False
    assert np.allclose(unadjusted["Close"], df["Close"])


def test_download_empty_response_does_not_fabricate_prices():
    with patch("yfinance.download", return_value=pd.DataFrame()):
        with pytest.raises(DataValidationError, match="No synthetic prices"):
            download_stock_data("INVALID.NS", "2024-01-01", "2024-02-01")


# ---------------------------------------------------------------------------
# Chronological splitting
# ---------------------------------------------------------------------------
def test_split_time_series_is_strictly_chronological_and_non_overlapping():
    raw = _sample_ohlcv(20)
    clean, _ = preprocess_stock_data(raw)
    dev, test, info = split_time_series(clean, train_ratio=0.70)

    assert len(dev) == 14
    assert len(test) == 6
    assert dev.index.max() < test.index.min()
    assert info["shuffled"] is False
    assert info["has_overlap"] is False
    assert info["is_chronological"] is True
    assert dev.index.equals(clean.index[:14])
    assert test.index.equals(clean.index[14:])

    # Mutating copy must not affect source DataFrame
    dev.loc[dev.index[0], "Close"] = -999.0
    assert clean.iloc[0]["Close"] > 0


def test_split_time_series_rejects_bad_ratio():
    clean, _ = preprocess_stock_data(_sample_ohlcv(10))
    with pytest.raises(ValueError, match="train_ratio"):
        split_time_series(clean, train_ratio=1.0)
    with pytest.raises(ValueError, match="train_ratio"):
        split_time_series(clean, train_ratio=0.0)


# ---------------------------------------------------------------------------
# Integration test on actual saved NSE dataset (offline)
# ---------------------------------------------------------------------------
def test_real_reliance_dataset_loads_offline_and_passes_all_checks():
    assert DEFAULT_RAW_CSV.exists(), "Expected saved raw dataset in data/RELIANCE_NS_raw.csv"
    clean, dev, test, qr, si = load_and_prepare_dataset(
        csv_path=DEFAULT_RAW_CSV,
        symbol=DEFAULT_SYMBOL,
        allow_download=False,
        adjust_prices=True,
        drop_zero_volume=True,
        train_ratio=0.70,
    )

    assert qr["source"] == "local_csv"
    assert qr["calendar_span_years"] >= 3.0
    assert qr["final_checks"]["total_missing_values"] == 0
    assert qr["final_checks"]["duplicate_date_count"] == 0
    assert qr["final_checks"]["ohlc_violations_total"] == 0
    assert qr["final_checks"]["negative_volume_rows"] == 0
    assert qr["final_checks"]["zero_volume_rows"] == 0
    assert qr["final_checks"]["is_strictly_chronological"] is True
    assert qr["raw_row_count"] - qr["actions_taken"]["zero_volume_rows_removed"] == len(clean)

    assert si["dev_rows"] + si["test_rows"] == len(clean)
    assert dev.index.max() < test.index.min()
    assert si["has_overlap"] is False
    assert si["shuffled"] is False
    assert 69.0 <= si["dev_pct"] <= 71.0
    assert 29.0 <= si["test_pct"] <= 31.0
