"""Historical OHLCV data loading, validation, preprocessing, and chronological splitting.

This module is intentionally offline-first: it loads locally saved CSV datasets
without requiring an internet connection, and optionally downloads completed
daily NSE trading sessions via ``yfinance`` when explicitly requested.

Corporate-action policy
-----------------------
Raw datasets are saved with ``yfinance`` ``auto_adjust=False``, which provides:
- Split/bonus-adjusted ``Open``, ``High``, ``Low``, ``Close``, and ``Volume``.
- Split/bonus- *and* dividend-adjusted ``Adj Close``.

When ``adjust_prices=True`` (the default), all four OHLC columns are scaled
uniformly by ``Adj Close / Close``. Scaling all four prices by the same positive
factor preserves intraday OHLC consistency (``High >= max(Open, Close)``,
``Low <= min(Open, Close)``) while eliminating artificial price drops on
ex-dividend dates. Cash dividends do not alter share counts, so ``Volume`` is
left untouched (it is already split-adjusted by Yahoo Finance).
"""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Project paths and defaults
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_SYMBOL = "RELIANCE.NS"
DEFAULT_START_DATE = "2021-01-01"
DEFAULT_END_DATE = "2026-12-25"  # Exclusive upper bound -> latest completed session 2026-12-24
DEFAULT_RAW_CSV = DEFAULT_DATA_DIR / "RELIANCE_NS_raw.csv"
DEFAULT_SPLIT_RATIO = 0.70

IST = ZoneInfo("Asia/Kolkata")
NSE_MARKET_CLOSE_IST = time(15, 30)

PRICE_COLUMNS = ("Open", "High", "Low", "Close")
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
OPTIONAL_ADJ_COLUMN = "Adj Close"
EXCHANGE_LABEL = "NSE (India)"


class DataValidationError(ValueError):
    """Raised when market data is missing, malformed, or fails validation checks."""


def symbol_to_filename(symbol: str) -> str:
    """Convert a ticker symbol (e.g. 'RELIANCE.NS') into a safe raw CSV filename."""
    safe = symbol.strip().upper().replace(".", "_").replace("/", "_")
    return f"{safe}_raw.csv"


def flatten_yfinance_columns(
    df: pd.DataFrame, symbol: str | None = None
) -> pd.DataFrame:
    """Flatten ``yfinance`` MultiIndex columns into standard single-level column names.

    Handles both common MultiIndex orientations:
    - ``(Price, Ticker)``, e.g. ``('Close', 'RELIANCE.NS')`` (yfinance >= 0.2.50 / 1.x)
    - ``(Ticker, Price)``, e.g. ``('RELIANCE.NS', 'Close')``
    """
    if df.empty and not isinstance(df.columns, pd.MultiIndex):
        return df.copy()

    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        known_fields = {
            "open",
            "high",
            "low",
            "close",
            "adj close",
            "volume",
            "dividends",
            "stock splits",
        }
        level0_vals = {str(v).strip().lower() for v in result.columns.get_level_values(0)}
        level1_vals = {str(v).strip().lower() for v in result.columns.get_level_values(1)}

        if level0_vals & known_fields:
            price_level, ticker_level = 0, 1
        elif level1_vals & known_fields:
            price_level, ticker_level = 1, 0
        else:
            raise DataValidationError(
                f"Unrecognized MultiIndex columns: {list(result.columns)}"
            )

        tickers = sorted(
            {
                str(t).strip()
                for t in result.columns.get_level_values(ticker_level)
                if str(t).strip() != ""
            }
        )
        if len(tickers) > 1:
            if symbol is None:
                raise DataValidationError(
                    f"DataFrame contains multiple tickers {tickers}. "
                    "Pass an explicit `symbol` to select one."
                )
            target = symbol.strip().upper()
            matching = [t for t in tickers if t.upper() == target]
            if not matching:
                raise DataValidationError(
                    f"Requested symbol '{symbol}' not found in MultiIndex tickers: {tickers}"
                )
            selected = matching[0]
            mask = [
                str(t).strip().upper() == selected.upper()
                for t in result.columns.get_level_values(ticker_level)
            ]
            result = result.loc[:, mask]

        result.columns = [
            str(col[price_level]).strip() for col in result.columns.to_list()
        ]
    else:
        result.columns = [str(col).strip() for col in result.columns]

    return result


def _normalize_date_series(values: pd.Series | pd.Index) -> pd.Series:
    """Parse date-like values to timezone-naive normalized timestamps (YYYY-MM-DD)."""
    parsed = pd.to_datetime(values, errors="coerce", utc=False)
    if isinstance(parsed, pd.DatetimeIndex):
        parsed = pd.Series(parsed)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(IST).dt.tz_localize(None)
    return parsed.dt.normalize()


def _extract_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure input data has an explicit ``Date`` column before validation."""
    result = df.copy()
    lower_map = {str(c).strip().lower(): c for c in result.columns}

    if "date" in lower_map:
        col = lower_map["date"]
        if col != "Date":
            result = result.rename(columns={col: "Date"})
    elif "datetime" in lower_map:
        col = lower_map["datetime"]
        result = result.rename(columns={col: "Date"})
    elif isinstance(result.index, pd.DatetimeIndex):
        result = result.reset_index()
        first_col = result.columns[0]
        result = result.rename(columns={first_col: "Date"})
    elif "unnamed: 0" in lower_map:
        result = result.rename(columns={lower_map["unnamed: 0"]: "Date"})
    elif result.index.name and str(result.index.name).strip().lower() in {
        "date",
        "datetime",
    }:
        result = result.reset_index().rename(columns={result.index.name: "Date"})
    else:
        raise DataValidationError(
            "Could not find a 'Date' column or DatetimeIndex in the dataset. "
            f"Available columns: {list(result.columns)}"
        )

    return result


def filter_completed_sessions(
    df: pd.DataFrame, now_ist: datetime | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Exclude future dates and today's NSE session if market has not yet closed.

    Note: Weekend dates are *not* blindly stripped because NSE occasionally
    operates special weekend sessions (e.g., Union Budget day or DR live sessions).
    """
    current = now_ist if now_ist is not None else datetime.now(IST)
    if current.tzinfo is None:
        current = current.replace(tzinfo=IST)
    else:
        current = current.astimezone(IST)

    today_ts = pd.Timestamp(current.date())
    market_closed = current.time() >= NSE_MARKET_CLOSE_IST

    if "Date" in df.columns:
        dates = pd.to_datetime(df["Date"])
        is_completed = dates <= today_ts if market_closed else dates < today_ts
        dropped_dates = sorted(
            {d.strftime("%Y-%m-%d") for d in dates.loc[~is_completed]}
        )
        return df.loc[is_completed].copy(), dropped_dates

    if isinstance(df.index, pd.DatetimeIndex):
        dates = df.index.normalize()
        is_completed = dates <= today_ts if market_closed else dates < today_ts
        dropped_dates = sorted(
            {d.strftime("%Y-%m-%d") for d in dates[~is_completed]}
        )
        return df.loc[is_completed].copy(), dropped_dates

    raise DataValidationError(
        "Cannot filter completed sessions without a 'Date' column or DatetimeIndex."
    )


def download_stock_data(
    symbol: str = DEFAULT_SYMBOL,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = DEFAULT_END_DATE,
    save_path: Path | str | None = None,
    now_ist: datetime | None = None,
) -> pd.DataFrame:
    """Download completed daily OHLCV history from Yahoo Finance via ``yfinance``.

    Uses ``auto_adjust=False`` so that the saved raw CSV preserves both
    split-adjusted OHLC prices and dividend-and-split-adjusted ``Adj Close``.
    Never fabricates data if the download fails or returns empty results.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "The 'yfinance' package is required for downloading historical data. "
            "Install it or load an existing local CSV with load_csv_data()."
        ) from exc

    clean_symbol = symbol.strip().upper()
    if not clean_symbol:
        raise DataValidationError("Ticker symbol cannot be empty.")

    kwargs: dict[str, Any] = {
        "tickers": clean_symbol,
        "start": start_date,
        "interval": "1d",
        "auto_adjust": False,
        "progress": False,
    }
    if end_date is not None:
        kwargs["end"] = end_date

    try:
        raw_df = yf.download(**kwargs)
    except Exception as exc:  # pragma: no cover - network error wrapper
        raise RuntimeError(
            f"Failed to download historical data for '{clean_symbol}' from yfinance: "
            f"{exc}. Load a saved local CSV instead when working offline."
        ) from exc

    if raw_df is None or raw_df.empty:
        raise DataValidationError(
            f"yfinance returned no rows for '{clean_symbol}' "
            f"(start={start_date}, end={end_date}). "
            "Verify the ticker symbol, date range, and internet connectivity. "
            "No synthetic prices have been generated."
        )

    df = flatten_yfinance_columns(raw_df, symbol=clean_symbol)
    df = _extract_date_column(df)
    df["Date"] = _normalize_date_series(df["Date"])
    if df["Date"].isna().any():
        bad_count = int(df["Date"].isna().sum())
        raise DataValidationError(
            f"Downloaded data contains {bad_count} unparseable date entries."
        )

    df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    df, _ = filter_completed_sessions(df, now_ist=now_ist)

    if df.empty:
        raise DataValidationError(
            f"No completed trading sessions remain for '{clean_symbol}' after filtering."
        )

    ordered_cols = ["Date"] + [
        c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns
    ]
    remaining_cols = [c for c in df.columns if c not in ordered_cols]
    df = df[ordered_cols + remaining_cols]

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out_df = df.copy()
        out_df["Date"] = out_df["Date"].dt.strftime("%Y-%m-%d")
        out_df.to_csv(path, index=False)

    return df


def load_csv_data(
    csv_path: Path | str, symbol: str | None = None
) -> pd.DataFrame:
    """Load historical OHLCV data from a local CSV file without internet access.

    Supports both:
    - Standard flat CSV files (``Date,Open,High,Low,Close,Adj Close,Volume``).
    - Raw ``yfinance`` MultiIndex-exported CSVs (``Price`` / ``Ticker`` / ``Date`` rows).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Historical CSV file not found: '{path}'. "
            "Download the dataset first or provide a valid local CSV path."
        )
    if not path.is_file():
        raise DataValidationError(f"Expected a CSV file path, got: '{path}'.")
    if path.stat().st_size == 0:
        raise DataValidationError(f"CSV file is empty: '{path}'.")

    # Peek at first three lines to detect yfinance MultiIndex CSV headers
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            preview_lines = [handle.readline().strip() for _ in range(3)]
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"CSV file '{path}' is not valid UTF-8 text: {exc}"
        ) from exc

    is_yf_multiindex_csv = (
        len(preview_lines) >= 3
        and preview_lines[0].lower().startswith("price,")
        and preview_lines[1].lower().startswith("ticker,")
    )

    try:
        if is_yf_multiindex_csv:
            df = pd.read_csv(path, header=[0, 1], index_col=0)
            df = flatten_yfinance_columns(df, symbol=symbol)
            df = df.reset_index().rename(columns={df.index.name or "index": "Date"})
            # Handle the blank "Date,,," metadata row produced by newer yfinance
            if len(df) > 0 and str(df.iloc[0, 0]).strip().lower() in {"date", ""}:
                df = df.iloc[1:].reset_index(drop=True)
        else:
            df = pd.read_csv(path)
            df = flatten_yfinance_columns(df, symbol=symbol)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"CSV file contains no readable data: '{path}'.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Failed to parse CSV file '{path}': {exc}") from exc

    if df.empty:
        raise DataValidationError(f"CSV file '{path}' contains headers but zero data rows.")

    return df


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common case variations of OHLCV column names."""
    canonical = {
        "date": "Date",
        "datetime": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "adj_close": "Adj Close",
        "adjclose": "Adj Close",
        "volume": "Volume",
    }
    rename_map = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in canonical:
            rename_map[col] = canonical[key]
    return df.rename(columns=rename_map)


def apply_corporate_action_adjustment(
    df: pd.DataFrame, adjust_prices: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Explicitly apply (or skip) dividend/corporate-action adjustment to OHLC prices.

    If ``adjust_prices=True`` and ``Adj Close`` is present:
    - Computes ``Adj Factor = Adj Close / Close``.
    - Preserves original split-adjusted close in ``Raw Close`` for auditability.
    - Scales ``Open``, ``High``, ``Low``, ``Close`` uniformly by ``Adj Factor``.
    - Leaves ``Volume`` unchanged (cash dividends do not alter share counts).
    """
    result = df.copy()
    has_adj_close = OPTIONAL_ADJ_COLUMN in result.columns

    if not adjust_prices:
        return result, {
            "adjusted_prices": False,
            "policy": "split_adjusted_only" if has_adj_close else "as_provided",
            "adj_close_available": has_adj_close,
            "min_adj_factor": None,
            "max_adj_factor": None,
            "description": (
                "Using split/bonus-adjusted nominal OHLC prices without dividend adjustment."
            ),
        }

    if not has_adj_close:
        return result, {
            "adjusted_prices": False,
            "policy": "no_adj_close_column",
            "adj_close_available": False,
            "min_adj_factor": None,
            "max_adj_factor": None,
            "description": (
                "Column 'Adj Close' was not present; OHLC prices were kept as provided. "
                "Verify upstream whether the source CSV is already corporate-action adjusted."
            ),
        }

    close = result["Close"]
    adj_close = result["Adj Close"]
    invalid_mask = close.isna() | adj_close.isna() | (close <= 0) | (adj_close <= 0)
    if invalid_mask.any():
        bad_dates = [
            d.strftime("%Y-%m-%d") for d in result.index[invalid_mask][:10]
        ]
        raise DataValidationError(
            "Cannot compute corporate-action adjustment factor due to non-positive or "
            f"missing Close/Adj Close values on dates: {bad_dates}"
        )

    adj_factor = adj_close / close
    if not np.isfinite(adj_factor.to_numpy(dtype=float)).all():
        raise DataValidationError(
            "Computed corporate-action adjustment factor contains non-finite values."
        )

    result["Raw Close"] = close.copy()
    result["Adj Factor"] = adj_factor
    for col in PRICE_COLUMNS:
        result[col] = result[col] * adj_factor

    return result, {
        "adjusted_prices": True,
        "policy": "total_return_ohlc_scaled_by_adj_close_ratio",
        "adj_close_available": True,
        "min_adj_factor": round(float(adj_factor.min()), 6),
        "max_adj_factor": round(float(adj_factor.max()), 6),
        "description": (
            "OHLC prices scaled uniformly by (Adj Close / Close) so historical prices "
            "reflect splits, bonuses, and dividends without artificial ex-dividend gaps. "
            "Volume is kept split-adjusted without dividend scaling."
        ),
    }


def detect_ohlcv_issues(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect a standardized OHLCV DataFrame (with DatetimeIndex or Date column)."""
    check_df = df.copy()
    dates = (
        check_df.index
        if isinstance(check_df.index, pd.DatetimeIndex)
        else pd.to_datetime(check_df["Date"])
    )

    present_cols = [c for c in [*REQUIRED_COLUMNS, OPTIONAL_ADJ_COLUMN] if c in check_df.columns]
    missing_by_col = {col: int(check_df[col].isna().sum()) for col in present_cols}
    total_missing = int(sum(missing_by_col.values()))

    dup_mask = pd.Series(dates).duplicated(keep=False).to_numpy()
    dup_dates = sorted({d.strftime("%Y-%m-%d") for d in dates[dup_mask]})
    is_sorted = bool(pd.Index(dates).is_monotonic_increasing)

    valid_price_rows = check_df[list(PRICE_COLUMNS)].notna().all(axis=1)
    prices = check_df.loc[valid_price_rows, list(PRICE_COLUMNS)]

    non_positive_prices = int((prices <= 0).any(axis=1).sum())
    infinite_values = int(
        np.isinf(check_df[present_cols].to_numpy(dtype=float, na_value=0.0)).sum()
    )

    # Allow tiny floating-point tolerance (1e-6) for adjusted comparisons
    tol = 1e-6
    high_lt_low = int((prices["High"] + tol < prices["Low"]).sum())
    high_lt_open = int((prices["High"] + tol < prices["Open"]).sum())
    high_lt_close = int((prices["High"] + tol < prices["Close"]).sum())
    low_gt_open = int((prices["Low"] - tol > prices["Open"]).sum())
    low_gt_close = int((prices["Low"] - tol > prices["Close"]).sum())

    vol = check_df["Volume"]
    negative_volume = int((vol.dropna() < 0).sum())
    zero_vol_mask = (vol == 0).fillna(False).to_numpy()
    zero_vol_dates = sorted({d.strftime("%Y-%m-%d") for d in dates[zero_vol_mask]})

    # Informational check: large single-day swings (>15%) to spot unadjusted splits
    close_series = check_df["Close"].dropna()
    abs_returns = close_series.pct_change().abs()
    large_move_mask = (abs_returns > 0.15).fillna(False)
    large_move_dates = [
        d.strftime("%Y-%m-%d") for d in close_series.index[large_move_mask]
    ] if isinstance(close_series.index, pd.DatetimeIndex) else []

    ohlc_violation_count = (
        high_lt_low + high_lt_open + high_lt_close + low_gt_open + low_gt_close
    )

    return {
        "missing_by_column": missing_by_col,
        "total_missing_values": total_missing,
        "duplicate_date_count": int(pd.Series(dates).duplicated(keep="last").sum()),
        "duplicate_dates": dup_dates,
        "was_chronologically_sorted": is_sorted,
        "non_positive_price_rows": non_positive_prices,
        "infinite_values": infinite_values,
        "ohlc_violations": {
            "high_lt_low": high_lt_low,
            "high_lt_open": high_lt_open,
            "high_lt_close": high_lt_close,
            "low_gt_open": low_gt_open,
            "low_gt_close": low_gt_close,
            "total": ohlc_violation_count,
        },
        "negative_volume_rows": negative_volume,
        "zero_volume_rows": int(zero_vol_mask.sum()),
        "zero_volume_dates": zero_vol_dates,
        "large_move_gt_15pct_dates": large_move_dates,
    }


def preprocess_stock_data(
    raw_df: pd.DataFrame,
    adjust_prices: bool = True,
    drop_duplicates: bool = True,
    drop_missing_ohlcv: bool = True,
    drop_zero_volume: bool = True,
    strict_ohlc: bool = True,
    symbol: str | None = None,
    now_ist: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, sort, and optionally corporate-action-adjust OHLCV data.

    Returns
    -------
    clean_df : pd.DataFrame
        Clean DataFrame indexed by a sorted, unique ``DatetimeIndex`` named ``Date``.
    quality_report : dict
        Structured audit summary covering raw issues, actions taken, adjustment
        policy, and final dataset statistics.
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError("Input DataFrame is empty; cannot preprocess data.")

    df = flatten_yfinance_columns(raw_df, symbol=symbol)
    df = _standardize_column_names(df)
    if not df.columns.is_unique:
        raise DataValidationError("Duplicate column names after normalization.")
    df = _extract_date_column(df)

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise DataValidationError(
            f"Missing required OHLCV columns: {missing_required}. "
            f"Available columns: {list(df.columns)}"
        )

    raw_row_count = len(df)

    # Parse and validate dates
    df["Date"] = _normalize_date_series(df["Date"])
    unparseable_dates = int(df["Date"].isna().sum())
    if unparseable_dates > 0:
        raise DataValidationError(
            f"Found {unparseable_dates} invalid or unparseable date values in 'Date'."
        )

    # Convert OHLCV (+ optional Adj Close) to numeric
    numeric_cols: list[str] = list(REQUIRED_COLUMNS)
    if OPTIONAL_ADJ_COLUMN in df.columns:
        numeric_cols.append(OPTIONAL_ADJ_COLUMN)
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Audit raw data before mutations
    raw_issues = detect_ohlcv_issues(df)

    # Chronological sorting (stable mergesort preserves original order on ties)
    df = df.sort_values("Date", kind="mergesort")

    # Duplicate handling (keep latest record for a given trading date)
    duplicates_removed = 0
    if raw_issues["duplicate_date_count"] > 0:
        if drop_duplicates:
            before = len(df)
            df = df.drop_duplicates(subset=["Date"], keep="last")
            duplicates_removed = before - len(df)
        else:
            raise DataValidationError(
                f"Duplicate trading dates detected: {raw_issues['duplicate_dates']}"
            )

    # Exclude future / incomplete intraday sessions
    df, incomplete_dates_removed = filter_completed_sessions(df, now_ist=now_ist)

    # Handle missing values in required columns (plus Adj Close if adjusting)
    cols_required_non_null: list[str] = list(REQUIRED_COLUMNS)
    if adjust_prices and OPTIONAL_ADJ_COLUMN in df.columns:
        cols_required_non_null.append(OPTIONAL_ADJ_COLUMN)

    missing_rows_removed = 0
    missing_row_mask = df[cols_required_non_null].isna().any(axis=1)
    if missing_row_mask.any():
        if drop_missing_ohlcv:
            missing_rows_removed = int(missing_row_mask.sum())
            df = df.loc[~missing_row_mask].copy()
        else:
            missing_dates = [d.strftime("%Y-%m-%d") for d in df.loc[missing_row_mask, "Date"][:10]]
            raise DataValidationError(
                f"Missing OHLCV values found on dates: {missing_dates}"
            )

    if df.empty:
        raise DataValidationError(
            "No valid rows remain after removing incomplete sessions and missing values."
        )

    # Set clean DatetimeIndex
    df = df.set_index("Date")
    df.index = pd.DatetimeIndex(df.index, name="Date")

    # Hard integrity checks on prices and volume
    if np.isinf(df[numeric_cols].to_numpy(dtype=float)).any():
        raise DataValidationError("Dataset contains infinite numeric values.")

    if (df[list(PRICE_COLUMNS)] <= 0).any().any():
        bad_dates = [
            d.strftime("%Y-%m-%d")
            for d in df.index[(df[list(PRICE_COLUMNS)] <= 0).any(axis=1)][:10]
        ]
        raise DataValidationError(
            f"Non-positive prices detected on dates: {bad_dates}"
        )

    if (df["Volume"] < 0).any():
        bad_dates = [
            d.strftime("%Y-%m-%d") for d in df.index[df["Volume"] < 0][:10]
        ]
        raise DataValidationError(
            f"Negative trading volume detected on dates: {bad_dates}"
        )

    # OHLC consistency checks
    post_issues_pre_adj = detect_ohlcv_issues(df)
    if strict_ohlc and post_issues_pre_adj["ohlc_violations"]["total"] > 0:
        raise DataValidationError(
            f"OHLC consistency check failed: {post_issues_pre_adj['ohlc_violations']}"
        )

    # Handle zero-volume placeholder/inactive bars (common Yahoo Finance NSE artifact)
    zero_volume_removed = 0
    zero_volume_removed_dates: list[str] = []
    zero_vol_mask = df["Volume"] == 0
    if zero_vol_mask.any():
        zero_volume_removed_dates = [
            d.strftime("%Y-%m-%d") for d in df.index[zero_vol_mask]
        ]
        if drop_zero_volume:
            zero_volume_removed = int(zero_vol_mask.sum())
            df = df.loc[~zero_vol_mask].copy()

    if df.empty:
        raise DataValidationError(
            "No active trading sessions remain after removing zero-volume rows."
        )

    # Explicit corporate-action adjustment
    df, adjustment_info = apply_corporate_action_adjustment(
        df, adjust_prices=adjust_prices
    )

    # Post-adjustment integrity verification
    final_issues = detect_ohlcv_issues(df)
    if strict_ohlc and final_issues["ohlc_violations"]["total"] > 0:
        raise DataValidationError(
            "OHLC consistency check failed after corporate-action adjustment: "
            f"{final_issues['ohlc_violations']}"
        )

    # Ensure strictly increasing unique chronological index
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise DataValidationError(
            "Processed dataset index is not strictly increasing and unique."
        )

    # Clean column ordering
    preferred_order = [
        "Open",
        "High",
        "Low",
        "Close",
        "Raw Close",
        "Adj Close",
        "Adj Factor",
        "Volume",
    ]
    ordered_cols = [c for c in preferred_order if c in df.columns]
    extra_cols = [c for c in df.columns if c not in ordered_cols]
    df = df[ordered_cols + extra_cols]

    quality_report: dict[str, Any] = {
        "symbol": symbol.strip().upper() if symbol else DEFAULT_SYMBOL,
        "exchange": EXCHANGE_LABEL,
        "raw_row_count": int(raw_row_count),
        "clean_row_count": int(len(df)),
        "start_date": df.index.min().strftime("%Y-%m-%d"),
        "end_date": df.index.max().strftime("%Y-%m-%d"),
        "calendar_span_years": round(
            (df.index.max() - df.index.min()).days / 365.25, 2
        ),
        "raw_issues": raw_issues,
        "actions_taken": {
            "unparseable_dates_found": unparseable_dates,
            "duplicates_removed": duplicates_removed,
            "incomplete_sessions_removed": incomplete_dates_removed,
            "missing_rows_removed": missing_rows_removed,
            "zero_volume_rows_removed": zero_volume_removed,
            "zero_volume_removed_dates": zero_volume_removed_dates,
        },
        "adjustment": adjustment_info,
        "final_checks": {
            "total_missing_values": final_issues["total_missing_values"],
            "duplicate_date_count": final_issues["duplicate_date_count"],
            "ohlc_violations_total": final_issues["ohlc_violations"]["total"],
            "negative_volume_rows": final_issues["negative_volume_rows"],
            "zero_volume_rows": final_issues["zero_volume_rows"],
            "is_strictly_chronological": bool(
                df.index.is_monotonic_increasing and df.index.is_unique
            ),
            "large_move_gt_15pct_dates": final_issues["large_move_gt_15pct_dates"],
        },
    }

    return df, quality_report


def split_time_series(
    df: pd.DataFrame, train_ratio: float = DEFAULT_SPLIT_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a chronological time series into Development (70%) and Final Test (30%).

    Rules enforced:
    - Strictly chronological (never shuffled).
    - Zero date overlap: ``dev_df.index.max() < test_df.index.min()``.
    - Returns independent copies to prevent accidental mutation/leakage.
    """
    if df is None or df.empty:
        raise DataValidationError("Cannot split an empty DataFrame.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataValidationError(
            "split_time_series requires a DataFrame with a DatetimeIndex."
        )
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(
            f"train_ratio must be strictly between 0 and 1, got {train_ratio}."
        )
    if len(df) < 2:
        raise DataValidationError(
            f"Need at least 2 rows to create a dev/test split, got {len(df)}."
        )
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise DataValidationError(
            "DataFrame index must be strictly increasing and unique before splitting."
        )

    split_idx = int(len(df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(df):
        raise DataValidationError(
            f"Split ratio {train_ratio} produced an empty partition for {len(df)} rows."
        )

    dev_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # Leakage guard
    assert dev_df.index.max() < test_df.index.min(), "Chronological leakage detected!"

    total = len(df)
    split_info: dict[str, Any] = {
        "total_rows": int(total),
        "target_train_ratio": float(train_ratio),
        "dev_rows": int(len(dev_df)),
        "dev_pct": round(100.0 * len(dev_df) / total, 2),
        "dev_start": dev_df.index.min().strftime("%Y-%m-%d"),
        "dev_end": dev_df.index.max().strftime("%Y-%m-%d"),
        "test_rows": int(len(test_df)),
        "test_pct": round(100.0 * len(test_df) / total, 2),
        "test_start": test_df.index.min().strftime("%Y-%m-%d"),
        "test_end": test_df.index.max().strftime("%Y-%m-%d"),
        "is_chronological": True,
        "has_overlap": False,
        "shuffled": False,
    }

    return dev_df, test_df, split_info


def load_and_prepare_dataset(
    csv_path: Path | str = DEFAULT_RAW_CSV,
    symbol: str = DEFAULT_SYMBOL,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = DEFAULT_END_DATE,
    allow_download: bool = False,
    adjust_prices: bool = True,
    train_ratio: float = DEFAULT_SPLIT_RATIO,
    drop_zero_volume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """High-level offline-first pipeline returning cleaned data, splits, and reports."""
    path = Path(csv_path)
    if path.exists():
        raw_df = load_csv_data(path, symbol=symbol)
        source = "local_csv"
    elif allow_download:
        raw_df = download_stock_data(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            save_path=path,
        )
        source = "yfinance_download"
    else:
        raise FileNotFoundError(
            f"Local dataset '{path}' not found and allow_download=False. "
            "Run download_stock_data() while online or provide an existing CSV file."
        )

    clean_df, quality_report = preprocess_stock_data(
        raw_df,
        adjust_prices=adjust_prices,
        drop_zero_volume=drop_zero_volume,
        symbol=symbol,
    )
    quality_report["source"] = source
    quality_report["file_path"] = str(path)

    dev_df, test_df, split_info = split_time_series(clean_df, train_ratio=train_ratio)
    return clean_df, dev_df, test_df, quality_report, split_info
