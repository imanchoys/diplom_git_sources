from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

REQUIRED_FIELDS = ("pres", "temp", "psal")
OPTIONAL_FIELDS = ("lat", "lon", "juld", "profile_id")
CANONICAL_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "pres": (
        "pres",
        "pressure",
        "pressure_dbar",
        "press",
        "depth",
        "depth_m",
        "depth_db",
        "pres_adjusted",
    ),
    "temp": (
        "temp",
        "temperature",
        "temp_c",
        "temperature_c",
        "temperature_deg_c",
        "thetao",
        "temp_adjusted",
    ),
    "psal": (
        "psal",
        "salinity",
        "practical_salinity",
        "salt",
        "sal",
        "psal_adjusted",
    ),
    "lat": ("lat", "latitude", "y_lat", "nav_lat"),
    "lon": ("lon", "longitude", "x_lon", "nav_lon"),
    "juld": (
        "juld",
        "time",
        "datetime",
        "timestamp",
        "date",
        "profile_time",
        "observation_time",
        "julianday",
    ),
    "profile_id": (
        "profile_id",
        "profile",
        "profileid",
        "cast_id",
        "station_id",
        "station",
        "sample_id",
        "cycle_profile",
    ),
}

NUMERIC_FIELDS = ("pres", "temp", "psal", "lat", "lon", "juld")
PRESSURE_SOFT_CLIP_LOWER = -5.0
PHYSICAL_RANGES: dict[str, tuple[float, float]] = {
    "pres": (0.0, 12000.0),
    "temp": (-2.5, 40.0),
    "psal": (0.0, 45.0),
    "lat": (-90.0, 90.0),
    "lon": (-180.0, 360.0),
}


@dataclass(frozen=True)
class ColumnDetectionResult:
    mapping: dict[str, str | None]
    confidence: dict[str, float]
    manual_mapping_required: bool
    missing_required: list[str]
    available_columns: list[str]
    suggestions: dict[str, list[str]]


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    stats: dict[str, Any]


@dataclass(frozen=True)
class UserTableLoadResult:
    raw_df: pd.DataFrame
    prepared_df: pd.DataFrame
    detection: ColumnDetectionResult
    validation: ValidationResult
    manual_mapping: dict[str, Any] | None
    source_name: str
    file_type: str


def _normalize_name(name: Any) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-./()]+", "_", text)
    text = re.sub(r"[^a-z0-9_]+", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _rewind_if_possible(source: Any) -> None:
    if hasattr(source, "seek"):
        try:
            source.seek(0)
        except Exception:
            pass


def _resolve_input_reference(source: Any, filename: str | None = None) -> tuple[Any, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path, filename or path.name

    if isinstance(source, bytes):
        return BytesIO(source), filename or "uploaded.bin"

    if hasattr(source, "getvalue"):
        _rewind_if_possible(source)
        return source, filename or getattr(source, "name", "uploaded.bin")

    if hasattr(source, "read"):
        _rewind_if_possible(source)
        return source, filename or getattr(source, "name", "uploaded.bin")

    raise TypeError("Unsupported input source type. Expected path, bytes, or file-like object.")


def _read_delimited_table(source_ref: Any, suffix: str) -> pd.DataFrame:
    attempts: list[dict[str, Any]] = []
    if suffix == ".csv":
        attempts.extend(
            [
                {"sep": None, "engine": "python"},
                {"sep": ","},
                {"sep": ";"},
                {"sep": "\t"},
            ]
        )
    else:
        attempts.extend(
            [
                {"sep": None, "engine": "python"},
                {"sep": "\t"},
                {"sep": ";"},
                {"sep": ","},
                {"delim_whitespace": True},
            ]
        )

    last_error: Exception | None = None
    for params in attempts:
        try:
            _rewind_if_possible(source_ref)
            frame = pd.read_csv(source_ref, **params)
            if frame.shape[1] >= 2 or len(frame) > 0:
                return frame
        except Exception as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    raise ValueError("Could not parse delimited table.")


def read_table_to_dataframe(
    source: Any,
    *,
    filename: str | None = None,
    sheet_name: int | str = 0,
) -> tuple[pd.DataFrame, str, str]:
    source_ref, resolved_name = _resolve_input_reference(source, filename=filename)
    suffix = Path(resolved_name).suffix.lower()

    if suffix not in {".txt", ".csv", ".xlsx"}:
        raise ValueError("Unsupported file type. Supported extensions: .txt, .csv, .xlsx")

    if suffix == ".xlsx":
        _rewind_if_possible(source_ref)
        frame = pd.read_excel(source_ref, sheet_name=sheet_name)
    else:
        frame = _read_delimited_table(source_ref, suffix)

    frame = frame.copy()
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame, resolved_name, suffix.lstrip(".")


def detect_table_columns(df: pd.DataFrame) -> ColumnDetectionResult:
    normalized = {_normalize_name(col): col for col in df.columns}
    available_columns = [str(col) for col in df.columns]

    mapping: dict[str, str | None] = {field: None for field in CANONICAL_FIELDS}
    confidence: dict[str, float] = {field: 0.0 for field in CANONICAL_FIELDS}
    suggestions: dict[str, list[str]] = {}

    for field in CANONICAL_FIELDS:
        aliases = tuple(_normalize_name(alias) for alias in COLUMN_ALIASES[field])
        long_aliases = tuple(alias for alias in aliases if len(alias) >= 4)
        scored: list[tuple[float, str]] = []
        for original_col in df.columns:
            normalized_col = _normalize_name(original_col)
            score = 0.0
            if normalized_col == field:
                score = 1.0
            elif normalized_col in aliases:
                score = 0.98
            elif any(normalized_col == alias for alias in aliases):
                score = 0.95
            elif normalized_col.startswith(field):
                score = 0.82
            elif any(normalized_col.startswith(alias) for alias in aliases):
                score = 0.8
            elif field in normalized_col or any(alias in normalized_col for alias in long_aliases):
                score = 0.6
            if score > 0:
                scored.append((score, str(original_col)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        suggestions[field] = [column for _, column in scored[:5]]
        if scored:
            mapping[field] = scored[0][1]
            confidence[field] = float(scored[0][0])

    used_columns: set[str] = set()
    for field in CANONICAL_FIELDS:
        candidate = mapping[field]
        if candidate is None:
            continue
        if candidate in used_columns and field not in {"lat", "lon", "juld", "profile_id"}:
            mapping[field] = None
            confidence[field] = 0.0
        else:
            used_columns.add(candidate)

    missing_required = [
        field
        for field in REQUIRED_FIELDS
        if mapping[field] is None or confidence[field] < 0.8
    ]
    manual_mapping_required = len(missing_required) > 0

    return ColumnDetectionResult(
        mapping=mapping,
        confidence=confidence,
        manual_mapping_required=manual_mapping_required,
        missing_required=missing_required,
        available_columns=available_columns,
        suggestions=suggestions,
    )


def _build_manual_mapping_payload(detection: ColumnDetectionResult) -> dict[str, Any]:
    return {
        "required_fields": list(REQUIRED_FIELDS),
        "optional_fields": list(OPTIONAL_FIELDS),
        "available_columns": detection.available_columns,
        "current_mapping": detection.mapping,
        "suggestions": detection.suggestions,
        "missing_required": detection.missing_required,
    }


def _prepare_dataframe(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    prepared = df.copy()
    for field, column_name in mapping.items():
        if column_name is None or column_name not in prepared.columns:
            continue
        prepared[field] = prepared[column_name]

    for field in NUMERIC_FIELDS:
        if field in prepared.columns:
            prepared[field] = pd.to_numeric(prepared[field], errors="coerce")

    if "pres" in prepared.columns:
        soft_clip_mask = prepared["pres"].notna() & prepared["pres"].lt(0.0) & prepared["pres"].ge(PRESSURE_SOFT_CLIP_LOWER)
        soft_clip_count = int(soft_clip_mask.sum())
        if soft_clip_count > 0:
            prepared.loc[soft_clip_mask, "pres"] = 0.0
        prepared.attrs["pres_soft_clip_count"] = soft_clip_count

    if "profile_id" in prepared.columns:
        prepared["profile_id"] = prepared["profile_id"].astype("string")

    return prepared


def validate_profile_table(
    prepared_df: pd.DataFrame,
    *,
    mapping: dict[str, str | None],
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "row_count": int(len(prepared_df)),
        "invalid_value_counts": {},
        "nonnull_counts": {},
        "pres_soft_clip_count": int(prepared_df.attrs.get("pres_soft_clip_count", 0)),
    }

    for field in REQUIRED_FIELDS:
        mapped_col = mapping.get(field)
        if mapped_col is None:
            errors.append(f"Required column `{field}` was not mapped.")
            continue
        if field not in prepared_df.columns:
            errors.append(f"Prepared DataFrame does not contain canonical column `{field}`.")
            continue
        nonnull_count = int(prepared_df[field].notna().sum())
        stats["nonnull_counts"][field] = nonnull_count
        if nonnull_count == 0:
            errors.append(f"Column `{field}` does not contain any numeric values after parsing.")

    for field in ("lat", "lon", "juld", "profile_id"):
        if field in prepared_df.columns:
            stats["nonnull_counts"][field] = int(prepared_df[field].notna().sum())

    for field, (lower, upper) in PHYSICAL_RANGES.items():
        if field not in prepared_df.columns:
            continue
        finite_mask = prepared_df[field].notna()
        if finite_mask.sum() == 0:
            continue
        invalid_mask = finite_mask & ((prepared_df[field] < lower) | (prepared_df[field] > upper))
        invalid_count = int(invalid_mask.sum())
        stats["invalid_value_counts"][field] = invalid_count
        if invalid_count > 0:
            sample_values = prepared_df.loc[invalid_mask, field].head(3).tolist()
            errors.append(
                f"Column `{field}` contains {invalid_count} values outside [{lower}, {upper}]. "
                f"Examples: {sample_values}"
            )

    if stats["pres_soft_clip_count"] > 0:
        warnings.append(
            f"Pressure values in [{PRESSURE_SOFT_CLIP_LOWER}, 0) were clipped to 0 dbar for {stats['pres_soft_clip_count']} rows."
        )

    if "pres" in prepared_df.columns and prepared_df["pres"].notna().sum() > 1:
        decreasing = int((prepared_df["pres"].dropna().diff() < 0).sum())
        stats["pres_decreasing_steps"] = decreasing
        if decreasing > 0:
            warnings.append(
                "Pressure column is not monotonic in some rows. This is allowed, but the profile may need sorting before inference."
            )

    if len(prepared_df) == 0:
        errors.append("Input table is empty.")

    is_valid = len(errors) == 0
    return ValidationResult(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
        stats=stats,
    )


def load_and_validate_user_table(
    source: Any,
    *,
    filename: str | None = None,
    column_mapping: dict[str, str] | None = None,
    sheet_name: int | str = 0,
) -> UserTableLoadResult:
    raw_df, source_name, file_type = read_table_to_dataframe(
        source,
        filename=filename,
        sheet_name=sheet_name,
    )
    detection = detect_table_columns(raw_df)

    mapping = detection.mapping.copy()
    if column_mapping:
        for field, column_name in column_mapping.items():
            if field in CANONICAL_FIELDS:
                mapping[field] = column_name

    prepared_df = _prepare_dataframe(raw_df, mapping)
    validation = validate_profile_table(prepared_df, mapping=mapping)

    manual_mapping_needed = detection.manual_mapping_required and column_mapping is None
    if column_mapping:
        manual_mapping_needed = any(mapping[field] is None for field in REQUIRED_FIELDS)

    manual_mapping = _build_manual_mapping_payload(
        ColumnDetectionResult(
            mapping=mapping,
            confidence=detection.confidence,
            manual_mapping_required=manual_mapping_needed,
            missing_required=[
                field
                for field in REQUIRED_FIELDS
                if mapping.get(field) is None
            ],
            available_columns=detection.available_columns,
            suggestions=detection.suggestions,
        )
    ) if manual_mapping_needed else None

    return UserTableLoadResult(
        raw_df=raw_df,
        prepared_df=prepared_df,
        detection=ColumnDetectionResult(
            mapping=mapping,
            confidence=detection.confidence,
            manual_mapping_required=manual_mapping_needed,
            missing_required=[
                field
                for field in REQUIRED_FIELDS
                if mapping.get(field) is None
            ],
            available_columns=detection.available_columns,
            suggestions=detection.suggestions,
        ),
        validation=validation,
        manual_mapping=manual_mapping,
        source_name=source_name,
        file_type=file_type,
    )
