from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

OPTIONAL_PROFILE_SUMMARY_COLUMNS: dict[str, tuple[str, ...]] = {
    "mean_temp_c": ("temp", "temperature", "temp_c"),
    "mean_psal": ("psal", "salinity", "sal"),
    "mean_doxy": ("doxy", "oxygen", "o2"),
    "mean_chla": ("chla", "chlorophyll", "chlor_a"),
    "mean_bbp700": ("bbp700", "bbp"),
}


def _to_profile_key(value: Any, index: int) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return f"profile_{index:03d}"
    return str(value)


def _resolve_summary_column(columns: pd.Index, candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    for column in columns:
        normalized = str(column).strip().lower()
        if any(candidate in normalized for candidate in candidates):
            return str(column)
    return None


def _safe_group_mean(group: pd.DataFrame, column_name: str | None) -> float:
    if column_name is None or column_name not in group.columns:
        return np.nan
    series = pd.to_numeric(group[column_name], errors="coerce")
    return float(series.mean()) if series.notna().any() else np.nan


def build_profile_catalog(
    prepared_df: pd.DataFrame,
    *,
    preprocessing_batch: Any | None = None,
) -> pd.DataFrame:
    if prepared_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    coverage_map: dict[str, float] = {}
    valid_levels_map: dict[str, int] = {}
    summary_columns = {
        summary_name: _resolve_summary_column(prepared_df.columns, aliases)
        for summary_name, aliases in OPTIONAL_PROFILE_SUMMARY_COLUMNS.items()
    }

    if preprocessing_batch is not None:
        for profile in preprocessing_batch.profiles:
            coverage_map[str(profile.profile_key)] = float(profile.coverage)
            valid_levels_map[str(profile.profile_key)] = int(profile.valid_level_count)

    if "profile_id" in prepared_df.columns and prepared_df["profile_id"].notna().any():
        groups = prepared_df.groupby("profile_id", sort=False, dropna=False)
    else:
        groups = [(None, prepared_df)]

    for index, (profile_id, group) in enumerate(groups):
        row0 = group.iloc[0]
        profile_key = _to_profile_key(profile_id, index)

        lat = float(row0["lat"]) if "lat" in group.columns and pd.notna(row0["lat"]) else np.nan
        lon = float(row0["lon"]) if "lon" in group.columns and pd.notna(row0["lon"]) else np.nan
        juld = float(row0["juld"]) if "juld" in group.columns and pd.notna(row0["juld"]) else np.nan
        depth_min = float(group["pres"].min()) if "pres" in group.columns and group["pres"].notna().any() else np.nan
        depth_max = float(group["pres"].max()) if "pres" in group.columns and group["pres"].notna().any() else np.nan

        rows.append(
            {
                "profile_id": profile_key,
                "row_count": int(len(group)),
                "lat": lat,
                "lon": lon,
                "juld": juld,
                "has_lat": bool(np.isfinite(lat)),
                "has_lon": bool(np.isfinite(lon)),
                "has_juld": bool(np.isfinite(juld)),
                "has_full_metadata": bool(np.isfinite(lat) and np.isfinite(lon) and np.isfinite(juld)),
                "depth_min_dbar": depth_min,
                "depth_max_dbar": depth_max,
                "depth_span_dbar": float(depth_max - depth_min) if np.isfinite(depth_min) and np.isfinite(depth_max) else np.nan,
                "coverage": coverage_map.get(profile_key, np.nan),
                "valid_level_count": valid_levels_map.get(profile_key, np.nan),
                "mean_temp_c": _safe_group_mean(group, summary_columns["mean_temp_c"]),
                "mean_psal": _safe_group_mean(group, summary_columns["mean_psal"]),
                "mean_doxy": _safe_group_mean(group, summary_columns["mean_doxy"]),
                "mean_chla": _safe_group_mean(group, summary_columns["mean_chla"]),
                "mean_bbp700": _safe_group_mean(group, summary_columns["mean_bbp700"]),
            }
        )

    catalog = pd.DataFrame(rows)
    if not catalog.empty:
        catalog["profile_label"] = catalog["profile_id"].astype(str)
    return catalog
