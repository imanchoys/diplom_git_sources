from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.services.bgc_inference import predict_bgc_for_profile
from app.services.profile_preprocessing import (
    ScientificProfilePreprocessingResult,
    preprocess_scientific_dataframe,
)


@dataclass(frozen=True)
class VerticalStructureSummary:
    summary: dict[str, Any]


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _depth_of_absmax(depth: np.ndarray, values: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    mask = valid_mask & np.isfinite(values) & np.isfinite(depth)
    if not mask.any():
        return np.nan, np.nan
    idx = np.flatnonzero(mask)
    best = idx[int(np.argmax(np.abs(values[idx])))]
    return float(depth[best]), float(values[best])


def _depth_of_min(depth: np.ndarray, values: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    mask = valid_mask & np.isfinite(values) & np.isfinite(depth)
    if not mask.any():
        return np.nan, np.nan
    idx = np.flatnonzero(mask)
    best = idx[int(np.argmin(values[idx]))]
    return float(depth[best]), float(values[best])


def _depth_of_max(depth: np.ndarray, values: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    mask = valid_mask & np.isfinite(values) & np.isfinite(depth)
    if not mask.any():
        return np.nan, np.nan
    idx = np.flatnonzero(mask)
    best = idx[int(np.argmax(values[idx]))]
    return float(depth[best]), float(values[best])


def summarize_vertical_structure_profile(
    profile: ScientificProfilePreprocessingResult,
    *,
    bgc_predictions: pd.DataFrame | None = None,
) -> VerticalStructureSummary:
    valid_levels = profile.valid_mask[:, 0].astype(bool)
    valid_depth = profile.grid[valid_levels]
    valid_temp = profile.x_raw[:, 0]
    valid_psal = profile.x_raw[:, 1]
    temp_grad = profile.gradients[:, 0]
    psal_grad = profile.gradients[:, 1]

    temp_grad_depth, temp_grad_value = _depth_of_absmax(profile.grid, temp_grad, valid_levels)
    psal_grad_depth, psal_grad_value = _depth_of_absmax(profile.grid, psal_grad, valid_levels)

    if valid_levels.any():
        valid_depth_min = float(np.nanmin(valid_depth))
        valid_depth_max = float(np.nanmax(valid_depth))
        valid_depth_span = float(valid_depth_max - valid_depth_min)
        temp_range = float(np.nanmax(valid_temp[valid_levels]) - np.nanmin(valid_temp[valid_levels]))
        psal_range = float(np.nanmax(valid_psal[valid_levels]) - np.nanmin(valid_psal[valid_levels]))
    else:
        valid_depth_min = np.nan
        valid_depth_max = np.nan
        valid_depth_span = np.nan
        temp_range = np.nan
        psal_range = np.nan

    doxy_min_depth = np.nan
    doxy_min_value = np.nan
    chla_max_depth = np.nan
    chla_max_value = np.nan
    bgc_available = False

    if bgc_predictions is not None and not bgc_predictions.empty:
        bgc_valid = bgc_predictions["core_valid"].to_numpy(dtype=int).astype(bool)
        doxy_min_depth, doxy_min_value = _depth_of_min(
            bgc_predictions["pres"].to_numpy(dtype=float),
            bgc_predictions["pred_doxy"].to_numpy(dtype=float),
            bgc_valid,
        )
        chla_max_depth, chla_max_value = _depth_of_max(
            bgc_predictions["pres"].to_numpy(dtype=float),
            bgc_predictions["pred_chla"].to_numpy(dtype=float),
            bgc_valid,
        )
        bgc_available = True

    profile_stability = "strong" if profile.coverage >= 0.70 else "moderate" if profile.coverage >= 0.50 else "limited"

    return VerticalStructureSummary(
        summary={
            "profile_id": profile.profile_key,
            "coverage": float(profile.coverage),
            "valid_level_count": int(profile.valid_level_count),
            "valid_depth_min_dbar": valid_depth_min,
            "valid_depth_max_dbar": valid_depth_max,
            "valid_depth_span_dbar": valid_depth_span,
            "temp_grad_peak_depth_dbar": temp_grad_depth,
            "temp_grad_peak_value": temp_grad_value,
            "psal_grad_peak_depth_dbar": psal_grad_depth,
            "psal_grad_peak_value": psal_grad_value,
            "doxy_min_depth_dbar": doxy_min_depth,
            "doxy_min_value": doxy_min_value,
            "chla_max_depth_dbar": chla_max_depth,
            "chla_max_value": chla_max_value,
            "temp_range_valid": temp_range,
            "psal_range_valid": psal_range,
            "vertical_structure_quality": profile_stability,
            "bgc_available": bool(bgc_available),
        }
    )
def summarize_vertical_structure_batch(
    frame: pd.DataFrame,
    *,
    predictions_by_profile: dict[str, pd.DataFrame | None] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    required = {"pres", "temp", "psal"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    preprocessing_batch = preprocess_scientific_dataframe(frame)
    profile_frames: dict[str, pd.DataFrame] = {}

    if "profile_id" in frame.columns and frame["profile_id"].notna().any():
        for profile_id, group in frame.groupby("profile_id", sort=False, dropna=False):
            key = str(profile_id) if pd.notna(profile_id) else "profile_000"
            profile_frames[key] = group.copy()
    else:
        profile_frames["profile_000"] = frame.copy()

    rows: list[dict[str, Any]] = []
    for profile in preprocessing_batch.profiles:
        group = profile_frames.get(profile.profile_key)
        bgc_predictions = predictions_by_profile.get(profile.profile_key) if predictions_by_profile is not None else None
        if group is not None and predictions_by_profile is None:
            ordered = group.sort_values("pres", kind="stable")
            row0 = ordered.iloc[0]
            try:
                bgc_predictions = predict_bgc_for_profile(
                    pres=ordered["pres"].to_numpy(dtype=float),
                    temp=ordered["temp"].to_numpy(dtype=float),
                    psal=ordered["psal"].to_numpy(dtype=float),
                    lat=row0["lat"] if "lat" in ordered.columns else np.nan,
                    lon=row0["lon"] if "lon" in ordered.columns else np.nan,
                    juld=row0["juld"] if "juld" in ordered.columns else np.nan,
                    profile_id=profile.profile_key,
                )
            except Exception:
                bgc_predictions = None

        rows.append(summarize_vertical_structure_profile(profile, bgc_predictions=bgc_predictions).summary)

    return pd.DataFrame(rows)
