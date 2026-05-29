from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from app.config import IMPUTATION_ARTIFACTS_DIR, LEGACY_BGC_SUPPORT_PATH, LEGACY_GAPFILL_EXPORT_DIR

REFERENCE_DATE = pd.Timestamp("1950-01-01")
VALUE_BOUNDS = {
    "temp": (-2.5, 40.0),
    "psal": (2.0, 42.0),
}
FALLBACK_GRID = np.arange(0.0, 2000.0 + 1e-9, 10.0, dtype=np.float32)
REQUIRED_COLUMNS = ("pres", "temp", "psal")


@dataclass(frozen=True)
class ScientificProfilePreprocessingResult:
    profile_key: str
    source_row_count: int
    lat: float
    lon: float
    juld: float
    profile_datetime: pd.Timestamp
    grid: np.ndarray
    x_raw: np.ndarray
    valid_mask: np.ndarray
    coverage: float
    valid_level_count: int
    gradients: np.ndarray
    meta_features: np.ndarray


@dataclass(frozen=True)
class ScientificPreprocessingBatchResult:
    grid: np.ndarray
    profiles: tuple[ScientificProfilePreprocessingResult, ...]
    summary: dict[str, Any]


def _to_float_array(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"`{name}` must be a 1D sequence.")
    return arr


def _maybe_scalar(value: Any, default: float = np.nan) -> float:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _compute_vertical_gradient(values: np.ndarray, depth_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(values, dtype=np.float32)
    finite = valid_mask & np.isfinite(values)
    if finite.sum() >= 3:
        idx = np.flatnonzero(finite)
        grad_vals = np.gradient(values[idx].astype(np.float32), depth_grid[idx].astype(np.float32))
        grad[idx] = grad_vals.astype(np.float32)
    return grad


@lru_cache(maxsize=1)
def _load_legacy_support() -> ModuleType:
    spec = importlib.util.spec_from_file_location("legacy_bgc_support_preprocessing", LEGACY_BGC_SUPPORT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load legacy support module from {LEGACY_BGC_SUPPORT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_grid_from_npz(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path) as npz:
        for key in ("grid", "depth"):
            if key in npz:
                return np.asarray(npz[key], dtype=np.float32)
    return None


@lru_cache(maxsize=1)
def resolve_preprocessing_grid() -> np.ndarray:
    candidate_paths = [
        IMPUTATION_ARTIFACTS_DIR / "gapfill_preprocessing.npz",
        LEGACY_GAPFILL_EXPORT_DIR / "gapfill_preprocessing.npz",
    ]
    for path in candidate_paths:
        grid = _load_grid_from_npz(path)
        if grid is not None:
            return grid

    candidate_scalers = [
        Path("legacy") / "bgc_artifacts" / "bgc_scalers_p5000_f6000.npz",
        Path("legacy") / "bgc_artifacts" / "bgc_scalers.npz",
    ]
    root_dir = LEGACY_BGC_SUPPORT_PATH.parents[1]
    for relative_path in candidate_scalers:
        grid = _load_grid_from_npz(root_dir / relative_path)
        if grid is not None:
            return grid

    return FALLBACK_GRID.copy()


def preprocess_scientific_profile(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    lat: float = np.nan,
    lon: float = np.nan,
    juld: float = np.nan,
    profile_key: str = "profile_000",
    grid: np.ndarray | None = None,
) -> ScientificProfilePreprocessingResult:
    support = _load_legacy_support()
    target_grid = np.asarray(grid, dtype=np.float32) if grid is not None else resolve_preprocessing_grid()

    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    if not (len(pres_arr) == len(temp_arr) == len(psal_arr)):
        raise ValueError("`pres`, `temp` and `psal` must have equal lengths.")

    temp_g, temp_range = support.resample_profile_1d(
        pres_arr,
        temp_arr,
        target_grid,
        "temp",
        VALUE_BOUNDS,
        min_points=6,
    )
    psal_g, psal_range = support.resample_profile_1d(
        pres_arr,
        psal_arr,
        target_grid,
        "psal",
        VALUE_BOUNDS,
        min_points=6,
    )
    valid_levels = temp_range & psal_range & np.isfinite(temp_g) & np.isfinite(psal_g)
    valid_mask = np.repeat(valid_levels[:, None], 2, axis=1).astype(bool)
    x_raw = np.stack([temp_g, psal_g], axis=-1).astype(np.float32)
    gradients = np.stack(
        [
            _compute_vertical_gradient(temp_g, target_grid, valid_levels),
            _compute_vertical_gradient(psal_g, target_grid, valid_levels),
        ],
        axis=-1,
    ).astype(np.float32)

    lat_value = _maybe_scalar(lat)
    lon_value = _maybe_scalar(lon)
    juld_value = _maybe_scalar(juld)
    profile_datetime = support.juld_to_datetime(juld_value, REFERENCE_DATE)
    meta_frame = pd.DataFrame(
        [
            {
                "lat": lat_value,
                "lon": lon_value,
                "juld": juld_value,
                "profile_datetime": profile_datetime,
            }
        ]
    )
    meta_features = support.build_meta_features(meta_frame)[0].astype(np.float32)
    valid_level_count = int(valid_levels.sum())
    coverage = float(valid_level_count / len(target_grid)) if len(target_grid) > 0 else 0.0

    return ScientificProfilePreprocessingResult(
        profile_key=str(profile_key),
        source_row_count=int(len(pres_arr)),
        lat=lat_value,
        lon=lon_value,
        juld=juld_value,
        profile_datetime=profile_datetime,
        grid=target_grid.astype(np.float32),
        x_raw=x_raw,
        valid_mask=valid_mask,
        coverage=coverage,
        valid_level_count=valid_level_count,
        gradients=gradients,
        meta_features=meta_features,
    )


def preprocess_scientific_dataframe(
    frame: pd.DataFrame,
    *,
    grid: np.ndarray | None = None,
) -> ScientificPreprocessingBatchResult:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    target_grid = np.asarray(grid, dtype=np.float32) if grid is not None else resolve_preprocessing_grid()
    profiles: list[ScientificProfilePreprocessingResult] = []

    if "profile_id" in frame.columns and frame["profile_id"].notna().any():
        grouped = frame.groupby("profile_id", sort=False, dropna=False)
    else:
        grouped = [(None, frame)]

    for index, (profile_id, group) in enumerate(grouped):
        row0 = group.iloc[0]
        profile_key = str(profile_id) if profile_id is not None and pd.notna(profile_id) else f"profile_{index:03d}"
        profiles.append(
            preprocess_scientific_profile(
                pres=group["pres"].to_numpy(dtype=float),
                temp=group["temp"].to_numpy(dtype=float),
                psal=group["psal"].to_numpy(dtype=float),
                lat=row0["lat"] if "lat" in group.columns else np.nan,
                lon=row0["lon"] if "lon" in group.columns else np.nan,
                juld=row0["juld"] if "juld" in group.columns else np.nan,
                profile_key=profile_key,
                grid=target_grid,
            )
        )

    coverages = [profile.coverage for profile in profiles]
    valid_counts = [profile.valid_level_count for profile in profiles]
    summary = {
        "profile_count": len(profiles),
        "grid_level_count": int(len(target_grid)),
        "mean_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "min_coverage": float(np.min(coverages)) if coverages else 0.0,
        "max_coverage": float(np.max(coverages)) if coverages else 0.0,
        "min_valid_levels": int(np.min(valid_counts)) if valid_counts else 0,
        "max_valid_levels": int(np.max(valid_counts)) if valid_counts else 0,
        "has_lat": bool("lat" in frame.columns and frame["lat"].notna().any()),
        "has_lon": bool("lon" in frame.columns and frame["lon"].notna().any()),
        "has_juld": bool("juld" in frame.columns and frame["juld"].notna().any()),
    }

    return ScientificPreprocessingBatchResult(
        grid=target_grid.astype(np.float32),
        profiles=tuple(profiles),
        summary=summary,
    )
