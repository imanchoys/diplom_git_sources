from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from tensorflow import keras

from app.config import LEGACY_BGC_ARTIFACTS_DIR, LEGACY_BGC_SUPPORT_PATH

SEED = 7
REFERENCE_DATE = pd.Timestamp("1950-01-01")
GRID = np.arange(0.0, 2000.0 + 1e-9, 10.0, dtype=np.float32)
TARGET_PARAMS = ("DOXY", "CHLA", "BBP700")
TARGET_KEYS = tuple(param.lower() for param in TARGET_PARAMS)
TARGET_TRANSFORMS = {"DOXY": "identity", "CHLA": "log1p", "BBP700": "log1p"}
VALUE_BOUNDS = {
    "temp": (-2.5, 40.0),
    "psal": (2.0, 42.0),
    "doxy": (0.0, 600.0),
    "chla": (0.0, 50.0),
    "bbp700": (0.0, 0.10),
}
GOOD_QC_FLAGS = frozenset({"1", "2", "5", "8"})
MIN_CORE_POINTS = 24
MIN_TARGET_POINTS = 12
TARGET_PROFILE_LIMIT = 5000
MAX_BGC_FILES = 6000
BBP700_BLEND_ALPHA = 0.4


@dataclass(frozen=True)
class BGCInferenceArtifacts:
    model: Any
    model_path: Path
    scaler_path: Path
    raw_csv_path: Path | None
    baseline_cache_path: Path | None
    artifact_tag: str
    grid: np.ndarray
    core_mu: np.ndarray
    core_sigma: np.ndarray
    grad_mu: np.ndarray
    grad_sigma: np.ndarray
    target_mu: np.ndarray
    target_sigma: np.ndarray
    meta_mu: np.ndarray
    meta_sigma: np.ndarray
    baseline_mean_z: np.ndarray
    target_params: tuple[str, ...]
    target_keys: tuple[str, ...]
    target_transforms: dict[str, str]
    value_bounds: dict[str, tuple[float, float]]
    good_qc_flags: frozenset[str]
    bbp700_blend_alpha: float


def _model_filename(tag: str) -> str:
    return f"bgc_predictor_{tag}.keras" if tag else "bgc_predictor.keras"


def _scaler_filename(tag: str) -> str:
    return f"bgc_scalers_{tag}.npz" if tag else "bgc_scalers.npz"


def _raw_csv_filename(tag: str) -> str:
    return f"df_bgc_raw_{tag}.csv" if tag else "df_bgc_raw.csv"


def _baseline_filename(tag: str) -> str:
    suffix = f"_{tag}" if tag else ""
    return f"bgc_baseline_mean{suffix}.npz"


def _normalize_tag(preferred_tag: str | None) -> tuple[str, ...]:
    candidates: list[str] = []
    if preferred_tag:
        candidates.append(preferred_tag)
    candidates.append("")
    deduped: list[str] = []
    for tag in candidates:
        if tag not in deduped:
            deduped.append(tag)
    return tuple(deduped)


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


@lru_cache(maxsize=1)
def _load_legacy_bgc_support() -> ModuleType:
    spec = importlib.util.spec_from_file_location("legacy_bgc_support", LEGACY_BGC_SUPPORT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load legacy BGC support module from {LEGACY_BGC_SUPPORT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_artifact_paths(preferred_tag: str | None = "p5000_f6000") -> dict[str, Path | str | None]:
    for tag in _normalize_tag(preferred_tag):
        model_path = LEGACY_BGC_ARTIFACTS_DIR / _model_filename(tag)
        scaler_path = LEGACY_BGC_ARTIFACTS_DIR / _scaler_filename(tag)
        if model_path.exists() and scaler_path.exists():
            raw_csv_path = LEGACY_BGC_ARTIFACTS_DIR / _raw_csv_filename(tag)
            baseline_cache_path = LEGACY_BGC_ARTIFACTS_DIR / _baseline_filename(tag)
            return {
                "artifact_tag": tag,
                "model_path": model_path,
                "scaler_path": scaler_path,
                "raw_csv_path": raw_csv_path if raw_csv_path.exists() else None,
                "baseline_cache_path": baseline_cache_path,
            }
    raise FileNotFoundError(
        "BGC model/scaler artifacts were not found in legacy/bgc_artifacts."
    )


def _compute_vertical_gradient(values: np.ndarray, depth_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(values, dtype=np.float32)
    finite = valid_mask & np.isfinite(values)
    if finite.sum() >= 3:
        idx = np.flatnonzero(finite)
        grad_vals = np.gradient(values[idx].astype(np.float32), depth_grid[idx].astype(np.float32))
        grad[idx] = grad_vals.astype(np.float32)
    return grad


def _destandardize_tensor(values_z: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return values_z * sigma[None, None, :] + mu[None, None, :]


def _postprocess_bgc_predictions(
    y_pred: np.ndarray,
    y_baseline: np.ndarray,
    bbp700_blend_alpha: float = BBP700_BLEND_ALPHA,
) -> np.ndarray:
    out = np.asarray(y_pred, dtype=np.float32).copy()
    out[:, :, 0] = np.clip(out[:, :, 0], 0.0, VALUE_BOUNDS["doxy"][1])
    out[:, :, 1] = np.clip(out[:, :, 1], 0.0, VALUE_BOUNDS["chla"][1])
    out[:, :, 2] = np.clip(
        bbp700_blend_alpha * out[:, :, 2] + (1.0 - bbp700_blend_alpha) * y_baseline[:, :, 2],
        0.0,
        VALUE_BOUNDS["bbp700"][1],
    )
    return out


def _build_train_target_mean_z(
    raw_csv_path: Path,
    target_mu: np.ndarray,
    target_sigma: np.ndarray,
    baseline_cache_path: Path | None,
) -> np.ndarray:
    support = _load_legacy_bgc_support()
    usecols = [
        "profile_id",
        "platform_number",
        "cycle_number",
        "lat",
        "lon",
        "juld",
        "pres",
        "temp",
        "psal",
        "doxy",
        "chla",
        "bbp700",
    ]
    df_bgc_raw = pd.read_csv(raw_csv_path, usecols=usecols, low_memory=False)

    target_profiles: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for profile_id, gdf in df_bgc_raw.groupby("profile_id"):
        pres = gdf["pres"].to_numpy(dtype=float)
        temp = gdf["temp"].to_numpy(dtype=float)
        psal = gdf["psal"].to_numpy(dtype=float)

        temp_g, temp_range = support.resample_profile_1d(
            pres, temp, GRID, "temp", VALUE_BOUNDS, min_points=6
        )
        psal_g, psal_range = support.resample_profile_1d(
            pres, psal, GRID, "psal", VALUE_BOUNDS, min_points=6
        )
        core_valid = temp_range & psal_range & np.isfinite(temp_g) & np.isfinite(psal_g)
        if core_valid.sum() < MIN_CORE_POINTS:
            continue

        y_list: list[np.ndarray] = []
        m_list: list[np.ndarray] = []
        enough_target = False
        for key in TARGET_KEYS:
            y_g, y_range = support.resample_profile_1d(
                pres,
                gdf[key].to_numpy(dtype=float),
                GRID,
                key,
                VALUE_BOUNDS,
                min_points=4,
            )
            y_mask = y_range & np.isfinite(y_g)
            y_list.append(y_g)
            m_list.append(y_mask)
            if y_mask.sum() >= MIN_TARGET_POINTS:
                enough_target = True

        if not enough_target:
            continue

        row0 = gdf.iloc[0]
        meta_rows.append(
            {
                "profile_id": str(profile_id),
                "platform_number": str(row0["platform_number"]),
                "cycle_number": int(row0["cycle_number"]) if pd.notna(row0["cycle_number"]) else -1,
                "lat": _maybe_scalar(row0["lat"]),
                "lon": _maybe_scalar(row0["lon"]),
                "juld": _maybe_scalar(row0["juld"]),
                "profile_datetime": support.juld_to_datetime(_maybe_scalar(row0["juld"]), REFERENCE_DATE),
            }
        )
        target_profiles.append(np.stack(y_list, axis=-1).astype(np.float32))
        target_masks.append(np.stack(m_list, axis=-1).astype(bool))

    if not target_profiles:
        raise RuntimeError(
            f"Could not rebuild BGC baseline mean from {raw_csv_path}. No valid profiles remained."
        )

    meta_bgc = pd.DataFrame(meta_rows)
    if len(meta_bgc) > TARGET_PROFILE_LIMIT:
        rng = np.random.default_rng(SEED)
        keep_idx = np.sort(rng.choice(len(meta_bgc), size=TARGET_PROFILE_LIMIT, replace=False))
        target_profiles = [target_profiles[i] for i in keep_idx]
        target_masks = [target_masks[i] for i in keep_idx]
        meta_bgc = meta_bgc.iloc[keep_idx].reset_index(drop=True)

    y_bgc = np.stack(target_profiles, axis=0).astype(np.float32)
    m_bgc = np.stack(target_masks, axis=0).astype(bool)

    train_groups, _, _ = support.split_groups(meta_bgc["platform_number"].to_numpy(), seed=SEED)
    idx_train = meta_bgc.index[
        meta_bgc["platform_number"].astype(str).isin(train_groups)
    ].to_numpy()
    if len(idx_train) == 0:
        raise RuntimeError("No training profiles remained while rebuilding BGC baseline mean.")

    y_train_raw = y_bgc[idx_train]
    m_train = m_bgc[idx_train]
    y_train_tf = support.transform_targets(y_train_raw, list(TARGET_PARAMS), TARGET_TRANSFORMS)
    y_train_z = support.standardize_tensor(np.nan_to_num(y_train_tf, nan=0.0), target_mu, target_sigma)

    train_target_mean_z = np.zeros((1, len(GRID), len(TARGET_PARAMS)), dtype=np.float32)
    for i in range(len(TARGET_PARAMS)):
        denom = np.maximum(m_train[:, :, i].sum(axis=0), 1)
        train_target_mean_z[0, :, i] = (y_train_z[:, :, i] * m_train[:, :, i]).sum(axis=0) / denom

    if baseline_cache_path is not None:
        baseline_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(baseline_cache_path, train_target_mean_z=train_target_mean_z)

    return train_target_mean_z


def _load_or_build_train_target_mean_z(
    raw_csv_path: Path | None,
    target_mu: np.ndarray,
    target_sigma: np.ndarray,
    baseline_cache_path: Path | None,
    *,
    force_recompute: bool,
) -> np.ndarray:
    if baseline_cache_path is not None and baseline_cache_path.exists() and not force_recompute:
        with np.load(baseline_cache_path) as baseline_npz:
            return np.asarray(baseline_npz["train_target_mean_z"], dtype=np.float32)

    if raw_csv_path is None or not raw_csv_path.exists():
        raise FileNotFoundError(
            "BGC baseline cache is missing and matching raw CSV artifact was not found. "
            "Cannot preserve the original BBP700 blending logic."
        )

    return _build_train_target_mean_z(
        raw_csv_path=raw_csv_path,
        target_mu=target_mu,
        target_sigma=target_sigma,
        baseline_cache_path=baseline_cache_path,
    )


@lru_cache(maxsize=2)
def load_bgc_model_and_artifacts(
    preferred_tag: str | None = "p5000_f6000",
    force_recompute_baseline: bool = False,
) -> BGCInferenceArtifacts:
    paths = _resolve_artifact_paths(preferred_tag=preferred_tag)

    with np.load(paths["scaler_path"]) as scaler_npz:
        core_mu = np.asarray(scaler_npz["core_mu"], dtype=np.float32)
        core_sigma = np.asarray(scaler_npz["core_sigma"], dtype=np.float32)
        grad_mu = np.asarray(scaler_npz["grad_mu"], dtype=np.float32)
        grad_sigma = np.asarray(scaler_npz["grad_sigma"], dtype=np.float32)
        target_mu = np.asarray(scaler_npz["target_mu"], dtype=np.float32)
        target_sigma = np.asarray(scaler_npz["target_sigma"], dtype=np.float32)
        meta_mu = np.asarray(scaler_npz["meta_mu"], dtype=np.float32)
        meta_sigma = np.asarray(scaler_npz["meta_sigma"], dtype=np.float32)
        grid = np.asarray(scaler_npz["depth"], dtype=np.float32)

    baseline_mean_z = _load_or_build_train_target_mean_z(
        raw_csv_path=paths["raw_csv_path"],
        target_mu=target_mu,
        target_sigma=target_sigma,
        baseline_cache_path=paths["baseline_cache_path"],
        force_recompute=force_recompute_baseline,
    )
    model = keras.models.load_model(paths["model_path"], compile=False)

    return BGCInferenceArtifacts(
        model=model,
        model_path=Path(paths["model_path"]),
        scaler_path=Path(paths["scaler_path"]),
        raw_csv_path=Path(paths["raw_csv_path"]) if paths["raw_csv_path"] is not None else None,
        baseline_cache_path=Path(paths["baseline_cache_path"]) if paths["baseline_cache_path"] is not None else None,
        artifact_tag=str(paths["artifact_tag"]),
        grid=grid,
        core_mu=core_mu,
        core_sigma=core_sigma,
        grad_mu=grad_mu,
        grad_sigma=grad_sigma,
        target_mu=target_mu,
        target_sigma=target_sigma,
        meta_mu=meta_mu,
        meta_sigma=meta_sigma,
        baseline_mean_z=baseline_mean_z,
        target_params=TARGET_PARAMS,
        target_keys=TARGET_KEYS,
        target_transforms=TARGET_TRANSFORMS.copy(),
        value_bounds=VALUE_BOUNDS.copy(),
        good_qc_flags=GOOD_QC_FLAGS,
        bbp700_blend_alpha=BBP700_BLEND_ALPHA,
    )


def _preprocess_core_profile_for_model(
    pres: np.ndarray,
    temp: np.ndarray,
    psal: np.ndarray,
    lat: float,
    lon: float,
    juld: float,
    artifacts: BGCInferenceArtifacts,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support = _load_legacy_bgc_support()

    temp_g, temp_range = support.resample_profile_1d(
        pres, temp, artifacts.grid, "temp", artifacts.value_bounds, min_points=6
    )
    psal_g, psal_range = support.resample_profile_1d(
        pres, psal, artifacts.grid, "psal", artifacts.value_bounds, min_points=6
    )
    core_valid = temp_range & psal_range & np.isfinite(temp_g) & np.isfinite(psal_g)
    if core_valid.sum() < MIN_CORE_POINTS:
        raise ValueError(
            f"Profile has only {int(core_valid.sum())} valid grid levels after preprocessing; "
            f"at least {MIN_CORE_POINTS} are required."
        )

    x_raw = np.stack([temp_g, psal_g], axis=-1).astype(np.float32)
    x_grad = np.stack(
        [
            _compute_vertical_gradient(temp_g, artifacts.grid, core_valid),
            _compute_vertical_gradient(psal_g, artifacts.grid, core_valid),
        ],
        axis=-1,
    ).astype(np.float32)
    valid_mask = np.repeat(core_valid[:, None], 2, axis=1).astype(np.float32)

    x_z = support.standardize_tensor(x_raw[None, ...], artifacts.core_mu, artifacts.core_sigma)
    x_grad_z = support.standardize_tensor(x_grad[None, ...], artifacts.grad_mu, artifacts.grad_sigma)
    depth = np.broadcast_to((artifacts.grid / artifacts.grid.max())[None, :, None], (1, len(artifacts.grid), 1)).astype(np.float32)
    x_net = np.concatenate([x_z, x_grad_z, valid_mask[None, ...], depth], axis=-1).astype(np.float32)

    dt = support.juld_to_datetime(juld, REFERENCE_DATE)
    doy = float(dt.dayofyear) if pd.notna(dt) else 182.0
    lon_rad = np.deg2rad(lon if np.isfinite(lon) else 0.0)
    doy_angle = 2.0 * np.pi * (doy / 366.0)
    meta = np.array(
        [[
            (lat if np.isfinite(lat) else 0.0) / 90.0,
            np.sin(lon_rad),
            np.cos(lon_rad),
            np.sin(doy_angle),
            np.cos(doy_angle),
        ]],
        dtype=np.float32,
    )
    meta_z = ((meta - artifacts.meta_mu) / artifacts.meta_sigma).astype(np.float32)
    return x_net, meta_z, core_valid.astype(bool), x_raw


def predict_bgc_for_profile(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    lat: float = np.nan,
    lon: float = np.nan,
    juld: float = np.nan,
    platform_number: str | None = None,
    cycle_number: int | None = None,
    profile_id: str | None = None,
    source_kind: str | None = None,
    artifacts: BGCInferenceArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_bgc_model_and_artifacts()
    support = _load_legacy_bgc_support()

    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    if not (len(pres_arr) == len(temp_arr) == len(psal_arr)):
        raise ValueError("`pres`, `temp` and `psal` must have equal lengths.")

    lat_value = _maybe_scalar(lat)
    lon_value = _maybe_scalar(lon)
    juld_value = _maybe_scalar(juld)

    x_net, meta_z, core_valid, x_raw = _preprocess_core_profile_for_model(
        pres=pres_arr,
        temp=temp_arr,
        psal=psal_arr,
        lat=lat_value,
        lon=lon_value,
        juld=juld_value,
        artifacts=bundle,
    )
    pred_z = bundle.model.predict(
        {"profile_input": x_net, "meta_input": meta_z},
        verbose=0,
    )
    pred_tf = _destandardize_tensor(pred_z, bundle.target_mu, bundle.target_sigma)
    pred_raw = support.inverse_transform_targets(pred_tf, list(bundle.target_params), bundle.target_transforms)

    baseline_tf = np.broadcast_to(bundle.baseline_mean_z, pred_z.shape)
    baseline_raw = support.inverse_transform_targets(
        _destandardize_tensor(baseline_tf, bundle.target_mu, bundle.target_sigma),
        list(bundle.target_params),
        bundle.target_transforms,
    )
    pred = _postprocess_bgc_predictions(
        pred_raw,
        baseline_raw,
        bbp700_blend_alpha=bundle.bbp700_blend_alpha,
    )[0]

    out = pd.DataFrame(
        {
            "pres": bundle.grid.astype(np.float32),
            "temp_input": x_raw[:, 0].astype(np.float32),
            "psal_input": x_raw[:, 1].astype(np.float32),
            "core_valid": core_valid.astype(int),
        }
    )
    for idx, name in enumerate(bundle.target_keys):
        out[f"pred_{name}"] = pred[:, idx].astype(np.float32)

    if platform_number is not None:
        out["platform_number"] = str(platform_number)
    if cycle_number is not None:
        out["cycle_number"] = int(cycle_number)
    if profile_id is not None:
        out["profile_id"] = str(profile_id)
    if source_kind is not None:
        out["source_kind"] = str(source_kind)
    out["lat"] = lat_value
    out["lon"] = lon_value
    out["juld"] = juld_value
    return out


def predict_bgc_for_dataframe(
    frame: pd.DataFrame,
    *,
    artifacts: BGCInferenceArtifacts | None = None,
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    required = {"pres", "temp", "psal"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    bundle = artifacts or load_bgc_model_and_artifacts()

    if "profile_id" in frame.columns and frame["profile_id"].nunique(dropna=True) > 1:
        outputs = []
        for _, group in frame.groupby("profile_id", sort=False):
            outputs.append(predict_bgc_for_dataframe(group, artifacts=bundle))
        return pd.concat(outputs, ignore_index=True)

    row0 = frame.iloc[0]
    return predict_bgc_for_profile(
        pres=frame["pres"].to_numpy(dtype=float),
        temp=frame["temp"].to_numpy(dtype=float),
        psal=frame["psal"].to_numpy(dtype=float),
        lat=_maybe_scalar(row0["lat"]) if "lat" in frame.columns else np.nan,
        lon=_maybe_scalar(row0["lon"]) if "lon" in frame.columns else np.nan,
        juld=_maybe_scalar(row0["juld"]) if "juld" in frame.columns else np.nan,
        platform_number=str(row0["platform_number"]) if "platform_number" in frame.columns and pd.notna(row0["platform_number"]) else None,
        cycle_number=int(row0["cycle_number"]) if "cycle_number" in frame.columns and pd.notna(row0["cycle_number"]) else None,
        profile_id=str(row0["profile_id"]) if "profile_id" in frame.columns and pd.notna(row0["profile_id"]) else None,
        source_kind=str(row0["source_kind"]) if "source_kind" in frame.columns and pd.notna(row0["source_kind"]) else None,
        artifacts=bundle,
    )
