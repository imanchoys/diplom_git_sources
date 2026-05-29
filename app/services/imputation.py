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
from tensorflow.keras import layers
import tensorflow as tf
from scipy.interpolate import PchipInterpolator, interp1d

from app.config import IMPUTATION_ARTIFACTS_DIR, LEGACY_BGC_SUPPORT_PATH, LEGACY_GAPFILL_EXPORT_DIR

VALUE_BOUNDS = {
    "temp": (-2.5, 40.0),
    "psal": (2.0, 42.0),
}
BLOCK_MIN_SPAN_METERS = 150.0
BLOCK_MIN_POINTS = 8
CHANNEL_NAMES = ("temp", "psal")


@dataclass(frozen=True)
class ImputationArtifacts:
    artifact_dir: Path
    preprocessing_path: Path
    manifest_path: Path
    grid: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    temp_tol: float
    psal_tol: float
    block_joint_scale_factors: np.ndarray
    block_model_path: Path
    block_model: Any
    residual_mcar_path: Path | None = None
    residual_block_path: Path | None = None
    unet_mcar_temp_path: Path | None = None
    unet_mcar_psal_path: Path | None = None
    unet_block_temp_path: Path | None = None
    unet_block_psal_path: Path | None = None


@dataclass(frozen=True)
class ImputationAnalyticsResult:
    summary: dict[str, Any]
    level_diagnostics: pd.DataFrame


def _load_legacy_bgc_support() -> ModuleType:
    spec = importlib.util.spec_from_file_location("legacy_bgc_support_gapfill", LEGACY_BGC_SUPPORT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load legacy helper module from {LEGACY_BGC_SUPPORT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _conv_block_1d(x, filters, kernel_size=5):
    x = layers.Conv1D(filters, kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(filters, kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def _crop_or_pad_1d(x, target_len):
    current_len = x.shape[1]
    if current_len is None or target_len is None or current_len == target_len:
        return x
    if current_len > target_len:
        diff = current_len - target_len
        left = diff // 2
        return layers.Cropping1D((left, diff - left))(x)
    diff = target_len - current_len
    left = diff // 2
    return layers.ZeroPadding1D((left, diff - left))(x)


def _residual_conv_block_1d(x, filters, kernel_size=5, dilation_rate=1):
    shortcut = x
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def _build_block_joint_unet(seq_len=201, in_channels=17, base_filters=32, depth=3):
    inp = keras.Input(shape=(seq_len, in_channels), name="block_joint_input")
    x = inp
    skips = []
    filters = base_filters

    for _ in range(depth):
        x = _residual_conv_block_1d(x, filters, kernel_size=5)
        skips.append(x)
        x = layers.MaxPool1D(pool_size=2, padding="same")(x)
        filters *= 2

    x = _residual_conv_block_1d(x, filters, kernel_size=5)
    for dilation in [1, 2, 4]:
        x = _residual_conv_block_1d(x, filters, kernel_size=7, dilation_rate=dilation)

    for skip in reversed(skips):
        filters = int(skip.shape[-1])
        x = layers.UpSampling1D(size=2)(x)
        x = layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
        x = _crop_or_pad_1d(x, int(skip.shape[1]))
        x = layers.Concatenate()([x, skip])
        x = _residual_conv_block_1d(x, filters, kernel_size=5)

    x = _crop_or_pad_1d(x, seq_len)
    out = layers.Conv1D(2, 1, padding="same", activation="linear", name="block_joint_residual_output")(x)
    return keras.Model(inp, out, name="argo_block_joint_unet")


def _load_json(path: Path) -> dict[str, Any]:
    return pd.read_json(path, typ="series").to_dict() if path.suffix == ".json" else {}


def _load_manifest(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _to_float_array(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"`{name}` must be a 1D sequence.")
    return arr


def _standardize_with_mask(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = x.copy().astype(np.float32)
    for c in range(x.shape[-1]):
        z[:, :, c] = (z[:, :, c] - mu[c]) / sigma[c]
    return z


def _destandardize(xz: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    x = xz.copy().astype(np.float32)
    for c in range(x.shape[-1]):
        x[:, :, c] = x[:, :, c] * sigma[c] + mu[c]
    return x


def _resample_profile_1d(pres, vals, grid, value_name="temp"):
    pres = np.asarray(pres, dtype=float)
    vals = np.asarray(vals, dtype=float)

    mask = np.isfinite(pres) & np.isfinite(vals)
    pres = pres[mask]
    vals = vals[mask]

    if len(pres) < 6:
        return np.full_like(grid, np.nan, dtype=float), np.zeros_like(grid, dtype=bool)

    lo, hi = VALUE_BOUNDS[value_name]
    phys = (vals >= lo) & (vals <= hi)
    pres = pres[phys]
    vals = vals[phys]

    if len(pres) < 6:
        return np.full_like(grid, np.nan, dtype=float), np.zeros_like(grid, dtype=bool)

    order = np.argsort(pres)
    pres = pres[order]
    vals = vals[order]

    uniq_pres, inv = np.unique(pres, return_inverse=True)
    if len(uniq_pres) != len(pres):
        sums = np.zeros(len(uniq_pres), dtype=float)
        counts = np.zeros(len(uniq_pres), dtype=int)
        for i, j in enumerate(inv):
            sums[j] += vals[i]
            counts[j] += 1
        pres = uniq_pres
        vals = sums / np.maximum(counts, 1)

    mask_inrange = (grid >= pres.min()) & (grid <= pres.max())
    try:
        out = PchipInterpolator(pres, vals, extrapolate=False)(grid)
    except Exception:
        out = interp1d(pres, vals, kind="linear", bounds_error=False, fill_value=np.nan)(grid)
    return out.astype(float), mask_inrange


def _baseline_pchip_fill(x_in: np.ndarray, obs_mask: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x_out = x_in.copy()
    n_samples, _, n_channels = x_in.shape
    for n in range(n_samples):
        for c in range(n_channels):
            y = x_in[n, :, c].astype(float)
            m = obs_mask[n, :, c].astype(bool)
            if m.sum() < 2:
                continue
            xp = grid[m]
            fp = y[m]
            try:
                pred = PchipInterpolator(xp, fp, extrapolate=False)(grid)
            except Exception:
                pred = interp1d(xp, fp, kind="linear", bounds_error=False, fill_value=np.nan)(grid)
            if np.isnan(pred).any():
                valid = np.isfinite(pred)
                if valid.any():
                    first = np.argmax(valid)
                    last = len(valid) - 1 - np.argmax(valid[::-1])
                    pred[:first] = pred[first]
                    pred[last + 1:] = pred[last]
            x_out[n, :, c] = pred
    return x_out


def _compute_block_boundary_features(x_masked: np.ndarray, missing_mask: np.ndarray, obs_mask: np.ndarray):
    n_samples, grid_len, channels = x_masked.shape
    top_anchor = np.zeros_like(x_masked, dtype=np.float32)
    bottom_anchor = np.zeros_like(x_masked, dtype=np.float32)
    linear_bridge = np.zeros_like(x_masked, dtype=np.float32)
    dist_to_top = np.zeros((n_samples, grid_len, 1), dtype=np.float32)
    dist_to_bottom = np.zeros((n_samples, grid_len, 1), dtype=np.float32)
    rel_pos = np.zeros((n_samples, grid_len, 1), dtype=np.float32)

    for n in range(n_samples):
        gap_mask = np.max(missing_mask[n], axis=-1).astype(bool)
        gap_idx = np.where(gap_mask)[0]
        if gap_idx.size == 0:
            continue

        start = int(gap_idx[0])
        end = int(gap_idx[-1])
        gap_slice = slice(start, end + 1)
        rel_gap = np.linspace(0.0, 1.0, end - start + 1, dtype=np.float32)

        rel_pos[n, gap_slice, 0] = rel_gap
        dist_to_top[n, gap_slice, 0] = rel_gap
        dist_to_bottom[n, gap_slice, 0] = 1.0 - rel_gap

        for c in range(channels):
            obs_idx = np.where(obs_mask[n, :, c] > 0.5)[0]
            if obs_idx.size == 0:
                continue

            top_candidates = obs_idx[obs_idx < start]
            bottom_candidates = obs_idx[obs_idx > end]
            top_idx = int(top_candidates[-1]) if top_candidates.size else int(obs_idx[0])
            bottom_idx = int(bottom_candidates[0]) if bottom_candidates.size else int(obs_idx[-1])

            top_val = float(x_masked[n, top_idx, c])
            bottom_val = float(x_masked[n, bottom_idx, c])

            top_anchor[n, :, c] = top_val
            bottom_anchor[n, :, c] = bottom_val
            linear_bridge[n, gap_slice, c] = top_val + (bottom_val - top_val) * rel_gap

    return (
        top_anchor.astype(np.float32),
        bottom_anchor.astype(np.float32),
        linear_bridge.astype(np.float32),
        dist_to_top.astype(np.float32),
        dist_to_bottom.astype(np.float32),
        rel_pos.astype(np.float32),
    )


def _build_block_joint_inputs(x: np.ndarray, missing_mask: np.ndarray, valid_mask: np.ndarray, grid: np.ndarray, fill_value=0.0):
    x_masked = x.copy()
    x_masked[missing_mask] = fill_value
    obs_mask = (valid_mask & (~missing_mask)).astype(np.float32)
    x_base = _baseline_pchip_fill(x_masked, obs_mask, grid).astype(np.float32)
    depth = (grid / grid.max()).astype(np.float32)
    depth_chan = np.broadcast_to(depth[None, :, None], (x.shape[0], len(grid), 1)).astype(np.float32)
    inside_gap = np.max(missing_mask.astype(np.float32), axis=-1, keepdims=True)
    (
        top_anchor,
        bottom_anchor,
        linear_bridge,
        dist_to_top,
        dist_to_bottom,
        rel_pos,
    ) = _compute_block_boundary_features(x_masked.astype(np.float32), missing_mask, obs_mask)
    x_net = np.concatenate(
        [
            x_masked.astype(np.float32),
            x_base,
            obs_mask,
            depth_chan,
            inside_gap,
            dist_to_top,
            dist_to_bottom,
            rel_pos,
            top_anchor,
            bottom_anchor,
            linear_bridge,
        ],
        axis=-1,
    ).astype(np.float32)
    return (
        x_masked.astype(np.float32),
        x_base,
        obs_mask,
        depth_chan,
        inside_gap,
        dist_to_top,
        dist_to_bottom,
        rel_pos,
        top_anchor,
        bottom_anchor,
        linear_bridge,
        x_net,
    )


def _build_residual_inputs(x: np.ndarray, missing_mask: np.ndarray, valid_mask: np.ndarray, grid: np.ndarray, fill_value=0.0):
    x_masked = x.copy()
    x_masked[missing_mask] = fill_value
    obs_mask = (valid_mask & (~missing_mask)).astype(np.float32)
    x_base = _baseline_pchip_fill(x_masked, obs_mask, grid)
    depth = (grid / grid.max()).astype(np.float32)
    depth_chan = np.broadcast_to(depth[None, :, None], (x.shape[0], len(grid), 1))
    x_net = np.concatenate([x_masked, x_base, obs_mask, depth_chan], axis=-1).astype(np.float32)
    return x_masked.astype(np.float32), x_base.astype(np.float32), obs_mask, depth_chan.astype(np.float32), x_net


def _group_contiguous(indices: np.ndarray) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    splits = np.where(np.diff(indices) != 1)[0] + 1
    return [chunk for chunk in np.split(indices, splits) if chunk.size > 0]


def _build_missing_grid_mask(
    pres: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    valid_range_mask: np.ndarray,
) -> np.ndarray:
    channel_mask = np.zeros(len(grid), dtype=bool)
    raw_mask = np.isfinite(pres) & ~np.isfinite(values)
    if not raw_mask.any():
        return channel_mask

    valid_indices = np.where(raw_mask)[0]
    for chunk in _group_contiguous(valid_indices):
        chunk_pres = pres[chunk]
        chunk_pres = chunk_pres[np.isfinite(chunk_pres)]
        if chunk_pres.size == 0:
            continue
        low = float(np.nanmin(chunk_pres))
        high = float(np.nanmax(chunk_pres))
        if chunk_pres.size == 1 or np.isclose(low, high):
            idx = int(np.argmin(np.abs(grid - low)))
            channel_mask[idx] = True
        else:
            channel_mask |= (grid >= low) & (grid <= high)
    return channel_mask & valid_range_mask


def _prepare_profile_arrays(pres: Any, temp: Any, psal: Any, artifacts: ImputationArtifacts):
    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    if not (len(pres_arr) == len(temp_arr) == len(psal_arr)):
        raise ValueError("`pres`, `temp` and `psal` must have equal lengths.")

    temp_grid, temp_range = _resample_profile_1d(pres_arr, temp_arr, artifacts.grid, "temp")
    psal_grid, psal_range = _resample_profile_1d(pres_arr, psal_arr, artifacts.grid, "psal")
    valid_range_mask = temp_range & psal_range
    x_phys = np.stack([temp_grid, psal_grid], axis=-1).astype(np.float32)
    valid_mask = np.repeat(valid_range_mask[:, None], 2, axis=1).astype(bool)
    x_z = np.nan_to_num(
        _standardize_with_mask(x_phys[None, ...], artifacts.mu, artifacts.sigma),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    temp_missing_grid = _build_missing_grid_mask(pres_arr, temp_arr, artifacts.grid, valid_range_mask)
    psal_missing_grid = _build_missing_grid_mask(pres_arr, psal_arr, artifacts.grid, valid_range_mask)
    missing_mask = np.stack([temp_missing_grid, psal_missing_grid], axis=-1).astype(bool)
    missing_mask &= valid_mask

    return {
        "pres": pres_arr,
        "temp": temp_arr,
        "psal": psal_arr,
        "x_phys": x_phys,
        "x_z": x_z,
        "valid_mask": valid_mask,
        "missing_mask": missing_mask,
    }


@lru_cache(maxsize=1)
def load_imputation_artifacts() -> ImputationArtifacts:
    candidate_dirs = [IMPUTATION_ARTIFACTS_DIR, LEGACY_GAPFILL_EXPORT_DIR]
    artifact_dir = None
    manifest_path = None
    preprocessing_path = None
    for candidate in candidate_dirs:
        candidate_manifest = candidate / "manifest.json"
        candidate_preprocessing = candidate / "gapfill_preprocessing.npz"
        if candidate_manifest.exists() and candidate_preprocessing.exists():
            artifact_dir = candidate
            manifest_path = candidate_manifest
            preprocessing_path = candidate_preprocessing
            break

    if artifact_dir is None or manifest_path is None or preprocessing_path is None:
        raise FileNotFoundError(
            "Imputation artifacts were not found. Run `python scripts/export_gapfill_artifacts.py` first."
        )

    manifest = _load_manifest(manifest_path)
    with np.load(preprocessing_path) as npz:
        grid = np.asarray(npz["grid"], dtype=np.float32)
        mu = np.asarray(npz["mu"], dtype=np.float32)
        sigma = np.asarray(npz["sigma"], dtype=np.float32)
        block_joint_scale_factors = np.asarray(npz["block_joint_scale_factors"], dtype=np.float32)
        temp_tol = float(np.asarray(npz["temp_tol"]).reshape(-1)[0])
        psal_tol = float(np.asarray(npz["psal_tol"]).reshape(-1)[0])

    models = manifest.get("models", {})
    block_model_path = artifact_dir / models["model_block_joint"]
    block_model = keras.models.load_model(
        block_model_path,
        compile=False,
        custom_objects={"block_joint_input": _build_block_joint_unet},
    )

    return ImputationArtifacts(
        artifact_dir=artifact_dir,
        preprocessing_path=preprocessing_path,
        manifest_path=manifest_path,
        grid=grid,
        mu=mu,
        sigma=sigma,
        temp_tol=temp_tol,
        psal_tol=psal_tol,
        block_joint_scale_factors=block_joint_scale_factors,
        block_model_path=block_model_path,
        block_model=block_model,
        residual_mcar_path=artifact_dir / models["model_res_mcar"] if "model_res_mcar" in models else None,
        residual_block_path=artifact_dir / models["model_res_block"] if "model_res_block" in models else None,
        unet_mcar_temp_path=artifact_dir / models["models_unet_mcar.temp"] if "models_unet_mcar.temp" in models else None,
        unet_mcar_psal_path=artifact_dir / models["models_unet_mcar.psal"] if "models_unet_mcar.psal" in models else None,
        unet_block_temp_path=artifact_dir / models["models_unet_block.temp"] if "models_unet_block.temp" in models else None,
        unet_block_psal_path=artifact_dir / models["models_unet_block.psal"] if "models_unet_block.psal" in models else None,
    )


def detect_missingness_pattern(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
    block_min_span_meters: float = BLOCK_MIN_SPAN_METERS,
    block_min_points: int = BLOCK_MIN_POINTS,
) -> dict[str, Any]:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    missing_mask = prepared["missing_mask"]
    combined_missing = np.max(missing_mask, axis=-1).astype(bool)
    combined_idx = np.where(combined_missing)[0]

    temp_missing_count = int(missing_mask[:, 0].sum())
    psal_missing_count = int(missing_mask[:, 1].sum())
    total_missing_count = int(combined_missing.sum())

    if total_missing_count == 0:
        pattern = "none"
        dominant_span = 0.0
        contiguous_segments = 0
        dominant_points = 0
        overlap_ratio = 0.0
    else:
        chunks = _group_contiguous(combined_idx)
        contiguous_segments = len(chunks)
        spans = [
            float(bundle.grid[chunk[-1]] - bundle.grid[chunk[0]]) if chunk.size > 1 else 0.0
            for chunk in chunks
        ]
        sizes = [int(chunk.size) for chunk in chunks]
        dominant_idx = int(np.argmax(spans if spans else [0.0]))
        dominant_span = spans[dominant_idx] if spans else 0.0
        dominant_points = sizes[dominant_idx] if sizes else 0
        both_missing = int(np.sum(missing_mask[:, 0] & missing_mask[:, 1]))
        overlap_ratio = float(both_missing / total_missing_count) if total_missing_count else 0.0

        if (
            dominant_span >= block_min_span_meters
            and dominant_points >= block_min_points
            and overlap_ratio >= 0.6
        ):
            pattern = "block"
        else:
            pattern = "mcar"

    return {
        "pattern": pattern,
        "grid": bundle.grid.copy(),
        "missing_mask": missing_mask.copy(),
        "temp_missing_count": temp_missing_count,
        "psal_missing_count": psal_missing_count,
        "total_missing_count": total_missing_count,
        "dominant_span_meters": float(dominant_span),
        "dominant_points": int(dominant_points),
        "contiguous_segments": int(contiguous_segments),
        "overlap_ratio": float(overlap_ratio),
        "valid_level_count": int(prepared["valid_mask"][:, 0].sum()),
    }


def impute_profile_with_pchip(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    x_z = prepared["x_z"]
    valid_mask = prepared["valid_mask"][None, ...]
    missing_mask = prepared["missing_mask"][None, ...]
    display_input = prepared["x_phys"].copy()
    display_input[~prepared["valid_mask"]] = np.nan
    display_input[prepared["missing_mask"]] = np.nan

    x_masked_z, x_base_z, _, _, _ = _build_residual_inputs(x_z, missing_mask, valid_mask, bundle.grid)
    x_base_phys = _destandardize(x_base_z, bundle.mu, bundle.sigma)[0]
    x_base_phys[~prepared["valid_mask"]] = np.nan

    out = pd.DataFrame(
        {
            "pres": bundle.grid.astype(np.float32),
            "temp_input": display_input[:, 0].astype(np.float32),
            "psal_input": display_input[:, 1].astype(np.float32),
            "temp_imputed": x_base_phys[:, 0].astype(np.float32),
            "psal_imputed": x_base_phys[:, 1].astype(np.float32),
            "temp_missing": prepared["missing_mask"][:, 0].astype(int),
            "psal_missing": prepared["missing_mask"][:, 1].astype(int),
            "core_valid": prepared["valid_mask"][:, 0].astype(int),
            "method": "pchip",
        }
    )
    return out


def impute_profile_with_block_model(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    x_z = prepared["x_z"]
    valid_mask = prepared["valid_mask"][None, ...]
    missing_mask = prepared["missing_mask"][None, ...]
    display_input = prepared["x_phys"].copy()
    display_input[~prepared["valid_mask"]] = np.nan
    display_input[prepared["missing_mask"]] = np.nan

    (
        x_masked_z,
        x_base_z,
        _obs_mask,
        _depth_chan,
        _inside_gap,
        _dist_to_top,
        _dist_to_bottom,
        _rel_pos,
        _top_anchor,
        _bottom_anchor,
        _linear_bridge,
        x_net,
    ) = _build_block_joint_inputs(x_z, missing_mask, valid_mask, bundle.grid)

    residual_pred_raw = bundle.block_model.predict(x_net, batch_size=1, verbose=0)
    residual_pred = residual_pred_raw * bundle.block_joint_scale_factors.reshape(1, 1, 2)
    x_pred_z = x_base_z + residual_pred

    x_pred_phys = _destandardize(x_pred_z, bundle.mu, bundle.sigma)[0]
    x_pred_phys[~prepared["valid_mask"]] = np.nan

    out = pd.DataFrame(
        {
            "pres": bundle.grid.astype(np.float32),
            "temp_input": display_input[:, 0].astype(np.float32),
            "psal_input": display_input[:, 1].astype(np.float32),
            "temp_imputed": x_pred_phys[:, 0].astype(np.float32),
            "psal_imputed": x_pred_phys[:, 1].astype(np.float32),
            "temp_missing": prepared["missing_mask"][:, 0].astype(int),
            "psal_missing": prepared["missing_mask"][:, 1].astype(int),
            "core_valid": prepared["valid_mask"][:, 0].astype(int),
            "method": "improved_block_net",
        }
    )
    return out


def impute_profile_hybrid(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    pattern_info = detect_missingness_pattern(pres, temp, psal, artifacts=bundle)
    pattern = pattern_info["pattern"]

    if pattern == "block":
        out = impute_profile_with_block_model(pres, temp, psal, artifacts=bundle)
        selected_method = "improved_block_net"
    else:
        out = impute_profile_with_pchip(pres, temp, psal, artifacts=bundle)
        selected_method = "pchip"

    out["detected_pattern"] = pattern
    out["selected_method"] = selected_method
    return out


def _classify_gap_type(pattern_info: dict[str, Any]) -> tuple[str, str]:
    total_missing = int(pattern_info["total_missing_count"])
    if total_missing == 0:
        return "local", "Явных пропусков на общей сетке не найдено; профиль ведёт себя как локально полный."

    dominant_span = float(pattern_info["dominant_span_meters"])
    dominant_points = int(pattern_info["dominant_points"])
    contiguous_segments = int(pattern_info["contiguous_segments"])
    overlap_ratio = float(pattern_info["overlap_ratio"])

    if (
        dominant_span >= BLOCK_MIN_SPAN_METERS
        and dominant_points >= BLOCK_MIN_POINTS
        and overlap_ratio >= 0.6
        and contiguous_segments <= 2
    ):
        return "block", "Доминирует один протяжённый совместный разрыв температуры и солёности."

    if dominant_span < BLOCK_MIN_SPAN_METERS and dominant_points < BLOCK_MIN_POINTS and contiguous_segments <= 3:
        return "local", "Пропуски короткие или разреженные и не образуют выраженный протяжённый блок."

    return "mixed", "В профиле сочетаются короткие и протяжённые пропуски или несколько раздельных gap-зон."


def _summarize_input_quality(
    *,
    coverage: float,
    missing_fraction: float,
    valid_level_count: int,
    gap_type: str,
) -> tuple[str, str]:
    if valid_level_count < 24:
        return "limited", "После приведения к сетке осталось мало валидных уровней; контекст для восстановления ограничен."

    if coverage >= 0.70 and missing_fraction <= 0.10:
        return "strong", "Покрытие высокое, а доля пропусков мала; входной профиль хорошо поддерживает восстановление."

    if coverage >= 0.50 and missing_fraction <= 0.25 and gap_type != "mixed":
        return "moderate", "Данных достаточно для восстановления, но coverage или структура пропусков уже снижают устойчивость."

    return "limited", "Покрытие профиля и структура пропусков оставляют ограниченный объём надёжного контекста."


def _build_reliability_diagnostics(
    *,
    grid: np.ndarray,
    valid_mask: np.ndarray,
    missing_mask: np.ndarray,
) -> pd.DataFrame:
    obs_mask = valid_mask & (~missing_mask)
    combined_missing = np.max(missing_mask, axis=-1).astype(bool)
    rows: list[dict[str, Any]] = []

    for idx, pressure in enumerate(grid):
        rows.append(
            {
                "pres": float(pressure),
                "core_valid": int(valid_mask[idx, 0]),
                "temp_missing": int(missing_mask[idx, 0]),
                "psal_missing": int(missing_mask[idx, 1]),
                "low_reliability": 0,
                "reliability_reason": "",
                "gap_span_meters": 0.0,
                "gap_points": 0,
            }
        )

    combined_idx = np.where(combined_missing)[0]
    for chunk in _group_contiguous(combined_idx):
        start = int(chunk[0])
        end = int(chunk[-1])
        span = float(grid[end] - grid[start]) if len(chunk) > 1 else 0.0
        points = int(len(chunk))
        long_gap = span >= BLOCK_MIN_SPAN_METERS or points >= BLOCK_MIN_POINTS

        temp_above = bool(np.any(obs_mask[:start, 0]))
        temp_below = bool(np.any(obs_mask[end + 1 :, 0]))
        psal_above = bool(np.any(obs_mask[:start, 1]))
        psal_below = bool(np.any(obs_mask[end + 1 :, 1]))

        temp_missing_here = bool(np.any(missing_mask[chunk, 0]))
        psal_missing_here = bool(np.any(missing_mask[chunk, 1]))
        one_sided_support = (
            (temp_missing_here and not (temp_above and temp_below))
            or (psal_missing_here and not (psal_above and psal_below))
        )

        reasons: list[str] = []
        if long_gap:
            reasons.append("long_gap")
        if one_sided_support:
            reasons.append("one_sided_support")

        for idx in chunk:
            rows[idx]["gap_span_meters"] = span
            rows[idx]["gap_points"] = points
            if reasons:
                rows[idx]["low_reliability"] = 1
                rows[idx]["reliability_reason"] = ", ".join(reasons)

    return pd.DataFrame(rows)


def analyze_imputation_profile(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
    used_method: str | None = None,
) -> ImputationAnalyticsResult:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    pattern_info = detect_missingness_pattern(pres, temp, psal, artifacts=bundle)
    gap_type, gap_reason = _classify_gap_type(pattern_info)

    valid_level_count = int(prepared["valid_mask"][:, 0].sum())
    total_missing_count = int(pattern_info["total_missing_count"])
    grid_level_count = int(len(bundle.grid))
    coverage = float(valid_level_count / grid_level_count) if grid_level_count > 0 else 0.0
    missing_fraction = float(total_missing_count / valid_level_count) if valid_level_count > 0 else 0.0

    if used_method is None:
        used_method = "improved_block_net" if pattern_info["pattern"] == "block" else "pchip"

    if used_method == "improved_block_net":
        method_reason = "runtime-детектор распознал протяжённый совместный gap, и для такого профиля лучше подходит нейросетевой block-модуль."
    else:
        method_reason = "выраженного block-gap сценария не найдено, поэтому здесь уместнее локальная гладкая интерполяция PCHIP."

    input_quality, input_quality_reason = _summarize_input_quality(
        coverage=coverage,
        missing_fraction=missing_fraction,
        valid_level_count=valid_level_count,
        gap_type=gap_type,
    )

    level_diagnostics = _build_reliability_diagnostics(
        grid=bundle.grid,
        valid_mask=prepared["valid_mask"],
        missing_mask=prepared["missing_mask"],
    )
    low_reliability_level_count = int(level_diagnostics["low_reliability"].sum())
    low_reliability_fraction = (
        float(low_reliability_level_count / total_missing_count) if total_missing_count > 0 else 0.0
    )

    summary = {
        "gap_type": gap_type,
        "gap_reason": gap_reason,
        "coverage": coverage,
        "missing_fraction": missing_fraction,
        "valid_level_count": valid_level_count,
        "missing_level_count": total_missing_count,
        "grid_level_count": grid_level_count,
        "used_method": used_method,
        "method_reason": method_reason,
        "input_quality": input_quality,
        "input_quality_reason": input_quality_reason,
        "low_reliability_level_count": low_reliability_level_count,
        "low_reliability_fraction": low_reliability_fraction,
        "dominant_span_meters": float(pattern_info["dominant_span_meters"]),
        "dominant_points": int(pattern_info["dominant_points"]),
        "contiguous_segments": int(pattern_info["contiguous_segments"]),
        "overlap_ratio": float(pattern_info["overlap_ratio"]),
    }
    return ImputationAnalyticsResult(summary=summary, level_diagnostics=level_diagnostics)


def summarize_imputation_batch(
    frame: pd.DataFrame,
    *,
    artifacts: ImputationArtifacts | None = None,
    profile_id_col: str = "profile_id",
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    required = {"pres", "temp", "psal"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    bundle = artifacts or load_imputation_artifacts()
    rows: list[dict[str, Any]] = []

    if profile_id_col in frame.columns and frame[profile_id_col].notna().any():
        groups = frame.groupby(profile_id_col, sort=False, dropna=False)
    else:
        groups = [(None, frame)]

    for index, (profile_id, group) in enumerate(groups):
        profile_key = str(profile_id) if profile_id is not None and pd.notna(profile_id) else f"profile_{index:03d}"
        analytics = analyze_imputation_profile(
            pres=group["pres"].to_numpy(dtype=float),
            temp=group["temp"].to_numpy(dtype=float),
            psal=group["psal"].to_numpy(dtype=float),
            artifacts=bundle,
        )
        summary = analytics.summary.copy()
        summary["profile_id"] = profile_key
        rows.append(summary)

    return pd.DataFrame(rows)
