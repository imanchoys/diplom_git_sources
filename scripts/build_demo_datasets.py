from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import LEGACY_ARGO_DATA_DIR, LEGACY_BGC_DATA_DIR
from app.services import (
    build_profile_catalog,
    load_and_validate_user_table,
    preprocess_scientific_dataframe,
    summarize_bgc_batch,
    summarize_imputation_batch,
    summarize_vertical_structure_batch,
)
from legacy.bgc_support import extract_core_frames, extract_sprof_frames

GOOD_QC_FLAGS = {"1", "2", "5", "8"}
BGC_TARGET_PARAMS = ["DOXY", "CHLA", "BBP700"]
MIN_BGC_TARGET_POINTS = 6
MIN_PROFILE_ROWS = 12
MIN_DEPTH_SPAN_DBAR = 200.0


@dataclass(frozen=True)
class DatasetSpec:
    filename: str
    source: str
    file_type: str
    profile_count: int


DATASET_SPECS = (
    DatasetSpec("argo_core_demo_small.csv", "core", "csv", 12),
    DatasetSpec("argo_core_demo_medium.txt", "core", "txt", 36),
    DatasetSpec("argo_core_demo_large.xlsx", "core", "xlsx", 72),
    DatasetSpec("bgc_argo_demo_small.csv", "bgc", "csv", 12),
    DatasetSpec("bgc_argo_demo_medium.txt", "bgc", "txt", 36),
    DatasetSpec("bgc_argo_demo_large.xlsx", "bgc", "xlsx", 72),
    DatasetSpec("argo_mixed_demo_xlarge.csv", "mixed", "csv", 120),
)

OUTPUT_DIR = ROOT_DIR / "artifacts" / "demo_datasets"

EXPORT_COLUMNS = [
    "profile_id",
    "pres",
    "temp",
    "psal",
    "lat",
    "lon",
    "juld",
    "doxy",
    "chla",
    "bbp700",
    "platform_number",
    "cycle_number",
    "source_kind",
    "source_file",
]
FLOAT_EXPORT_COLUMNS = {"pres", "temp", "psal", "lat", "lon", "juld", "doxy", "chla", "bbp700", "cycle_number"}
STRING_EXPORT_COLUMNS = {"profile_id", "platform_number", "source_kind", "source_file"}


def _clean_profile_frame(frame: pd.DataFrame, *, source_kind: str) -> pd.DataFrame | None:
    normalized = frame.copy()

    for column in ("pres", "temp", "psal", "lat", "lon", "juld", "doxy", "chla", "bbp700", "cycle_number"):
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    if "source_kind" not in normalized.columns:
        normalized["source_kind"] = source_kind

    if "source_file" in normalized.columns:
        normalized["source_file"] = normalized["source_file"].map(lambda value: Path(str(value)).name)

    if "profile_id" not in normalized.columns or normalized["profile_id"].isna().all():
        return None
    if "lat" not in normalized.columns or "lon" not in normalized.columns or "juld" not in normalized.columns:
        return None

    base_mask = normalized["pres"].notna() & normalized["temp"].notna() & normalized["psal"].notna()
    base_mask &= normalized["pres"].between(0.0, 12000.0)
    base_mask &= normalized["temp"].between(-2.5, 40.0)
    base_mask &= normalized["psal"].between(0.0, 45.0)
    filtered = normalized.loc[base_mask].copy()
    if filtered.empty:
        return None

    lat_value = filtered["lat"].dropna()
    lon_value = filtered["lon"].dropna()
    juld_value = filtered["juld"].dropna()
    if lat_value.empty or lon_value.empty or juld_value.empty:
        return None

    filtered = filtered.sort_values("pres", kind="stable").reset_index(drop=True)
    if len(filtered) < MIN_PROFILE_ROWS:
        return None
    depth_span = float(filtered["pres"].max() - filtered["pres"].min())
    if not np.isfinite(depth_span) or depth_span < MIN_DEPTH_SPAN_DBAR:
        return None

    filtered["lat"] = float(lat_value.iloc[0])
    filtered["lon"] = float(lon_value.iloc[0])
    filtered["juld"] = float(juld_value.iloc[0])
    filtered["profile_id"] = filtered["profile_id"].astype("string")

    for column in EXPORT_COLUMNS:
        if column in filtered.columns:
            continue
        if column in FLOAT_EXPORT_COLUMNS:
            filtered[column] = float("nan")
        elif column in STRING_EXPORT_COLUMNS:
            filtered[column] = ""
        else:
            filtered[column] = pd.NA

    return filtered[EXPORT_COLUMNS].copy()


def _collect_profiles(source_dir: Path, *, source_kind: str, target_profiles: int) -> list[pd.DataFrame]:
    profiles: list[pd.DataFrame] = []
    source_files = sorted(source_dir.glob("*.nc"))
    if not source_files:
        raise RuntimeError(f"No NetCDF files found in {source_dir}")

    for path in source_files:
        try:
            if source_kind == "core":
                frames = extract_core_frames(path, GOOD_QC_FLAGS)
            else:
                frames = extract_sprof_frames(path, BGC_TARGET_PARAMS, GOOD_QC_FLAGS, MIN_BGC_TARGET_POINTS)
        except Exception:
            continue

        for frame in frames:
            cleaned = _clean_profile_frame(frame, source_kind=source_kind)
            if cleaned is None:
                continue
            profiles.append(cleaned)
            if len(profiles) >= target_profiles:
                return profiles

    raise RuntimeError(
        f"Could not collect enough clean `{source_kind}` profiles from {source_dir}. "
        f"Collected {len(profiles)} of {target_profiles}."
    )


def _pick_block_slice(pres: np.ndarray) -> tuple[int, int] | None:
    n_levels = len(pres)
    if n_levels < 18:
        return None

    max_gap_len = n_levels - 6
    if max_gap_len < 8:
        return None

    target_len = min(max(8, n_levels // 6), max_gap_len)
    best_window: tuple[float, int, int] | None = None
    mid = n_levels / 2.0

    for start in range(2, n_levels - target_len - 1):
        end = start + target_len - 1
        span = float(pres[end] - pres[start])
        center_distance = abs(((start + end) / 2.0) - mid)
        score = (1.0 if span >= 180.0 else 0.0, span, -center_distance)
        if best_window is None or score > (best_window[0], float(pres[best_window[2]] - pres[best_window[1]]), -abs(((best_window[1] + best_window[2]) / 2.0) - mid)):
            best_window = (score[0], start, end)

    if best_window is None:
        return None

    _, start_idx, end_idx = best_window
    if float(pres[end_idx] - pres[start_idx]) < 150.0:
        return None
    return start_idx, end_idx


def _pick_isolated_indices(pres: np.ndarray, *, forbidden: set[int], count: int) -> list[int]:
    n_levels = len(pres)
    if n_levels < 8:
        return []

    finite_pres = pres[np.isfinite(pres)]
    if finite_pres.size == 0:
        return []

    low = float(np.nanmin(finite_pres))
    high = float(np.nanmax(finite_pres))
    span = max(high - low, 1.0)
    min_pressure_separation = min(max(25.0, span / 6.0), max(25.0, span / 2.5))
    target_depths = np.linspace(low + 0.18 * span, high - 0.18 * span, num=max(8, count * 4))

    candidate_positions: list[int] = []
    for depth in target_depths:
        idx = int(np.argmin(np.abs(pres - depth)))
        candidate_positions.append(idx)
    candidate_positions.extend(range(2, max(3, n_levels - 2)))

    selected: list[int] = []
    for raw_idx in candidate_positions:
        idx = int(round(float(raw_idx)))
        if idx <= 1 or idx >= n_levels - 2:
            continue
        neighbors = {idx - 1, idx, idx + 1}
        if neighbors & forbidden:
            continue
        if any(abs(idx - chosen) <= 1 for chosen in selected):
            continue
        if any(abs(float(pres[idx]) - float(pres[chosen])) < min_pressure_separation for chosen in selected):
            continue
        selected.append(idx)
        forbidden.update(neighbors)
        if len(selected) >= count:
            break
    return selected


def _inject_local_point_gaps(profile: pd.DataFrame) -> pd.DataFrame:
    gapped = profile.copy()
    chosen = _pick_isolated_indices(gapped["pres"].to_numpy(dtype=float), forbidden=set(), count=3)
    if not chosen:
        return gapped

    for idx in chosen:
        gapped.loc[gapped.index[idx], ["temp", "psal"]] = np.nan
    return gapped


def _inject_block_gaps(profile: pd.DataFrame, *, extra_points: bool) -> pd.DataFrame:
    gapped = profile.copy()
    pres = gapped["pres"].to_numpy(dtype=float)
    block_slice = _pick_block_slice(pres)
    if block_slice is None:
        return _inject_local_point_gaps(gapped)

    start_idx, end_idx = block_slice
    gapped.loc[gapped.index[start_idx : end_idx + 1], ["temp", "psal"]] = np.nan

    if extra_points:
        forbidden = set(range(start_idx - 1, end_idx + 2))
        extra = _pick_isolated_indices(gapped["pres"].to_numpy(dtype=float), forbidden=forbidden, count=2)
        for idx in extra:
            gapped.loc[gapped.index[idx], ["temp", "psal"]] = np.nan

    return gapped


def _apply_missingness(selected_profiles: list[pd.DataFrame]) -> list[pd.DataFrame]:
    gapped_profiles: list[pd.DataFrame] = []
    for idx, profile in enumerate(selected_profiles):
        mode = idx % 3
        if mode == 0:
            gapped_profiles.append(_inject_block_gaps(profile, extra_points=False))
        elif mode == 1:
            gapped_profiles.append(_inject_local_point_gaps(profile))
        else:
            gapped_profiles.append(_inject_block_gaps(profile, extra_points=True))
    return gapped_profiles


def _select_profiles(spec: DatasetSpec, core_profiles: list[pd.DataFrame], bgc_profiles: list[pd.DataFrame]) -> pd.DataFrame:
    if spec.source == "core":
        selected = core_profiles[: spec.profile_count]
    elif spec.source == "bgc":
        selected = bgc_profiles[: spec.profile_count]
    else:
        core_count = spec.profile_count // 2
        bgc_count = spec.profile_count - core_count
        selected = core_profiles[:core_count] + bgc_profiles[:bgc_count]

    if len(selected) != spec.profile_count:
        raise RuntimeError(f"Dataset `{spec.filename}` expected {spec.profile_count} profiles, got {len(selected)}.")

    selected = _apply_missingness(selected)
    dataset = pd.concat(selected, ignore_index=True)
    dataset = dataset.sort_values(["pres", "profile_id"], kind="stable").reset_index(drop=True)
    dataset["profile_id"] = dataset["profile_id"].astype("string")
    return dataset


def _write_dataset(frame: pd.DataFrame, target_path: Path, *, file_type: str) -> None:
    if file_type == "csv":
        frame.to_csv(target_path, index=False, encoding="utf-8")
        return
    if file_type == "txt":
        frame.to_csv(target_path, index=False, sep="\t", encoding="utf-8")
        return
    if file_type == "xlsx":
        with pd.ExcelWriter(target_path, engine="openpyxl") as writer:
            frame.to_excel(writer, index=False, sheet_name="profiles")
        return
    raise ValueError(f"Unsupported export type: {file_type}")


def _smoke_test_dataset(path: Path) -> dict[str, object]:
    load_result = load_and_validate_user_table(path)
    if not load_result.validation.is_valid:
        raise RuntimeError(f"{path.name} failed validation: {load_result.validation.errors}")

    preprocessing = preprocess_scientific_dataframe(load_result.prepared_df)
    catalog = build_profile_catalog(load_result.prepared_df, preprocessing_batch=preprocessing)

    if catalog.empty or len(preprocessing.profiles) == 0:
        raise RuntimeError(f"{path.name} did not produce a usable profile catalog.")

    subset_ids = load_result.prepared_df["profile_id"].dropna().astype(str).unique()[:3]
    subset = load_result.prepared_df.loc[load_result.prepared_df["profile_id"].astype(str).isin(subset_ids)].copy()
    if subset.empty:
        raise RuntimeError(f"{path.name} does not contain a smoke-test subset.")

    imputation_summary = summarize_imputation_batch(load_result.prepared_df)
    if imputation_summary.empty:
        raise RuntimeError(f"{path.name} failed imputation analytics.")
    if not {"block", "local", "mixed"}.issubset(set(imputation_summary["gap_type"].astype(str))):
        raise RuntimeError(f"{path.name} does not expose all required gap types.")
    if int((imputation_summary["missing_level_count"] > 0).sum()) != int(len(imputation_summary)):
        raise RuntimeError(f"{path.name} contains profiles without injected gaps.")

    structure_summary = summarize_vertical_structure_batch(subset)
    bgc_summary = summarize_bgc_batch(subset)
    if imputation_summary.empty or structure_summary.empty or bgc_summary.empty:
        raise RuntimeError(f"{path.name} failed downstream batch analytics.")

    gap_counts = imputation_summary["gap_type"].value_counts().to_dict()
    return {
        "validation_errors": len(load_result.validation.errors),
        "validation_warnings": len(load_result.validation.warnings),
        "catalog_profiles": int(catalog["profile_id"].nunique()),
        "preprocessed_profiles": int(preprocessing.summary["profile_count"]),
        "mean_coverage": round(float(preprocessing.summary["mean_coverage"]), 4),
        "subset_batch_profiles": int(structure_summary["profile_id"].nunique()),
        "profiles_with_gaps": int((imputation_summary["missing_level_count"] > 0).sum()),
        "block_profiles": int(gap_counts.get("block", 0)),
        "local_profiles": int(gap_counts.get("local", 0)),
        "mixed_profiles": int(gap_counts.get("mixed", 0)),
    }


def _build_manifest_row(spec: DatasetSpec, frame: pd.DataFrame, target_path: Path, smoke: dict[str, object]) -> dict[str, object]:
    return {
        "dataset": spec.filename,
        "source": spec.source,
        "format": spec.file_type,
        "profiles": int(frame["profile_id"].nunique(dropna=True)),
        "rows": int(len(frame)),
        "has_lat": bool(frame["lat"].notna().all()),
        "has_lon": bool(frame["lon"].notna().all()),
        "has_juld": bool(frame["juld"].notna().all()),
        "path": str(target_path),
        **smoke,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    max_core_profiles = max(spec.profile_count for spec in DATASET_SPECS if spec.source in {"core", "mixed"})
    max_bgc_profiles = max(spec.profile_count for spec in DATASET_SPECS if spec.source in {"bgc", "mixed"})

    core_profiles = _collect_profiles(LEGACY_ARGO_DATA_DIR, source_kind="core", target_profiles=max_core_profiles)
    bgc_profiles = _collect_profiles(LEGACY_BGC_DATA_DIR, source_kind="bgc", target_profiles=max_bgc_profiles)

    manifest_rows: list[dict[str, object]] = []
    for spec in DATASET_SPECS:
        frame = _select_profiles(spec, core_profiles, bgc_profiles)
        target_path = OUTPUT_DIR / spec.filename
        _write_dataset(frame, target_path, file_type=spec.file_type)
        smoke = _smoke_test_dataset(target_path)
        manifest_rows.append(_build_manifest_row(spec, frame, target_path, smoke))

    manifest = pd.DataFrame(manifest_rows).sort_values(["source", "format", "profiles"], kind="stable")
    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8")

    print("Demo datasets built successfully.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
