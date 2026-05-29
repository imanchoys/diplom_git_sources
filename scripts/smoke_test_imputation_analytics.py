from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import (
    analyze_imputation_profile,
    load_imputation_artifacts,
    preprocess_scientific_dataframe,
    summarize_imputation_batch,
    summarize_vertical_structure_batch,
    summarize_vertical_structure_profile,
)


def build_test_frame() -> pd.DataFrame:
    csv_path = ROOT_DIR / "artifacts" / "demo_datasets" / "argo_core_demo_small.csv"
    frame = pd.read_csv(csv_path)
    first_profile_id = frame["profile_id"].dropna().iloc[0]
    frame = frame.loc[frame["profile_id"] == first_profile_id].copy()
    frame["profile_id"] = "analytics_profile"
    block_mask = frame["pres"].between(180.0, 520.0)
    sparse_mask = frame["pres"].between(900.0, 940.0)
    frame.loc[block_mask, ["temp", "psal"]] = float("nan")
    frame.loc[sparse_mask, "temp"] = float("nan")
    return frame


def main() -> None:
    frame = build_test_frame()
    artifacts = load_imputation_artifacts()
    analytics = analyze_imputation_profile(
        frame["pres"].to_numpy(),
        frame["temp"].to_numpy(),
        frame["psal"].to_numpy(),
        artifacts=artifacts,
    )
    batch_summary = summarize_imputation_batch(frame, artifacts=artifacts)
    preprocessing_batch = preprocess_scientific_dataframe(frame)
    structure_profile = summarize_vertical_structure_profile(preprocessing_batch.profiles[0])
    structure_batch = summarize_vertical_structure_batch(frame)

    required_summary_keys = {
        "gap_type",
        "coverage",
        "missing_fraction",
        "used_method",
        "input_quality",
        "low_reliability_fraction",
    }
    if not required_summary_keys.issubset(analytics.summary):
        raise RuntimeError("Analytics summary does not contain the required keys.")
    if analytics.level_diagnostics.empty:
        raise RuntimeError("Level diagnostics should not be empty.")
    if batch_summary.empty or "profile_id" not in batch_summary.columns:
        raise RuntimeError("Batch summary is missing expected rows or columns.")
    if "temp_grad_peak_depth_dbar" not in structure_profile.summary:
        raise RuntimeError("Vertical structure profile summary is missing gradient depth.")
    if structure_batch.empty or "doxy_min_depth_dbar" not in structure_batch.columns:
        raise RuntimeError("Vertical structure batch summary is missing BGC-derived depths.")

    print("Imputation analytics smoke test passed.")
    print("gap_type=", analytics.summary["gap_type"])
    print("used_method=", analytics.summary["used_method"])
    print("input_quality=", analytics.summary["input_quality"])
    print("temp_grad_peak_depth=", structure_profile.summary["temp_grad_peak_depth_dbar"])
    print(batch_summary.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
