from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from app.services import (
    analyze_imputation_profile,
    export_analysis_run,
    impute_profile_hybrid,
    load_and_validate_user_table,
    predict_bgc_for_profile,
    preprocess_scientific_dataframe,
    summarize_bgc_batch,
    summarize_imputation_batch,
    summarize_vertical_structure_batch,
)


def main() -> None:
    source_path = ROOT / "artifacts" / "demo_datasets" / "bgc_argo_demo_small.csv"
    load_result = load_and_validate_user_table(source_path)
    prepared_df = load_result.prepared_df.copy()
    prepared_df = prepared_df.loc[prepared_df["pres"].ge(0) | prepared_df["pres"].isna()].copy()
    if prepared_df.empty:
        raise RuntimeError("Prepared DataFrame became empty after QC-friendly filtering.")

    preprocessing = preprocess_scientific_dataframe(prepared_df)
    if not preprocessing.profiles:
        raise RuntimeError("No profiles available after preprocessing.")

    selected_profile = None
    profile_frame = None
    hybrid_df = None
    imputation_summary = None
    bgc_df = None
    for profile in preprocessing.profiles:
        candidate = prepared_df.loc[prepared_df["profile_id"].astype("string") == str(profile.profile_key)].copy()
        if candidate.empty:
            continue
        try:
            hybrid_df = impute_profile_hybrid(
                pres=candidate["pres"].to_numpy(dtype=float),
                temp=candidate["temp"].to_numpy(dtype=float),
                psal=candidate["psal"].to_numpy(dtype=float),
            )
            imputation_summary = analyze_imputation_profile(
                pres=candidate["pres"].to_numpy(dtype=float),
                temp=candidate["temp"].to_numpy(dtype=float),
                psal=candidate["psal"].to_numpy(dtype=float),
            ).summary
            row0 = candidate.iloc[0]
            bgc_df = predict_bgc_for_profile(
                pres=candidate["pres"].to_numpy(dtype=float),
                temp=candidate["temp"].to_numpy(dtype=float),
                psal=candidate["psal"].to_numpy(dtype=float),
                lat=row0["lat"] if "lat" in candidate.columns else float("nan"),
                lon=row0["lon"] if "lon" in candidate.columns else float("nan"),
                juld=row0["juld"] if "juld" in candidate.columns else float("nan"),
                profile_id=str(profile.profile_key),
            )
            selected_profile = profile
            profile_frame = candidate
            break
        except Exception:
            continue

    if selected_profile is None or profile_frame is None or hybrid_df is None or imputation_summary is None or bgc_df is None:
        raise RuntimeError("Could not find a profile suitable for full demo-flow inference.")

    batch_frame = prepared_df.loc[prepared_df["profile_id"].isin(prepared_df["profile_id"].dropna().unique()[:3])].copy()
    imputation_batch = summarize_imputation_batch(batch_frame)
    structure_batch = summarize_vertical_structure_batch(batch_frame)
    bgc_batch = summarize_bgc_batch(batch_frame)

    export_result = export_analysis_run(
        run_kind="demo_flow",
        source_name=source_path.name,
        profile_id=str(selected_profile.profile_key),
        tables={
            "prepared_input": prepared_df.head(500),
            "profile_hybrid": hybrid_df,
            "profile_bgc": bgc_df,
            "batch_imputation": imputation_batch,
            "batch_structure": structure_batch,
            "batch_bgc": bgc_batch,
        },
        charts={},
        summary={
            "source_name": source_path.name,
            "profile_id": selected_profile.profile_key,
            "imputation_summary": imputation_summary,
            "batch_profiles": int(imputation_batch["profile_id"].nunique()),
        },
    )

    assert export_result.run_dir.exists()
    assert export_result.summary_path.exists()
    assert export_result.manifest_path.exists()

    print("Demo flow smoke-test passed.")
    print(f"Run directory: {export_result.run_dir}")


if __name__ == "__main__":
    main()
