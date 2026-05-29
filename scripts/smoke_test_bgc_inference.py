from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import load_bgc_model_and_artifacts, predict_bgc_for_dataframe


def main() -> None:
    artifacts = load_bgc_model_and_artifacts()
    csv_path = ROOT_DIR / "artifacts" / "demo_datasets" / "bgc_argo_demo_small.csv"
    frame = pd.read_csv(csv_path)
    prediction = None
    used_profile = None
    for profile_id, profile_frame in frame.groupby("profile_id"):
        try:
            prediction = predict_bgc_for_dataframe(profile_frame, artifacts=artifacts)
            used_profile = profile_id
            break
        except ValueError:
            continue

    if prediction is None or used_profile is None:
        raise RuntimeError("Smoke test could not find a demo profile with enough valid levels.")

    required_columns = {"pred_doxy", "pred_chla", "pred_bbp700", "core_valid"}
    missing = required_columns.difference(prediction.columns)
    if missing:
        raise RuntimeError(f"Prediction output is missing columns: {sorted(missing)}")

    print("Smoke test passed.")
    print(f"artifact_tag={artifacts.artifact_tag or 'legacy'}")
    print(f"source_file={csv_path.name}")
    print(f"profile_id={used_profile}")
    print(f"rows={len(prediction)}")
    print(f"valid_levels={int(prediction['core_valid'].sum())}")
    print(prediction.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
