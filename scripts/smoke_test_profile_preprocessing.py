from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import preprocess_scientific_dataframe


def load_real_profile_frame() -> pd.DataFrame:
    csv_path = ROOT_DIR / "artifacts" / "demo_datasets" / "bgc_argo_demo_small.csv"
    usecols = ["profile_id", "pres", "temp", "psal", "lat", "lon", "juld"]
    frame = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    first_profile_id = frame["profile_id"].dropna().iloc[0]
    profile_frame = frame.loc[frame["profile_id"] == first_profile_id].copy()
    if profile_frame.empty:
        raise RuntimeError("Could not extract a real profile frame for smoke test.")
    return profile_frame


def main() -> None:
    frame = load_real_profile_frame()
    result = preprocess_scientific_dataframe(frame)
    if result.summary["profile_count"] != 1:
        raise RuntimeError(f"Expected a single preprocessed profile, got {result.summary['profile_count']}.")

    profile = result.profiles[0]
    if profile.x_raw.shape[-1] != 2 or profile.gradients.shape[-1] != 2:
        raise RuntimeError("Unexpected tensor shape in preprocessing output.")
    if profile.meta_features.shape[0] != 5:
        raise RuntimeError("Meta-feature vector should have length 5.")

    print("Scientific preprocessing smoke test passed.")
    print("profile_key:", profile.profile_key)
    print("coverage:", round(profile.coverage, 4))
    print("valid_levels:", profile.valid_level_count)
    print("meta_features:", profile.meta_features.tolist())


if __name__ == "__main__":
    main()
