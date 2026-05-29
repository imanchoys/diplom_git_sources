from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import summarize_bgc_batch


def load_sample_frame() -> pd.DataFrame:
    csv_path = ROOT_DIR / "artifacts" / "demo_datasets" / "bgc_argo_demo_small.csv"
    usecols = ["profile_id", "pres", "temp", "psal", "lat", "lon", "juld"]
    frame = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    chosen_ids = frame["profile_id"].dropna().astype(str).unique()[:3]
    subset = frame.loc[frame["profile_id"].astype(str).isin(chosen_ids)].copy()
    if subset.empty:
        raise RuntimeError("Could not build sample frame for BGC batch smoke test.")
    return subset


def main() -> None:
    frame = load_sample_frame()
    summary = summarize_bgc_batch(frame)
    required_columns = {
        "profile_id",
        "bgc_available",
        "bgc_valid_level_count",
        "pred_doxy_mean",
        "pred_chla_max",
        "pred_bbp700_mean",
    }
    if not required_columns.issubset(summary.columns):
        raise RuntimeError("BGC batch summary is missing required columns.")
    if summary.empty:
        raise RuntimeError("BGC batch summary should not be empty.")

    print("BGC batch smoke test passed.")
    print(summary.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
