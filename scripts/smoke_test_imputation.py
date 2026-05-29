from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import (
    detect_missingness_pattern,
    impute_profile_hybrid,
    impute_profile_with_block_model,
    impute_profile_with_pchip,
    load_imputation_artifacts,
)


def main() -> None:
    csv_path = ROOT_DIR / "artifacts" / "demo_datasets" / "argo_core_demo_small.csv"
    frame = pd.read_csv(csv_path)
    first_profile_id = frame["profile_id"].dropna().iloc[0]
    frame = frame.loc[frame["profile_id"] == first_profile_id].copy()
    if frame.empty:
        raise RuntimeError("Could not extract a usable core profile for imputation smoke test.")

    block_mask = frame["pres"].between(200.0, 600.0)
    frame.loc[block_mask, ["temp", "psal"]] = float("nan")

    artifacts = load_imputation_artifacts()
    pattern = detect_missingness_pattern(
        frame["pres"].to_numpy(),
        frame["temp"].to_numpy(),
        frame["psal"].to_numpy(),
        artifacts=artifacts,
    )
    pchip_out = impute_profile_with_pchip(
        frame["pres"].to_numpy(),
        frame["temp"].to_numpy(),
        frame["psal"].to_numpy(),
        artifacts=artifacts,
    )
    block_out = impute_profile_with_block_model(
        frame["pres"].to_numpy(),
        frame["temp"].to_numpy(),
        frame["psal"].to_numpy(),
        artifacts=artifacts,
    )
    hybrid_out = impute_profile_hybrid(
        frame["pres"].to_numpy(),
        frame["temp"].to_numpy(),
        frame["psal"].to_numpy(),
        artifacts=artifacts,
    )

    required_cols = {"temp_imputed", "psal_imputed", "temp_missing", "psal_missing", "core_valid"}
    for name, output in [("pchip", pchip_out), ("block", block_out), ("hybrid", hybrid_out)]:
        missing = required_cols.difference(output.columns)
        if missing:
            raise RuntimeError(f"{name} output is missing columns: {sorted(missing)}")

    print("Imputation smoke test passed.")
    print(f"source_file={csv_path.name}")
    print(f"pattern={pattern['pattern']}")
    print(f"missing_points={pattern['total_missing_count']}")
    print(hybrid_out.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
