from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import tempfile

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import load_and_validate_user_table


def build_sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pressure_dbar": [0.0, 10.0, 20.0, 30.0],
            "Temperature_C": [10.2, 10.1, 9.9, 9.8],
            "Salinity": [34.9, 35.0, 35.1, 35.2],
            "Latitude": [59.9, 59.9, 59.9, 59.9],
            "Longitude": [30.3, 30.3, 30.3, 30.3],
            "profile": ["cast_001", "cast_001", "cast_001", "cast_001"],
        }
    )


def main() -> None:
    df = build_sample_dataframe()

    csv_result = load_and_validate_user_table(df.to_csv(index=False).encode("utf-8"), filename="sample.csv")
    txt_result = load_and_validate_user_table(df.to_csv(index=False, sep="\t").encode("utf-8"), filename="sample.txt")

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        df.to_excel(tmp_path, index=False)
        xlsx_result = load_and_validate_user_table(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    for name, result in [("csv", csv_result), ("txt", txt_result), ("xlsx", xlsx_result)]:
        if not result.validation.is_valid:
            raise RuntimeError(f"{name} result failed validation: {result.validation.errors}")
        if result.detection.mapping["pres"] is None or result.detection.mapping["temp"] is None or result.detection.mapping["psal"] is None:
            raise RuntimeError(f"{name} auto-detection did not map required columns.")

    manual_df = pd.DataFrame({"depth": [0, 10], "theta": [1.0, 2.0], "salt_like": [34.0, 34.1]})
    manual_result = load_and_validate_user_table(manual_df.to_csv(index=False).encode("utf-8"), filename="manual.csv")
    if manual_result.manual_mapping is None:
        raise RuntimeError("Manual mapping payload was expected but not returned.")

    print("Input files smoke test passed.")
    print("csv mapping:", csv_result.detection.mapping)
    print("txt mapping:", txt_result.detection.mapping)
    print("xlsx mapping:", xlsx_result.detection.mapping)
    print("manual mapping required:", manual_result.manual_mapping is not None)


if __name__ == "__main__":
    main()
