from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.services.bgc_inference import load_bgc_model_and_artifacts, predict_bgc_for_profile


def _iter_profile_groups(frame: pd.DataFrame):
    if "profile_id" in frame.columns and frame["profile_id"].notna().any():
        for profile_id, group in frame.groupby("profile_id", sort=False, dropna=False):
            key = str(profile_id) if pd.notna(profile_id) else "profile_000"
            yield key, group.copy()
    else:
        yield "profile_000", frame.copy()


def predict_bgc_batch_map(frame: pd.DataFrame) -> dict[str, pd.DataFrame | None]:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    required = {"pres", "temp", "psal"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    artifacts = load_bgc_model_and_artifacts()
    predictions_by_profile: dict[str, pd.DataFrame | None] = {}

    for profile_key, group in _iter_profile_groups(frame):
        ordered = group.sort_values("pres", kind="stable")
        row0 = ordered.iloc[0]
        try:
            predictions_by_profile[profile_key] = predict_bgc_for_profile(
                pres=ordered["pres"].to_numpy(dtype=float),
                temp=ordered["temp"].to_numpy(dtype=float),
                psal=ordered["psal"].to_numpy(dtype=float),
                lat=row0["lat"] if "lat" in ordered.columns else np.nan,
                lon=row0["lon"] if "lon" in ordered.columns else np.nan,
                juld=row0["juld"] if "juld" in ordered.columns else np.nan,
                profile_id=profile_key,
                artifacts=artifacts,
            )
        except Exception:
            predictions_by_profile[profile_key] = None

    return predictions_by_profile


def summarize_bgc_batch(
    frame: pd.DataFrame,
    *,
    predictions_by_profile: dict[str, pd.DataFrame | None] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input DataFrame is empty.")

    predictions_map = predictions_by_profile if predictions_by_profile is not None else predict_bgc_batch_map(frame)
    rows: list[dict[str, Any]] = []

    for profile_key, _group in _iter_profile_groups(frame):
        pred_df = predictions_map.get(profile_key)
        if pred_df is None or pred_df.empty:
            rows.append(
                {
                    "profile_id": profile_key,
                    "bgc_available": False,
                    "bgc_valid_level_count": 0,
                    "pred_doxy_mean": np.nan,
                    "pred_doxy_min": np.nan,
                    "pred_chla_mean": np.nan,
                    "pred_chla_max": np.nan,
                    "pred_bbp700_mean": np.nan,
                    "pred_bbp700_max": np.nan,
                }
            )
            continue

        valid = pred_df["core_valid"].to_numpy(dtype=int).astype(bool)
        valid_count = int(valid.sum())
        if valid_count == 0:
            rows.append(
                {
                    "profile_id": profile_key,
                    "bgc_available": False,
                    "bgc_valid_level_count": 0,
                    "pred_doxy_mean": np.nan,
                    "pred_doxy_min": np.nan,
                    "pred_chla_mean": np.nan,
                    "pred_chla_max": np.nan,
                    "pred_bbp700_mean": np.nan,
                    "pred_bbp700_max": np.nan,
                }
            )
            continue

        rows.append(
            {
                "profile_id": profile_key,
                "bgc_available": True,
                "bgc_valid_level_count": valid_count,
                "pred_doxy_mean": float(pred_df.loc[valid, "pred_doxy"].mean()),
                "pred_doxy_min": float(pred_df.loc[valid, "pred_doxy"].min()),
                "pred_chla_mean": float(pred_df.loc[valid, "pred_chla"].mean()),
                "pred_chla_max": float(pred_df.loc[valid, "pred_chla"].max()),
                "pred_bbp700_mean": float(pred_df.loc[valid, "pred_bbp700"].mean()),
                "pred_bbp700_max": float(pred_df.loc[valid, "pred_bbp700"].max()),
            }
        )

    return pd.DataFrame(rows)
