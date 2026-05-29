from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.layout import render_footer, render_hero, render_sidebar, render_text_page_link, setup_page
from app.services import (
    analyze_imputation_profile,
    detect_missingness_pattern,
    export_analysis_run,
    impute_profile_hybrid,
    impute_profile_with_block_model,
    impute_profile_with_pchip,
    load_imputation_artifacts,
    predict_bgc_for_profile,
    summarize_vertical_structure_profile,
)

SESSION_KEYS = {
    "dataset_ready": "input_dataset_ready",
    "prepared_df": "input_prepared_df",
    "source_name": "input_source_name",
    "preprocessing": "scientific_preprocessing_batch",
    "validation": "input_validation",
    "selected_profile": "profile_lab_selected_profile",
    "imputation_bundle": "profile_lab_imputation_bundle",
    "bgc_bundle": "profile_lab_bgc_bundle",
    "last_export_dir": "profile_lab_last_export_dir",
}


def _format_float(value: Any, digits: int = 3, suffix: str = "") -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(numeric):
        return "n/a"
    return f"{numeric:.{digits}f}{suffix}"


def _format_date(value: Any) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return "n/a"
    return timestamp.strftime("%Y-%m-%d")


def _metadata_completeness(profile) -> str:
    if np.isfinite(float(profile.lat)) and np.isfinite(float(profile.lon)) and np.isfinite(float(profile.juld)):
        return "полные"
    if np.isfinite(float(profile.lat)) or np.isfinite(float(profile.lon)) or np.isfinite(float(profile.juld)):
        return "частичные"
    return "отсутствуют"


def _applied_method_label(method_code: str) -> str:
    mapping = {
        "pchip": "PCHIP",
        "improved_block_net": "Improved BLOCK Net",
    }
    return mapping.get(str(method_code), str(method_code))


def _restoration_reliability_label(analytics_summary: dict[str, Any]) -> tuple[str, str]:
    coverage = float(analytics_summary["coverage"])
    low_rel = float(analytics_summary["low_reliability_fraction"])
    missing_fraction = float(analytics_summary["missing_fraction"])
    if coverage >= 0.80 and low_rel <= 0.10 and missing_fraction <= 0.15:
        return "высокая", "профиль хорошо покрыт данными, а доля зон осторожной интерпретации невелика."
    if coverage >= 0.60 and low_rel <= 0.30 and missing_fraction <= 0.35:
        return "умеренная", "восстановление выглядит устойчивым, но часть глубинных уровней требует осторожной интерпретации."
    return "ограниченная", "в профиле заметна существенная доля восстановленных или менее надёжных уровней."


def _bgc_readiness_label(profile, analytics_summary: dict[str, Any]) -> tuple[str, str]:
    coverage = float(analytics_summary["coverage"])
    valid_levels = int(profile.valid_level_count)
    full_meta = np.isfinite(float(profile.lat)) and np.isfinite(float(profile.lon)) and np.isfinite(float(profile.juld))
    if valid_levels >= 40 and coverage >= 0.70 and full_meta:
        return "готов", "физический профиль достаточно плотный, а координаты и время доступны."
    if valid_levels >= 24 and coverage >= 0.50:
        if full_meta:
            return "ограниченно готов", "BGC-инференс возможен, но профиль покрыт не полностью."
        return "ограниченно готов", "BGC-инференс возможен, но часть метаданных отсутствует."
    return "не рекомендуется", "для устойчивого BGC-инференса профилю не хватает валидных уровней или покрытия по глубине."


def _profile_options(preprocessing_batch) -> list[str]:
    return [profile.profile_key for profile in preprocessing_batch.profiles]


def _get_profile_frame(prepared_df: pd.DataFrame, profile_key: str) -> pd.DataFrame:
    if "profile_id" in prepared_df.columns and prepared_df["profile_id"].notna().any():
        return prepared_df.loc[prepared_df["profile_id"].astype("string") == str(profile_key)].copy()
    return prepared_df.copy()


def _find_preprocessed_profile(preprocessing_batch, profile_key: str):
    for profile in preprocessing_batch.profiles:
        if profile.profile_key == profile_key:
            return profile
    raise KeyError(f"Profile `{profile_key}` was not found in preprocessing batch.")


def _raw_depth_range(profile_frame: pd.DataFrame) -> tuple[float, float]:
    if "pres" not in profile_frame.columns or not profile_frame["pres"].notna().any():
        return np.nan, np.nan
    return float(profile_frame["pres"].min()), float(profile_frame["pres"].max())


def _build_raw_profile_chart(profile_frame: pd.DataFrame, channel: str, value_label: str, unit_label: str, color: str):
    chart_df = profile_frame.loc[profile_frame["pres"].notna() & profile_frame[channel].notna(), ["pres", channel]].copy()
    chart_df = chart_df.sort_values("pres")
    chart_df.columns = ["Pressure, dbar", value_label]

    line = (
        alt.Chart(chart_df)
        .mark_line(strokeWidth=2.2, color=color)
        .encode(
            x=alt.X(f"{value_label}:Q", title=f"{value_label}, {unit_label}"),
            y=alt.Y("Pressure, dbar:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip(f"{value_label}:Q", format=".4f"),
            ],
        )
    )
    points = (
        alt.Chart(chart_df)
        .mark_circle(size=28, opacity=0.6, color=color)
        .encode(
            x=alt.X(f"{value_label}:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip(f"{value_label}:Q", format=".4f"),
            ],
        )
    )
    return (line + points).properties(height=360).interactive()


def _build_profile_gap_overlay_chart(
    profile_frame: pd.DataFrame,
    restored_df: pd.DataFrame,
    *,
    channel: str,
    title: str,
    unit_label: str,
):
    raw_df = profile_frame.loc[profile_frame["pres"].notna() & profile_frame[channel].notna(), ["pres", channel]].copy()
    raw_df = raw_df.sort_values("pres")
    raw_df.columns = ["Pressure, dbar", "Value"]

    gap_df = restored_df.loc[
        restored_df["core_valid"].eq(1)
        & restored_df[f"{channel}_missing"].eq(1)
        & restored_df[f"{channel}_imputed"].notna(),
        ["pres", f"{channel}_imputed"],
    ].copy()
    gap_df.columns = ["Pressure, dbar", "Value"]

    raw_layer = (
        alt.Chart(raw_df)
        .mark_line(strokeWidth=2.0, color="#6B7482")
        .encode(
            x=alt.X("Value:Q", title=f"{title}, {unit_label}"),
            y=alt.Y("Pressure, dbar:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f", title=title),
            ],
        )
    )
    raw_points = (
        alt.Chart(raw_df)
        .mark_circle(size=20, color="#6B7482", opacity=0.55)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f", title=title),
            ],
        )
    )

    if gap_df.empty:
        return (raw_layer + raw_points).properties(height=390).interactive()

    gap_line = (
        alt.Chart(gap_df)
        .mark_line(strokeWidth=3.0, color="#B44E3A")
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f", title=f"{title} restored"),
            ],
        )
    )
    gap_points = (
        alt.Chart(gap_df)
        .mark_circle(size=60, color="#B44E3A", opacity=0.95)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f", title=f"{title} restored"),
            ],
        )
    )
    return (raw_layer + raw_points + gap_line + gap_points).properties(height=390).interactive()


def _build_missing_mask_chart(reference_df: pd.DataFrame):
    rows: list[dict[str, Any]] = []
    for row in reference_df.itertuples(index=False):
        core_valid = int(getattr(row, "core_valid"))
        temp_missing = int(getattr(row, "temp_missing"))
        psal_missing = int(getattr(row, "psal_missing"))
        if core_valid == 0:
            status = "Outside valid range"
        elif temp_missing == 1 and psal_missing == 1:
            status = "Gap in temp and salinity"
        elif temp_missing == 1:
            status = "Gap in temperature"
        elif psal_missing == 1:
            status = "Gap in salinity"
        else:
            status = "Observed"

        rows.append(
            {
                "Pressure, dbar": float(getattr(row, "pres")),
                "Column": "Profile status",
                "State": status,
            }
        )

    mask_df = pd.DataFrame(rows)
    return (
        alt.Chart(mask_df)
        .mark_rect()
        .encode(
            x=alt.X("Column:N", title=None),
            y=alt.Y("Pressure, dbar:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            color=alt.Color(
                "State:N",
                title=None,
                scale=alt.Scale(
                    domain=["Observed", "Gap in temperature", "Gap in salinity", "Gap in temp and salinity", "Outside valid range"],
                    range=["#1F5A94", "#D07C34", "#3D79B5", "#C05A3D", "#EFF3F8"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Column:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("State:N"),
            ],
        )
        .properties(height=320)
        .interactive()
    )


def _build_restoration_chart(
    profile_frame: pd.DataFrame,
    restored_df: pd.DataFrame,
    *,
    channel: str,
    title: str,
    unit_label: str,
    restored_label: str,
    restored_color: str,
):
    raw_df = profile_frame.loc[profile_frame["pres"].notna() & profile_frame[channel].notna(), ["pres", channel]].copy()
    raw_df = raw_df.sort_values("pres")
    raw_df["Series"] = "Raw observations"
    raw_df.columns = ["Pressure, dbar", "Value", "Series"]

    observed_df = restored_df.loc[restored_df["core_valid"].eq(1) & restored_df[f"{channel}_input"].notna(), ["pres", f"{channel}_input"]].copy()
    observed_df["Series"] = "Masked / observed on grid"
    observed_df.columns = ["Pressure, dbar", "Value", "Series"]

    restored_curve = restored_df.loc[restored_df["core_valid"].eq(1) & restored_df[f"{channel}_imputed"].notna(), ["pres", f"{channel}_imputed"]].copy()
    restored_curve["Series"] = restored_label
    restored_curve.columns = ["Pressure, dbar", "Value", "Series"]

    missing_points = restored_df.loc[
        restored_df["core_valid"].eq(1) & restored_df[f"{channel}_missing"].eq(1) & restored_df[f"{channel}_imputed"].notna(),
        ["pres", f"{channel}_imputed"],
    ].copy()
    missing_points["Series"] = "Gap levels"
    missing_points.columns = ["Pressure, dbar", "Value", "Series"]

    raw_layer = (
        alt.Chart(raw_df)
        .mark_line(strokeWidth=1.8, color="#5E6875", opacity=0.7)
        .encode(
            x=alt.X("Value:Q", title=f"{title}, {unit_label}"),
            y=alt.Y("Pressure, dbar:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    raw_points = (
        alt.Chart(raw_df)
        .mark_circle(size=18, color="#5E6875", opacity=0.55)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    observed_points = (
        alt.Chart(observed_df)
        .mark_square(size=34, color="#1F5A94", opacity=0.78)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    restored_layer = (
        alt.Chart(restored_curve)
        .mark_line(strokeWidth=2.8, color=restored_color)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    gap_points = (
        alt.Chart(missing_points)
        .mark_circle(size=46, color=restored_color, opacity=0.95)
        .encode(
            x=alt.X("Value:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip("Value:Q", format=".4f"),
            ],
        )
    )
    return (raw_layer + raw_points + observed_points + restored_layer + gap_points).properties(height=400).interactive()


def _method_summary_table(pattern_info: dict[str, Any], hybrid_df: pd.DataFrame) -> pd.DataFrame:
    selected_method = hybrid_df["selected_method"].iloc[0] if "selected_method" in hybrid_df.columns else "n/a"
    return pd.DataFrame(
        [
            {"metric": "Detected pattern", "value": pattern_info["pattern"], "note": "runtime heuristic over gap geometry"},
            {"metric": "Missing levels", "value": int(pattern_info["total_missing_count"]), "note": "combined temperature + salinity mask"},
            {"metric": "Dominant span, dbar", "value": round(float(pattern_info["dominant_span_meters"]), 1), "note": "largest contiguous gap extent"},
            {"metric": "Dominant points", "value": int(pattern_info["dominant_points"]), "note": "grid levels in dominant gap"},
            {"metric": "Overlap ratio", "value": round(float(pattern_info["overlap_ratio"]), 3), "note": "shared temp/psal gap fraction"},
            {"metric": "Hybrid choice", "value": selected_method, "note": "method used for final restoration"},
        ]
    )


def _analytics_summary_table(analytics_summary: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "Gap type", "value": analytics_summary["gap_type"], "note": analytics_summary["gap_reason"]},
            {"metric": "Coverage", "value": round(float(analytics_summary["coverage"]), 3), "note": "valid levels / grid levels"},
            {"metric": "Missing fraction", "value": round(float(analytics_summary["missing_fraction"]), 3), "note": "missing levels / valid levels"},
            {"metric": "Input quality", "value": analytics_summary["input_quality"], "note": analytics_summary["input_quality_reason"]},
            {"metric": "Used method", "value": analytics_summary["used_method"], "note": analytics_summary["method_reason"]},
            {"metric": "Low-reliability share", "value": round(float(analytics_summary["low_reliability_fraction"]), 3), "note": "low-reliability levels / missing levels"},
        ]
    )


def _hybrid_explanation(pattern_info: dict[str, Any], hybrid_df: pd.DataFrame) -> str:
    selected_method = hybrid_df["selected_method"].iloc[0] if "selected_method" in hybrid_df.columns else "pchip"
    pattern = pattern_info["pattern"]
    span = float(pattern_info["dominant_span_meters"])
    points = int(pattern_info["dominant_points"])
    overlap = float(pattern_info["overlap_ratio"])
    total_missing = int(pattern_info["total_missing_count"])

    if pattern == "none":
        return (
            "Явных пропусков на общей глубинной сетке не найдено. Hybrid-режим выбирает `pchip`, "
            "потому что нейросетевая коррекция здесь не даёт содержательного выигрыша."
        )
    if pattern == "block":
        return (
            f"Обнаружен block-gap сценарий: {total_missing} пропущенных уровней, доминирующий разрыв "
            f"{span:.1f} dbar на {points} уровнях, overlap temp/psal = {overlap:.2f}. "
            f"Поэтому hybrid-режим выбирает `{selected_method}` как более подходящий для протяжённых совместных разрывов."
        )
    return (
        f"Обнаружен разреженный или короткий gap-паттерн: {total_missing} пропущенных уровней, "
        f"доминирующий разрыв {span:.1f} dbar на {points} уровнях, overlap temp/psal = {overlap:.2f}. "
        f"Поэтому hybrid-режим выбирает `{selected_method}` и опирается на локальную гладкую интерполяцию."
    )


def _compute_imputation_bundle(profile_frame: pd.DataFrame) -> dict[str, Any]:
    ordered = profile_frame.copy()
    if "pres" in ordered.columns:
        ordered = ordered.sort_values("pres", kind="stable")

    artifacts = load_imputation_artifacts()
    pattern_info = detect_missingness_pattern(
        pres=ordered["pres"].to_numpy(),
        temp=ordered["temp"].to_numpy(),
        psal=ordered["psal"].to_numpy(),
        artifacts=artifacts,
    )
    pchip_df = impute_profile_with_pchip(
        pres=ordered["pres"].to_numpy(),
        temp=ordered["temp"].to_numpy(),
        psal=ordered["psal"].to_numpy(),
        artifacts=artifacts,
    )
    block_df = impute_profile_with_block_model(
        pres=ordered["pres"].to_numpy(),
        temp=ordered["temp"].to_numpy(),
        psal=ordered["psal"].to_numpy(),
        artifacts=artifacts,
    )
    hybrid_df = impute_profile_hybrid(
        pres=ordered["pres"].to_numpy(),
        temp=ordered["temp"].to_numpy(),
        psal=ordered["psal"].to_numpy(),
        artifacts=artifacts,
    )
    analytics = analyze_imputation_profile(
        pres=ordered["pres"].to_numpy(),
        temp=ordered["temp"].to_numpy(),
        psal=ordered["psal"].to_numpy(),
        artifacts=artifacts,
        used_method=hybrid_df["selected_method"].iloc[0] if "selected_method" in hybrid_df.columns else None,
    )
    return {
        "pattern_info": pattern_info,
        "pchip_df": pchip_df,
        "block_df": block_df,
        "hybrid_df": hybrid_df,
        "analytics": analytics,
    }


def _build_reliability_chart(level_diagnostics: pd.DataFrame):
    chart_df = level_diagnostics.copy()
    chart_df["State"] = np.where(
        chart_df["core_valid"].eq(0),
        "Outside valid range",
        np.where(
            chart_df["low_reliability"].eq(1),
            "Low reliability",
            np.where(
                chart_df[["temp_missing", "psal_missing"]].max(axis=1).eq(1),
                "Standard reliability",
                "Observed / no gap",
            ),
        ),
    )
    return (
        alt.Chart(chart_df)
        .mark_rect()
        .encode(
            x=alt.X("State:N", title=None, sort=["Observed / no gap", "Standard reliability", "Low reliability", "Outside valid range"]),
            y=alt.Y("pres:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            color=alt.Color(
                "State:N",
                title=None,
                scale=alt.Scale(
                    domain=["Observed / no gap", "Standard reliability", "Low reliability", "Outside valid range"],
                    range=["#D9E5F4", "#77A7D8", "#C05A3D", "#EFF3F8"],
                ),
            ),
            tooltip=[
                alt.Tooltip("pres:Q", format=".1f", title="Pressure, dbar"),
                alt.Tooltip("State:N"),
                alt.Tooltip("reliability_reason:N", title="Reason"),
                alt.Tooltip("gap_span_meters:Q", format=".1f", title="Gap span, dbar"),
                alt.Tooltip("gap_points:Q", format=".0f", title="Gap points"),
            ],
        )
        .properties(height=320)
        .interactive()
    )


def _build_quality_legend_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Шкала": "Качество входа", "Категория": "high", "Пояснение": "Профиль хорошо покрыт данными, доля пропусков небольшая, структура удобна для восстановления."},
            {"Шкала": "Качество входа", "Категория": "moderate", "Пояснение": "Профиль в целом пригоден для анализа, но часть глубинного диапазона требует осторожной интерпретации."},
            {"Шкала": "Качество входа", "Категория": "limited", "Пояснение": "Профиль разрежен или содержит заметные gap-зоны, поэтому итоговое восстановление менее устойчиво."},
            {"Шкала": "Надёжность восстановления", "Категория": "высокая", "Пояснение": "Итоговый профиль устойчив: покрытие хорошее, а доля низконадёжных уровней невелика."},
            {"Шкала": "Надёжность восстановления", "Категория": "умеренная", "Пояснение": "Результат полезен для анализа, но часть уровней стоит трактовать осторожно."},
            {"Шкала": "Надёжность восстановления", "Категория": "ограниченная", "Пояснение": "В профиле велика доля восстановленных или менее надёжных уровней; выводы лучше делать аккуратно."},
        ]
    )


def _compute_bgc_bundle(profile_frame: pd.DataFrame, selected_profile) -> dict[str, Any]:
    ordered = profile_frame.copy()
    if "pres" in ordered.columns:
        ordered = ordered.sort_values("pres", kind="stable")

    row0 = ordered.iloc[0]
    bgc_df = predict_bgc_for_profile(
        pres=ordered["pres"].to_numpy(dtype=float),
        temp=ordered["temp"].to_numpy(dtype=float),
        psal=ordered["psal"].to_numpy(dtype=float),
        lat=row0["lat"] if "lat" in ordered.columns else np.nan,
        lon=row0["lon"] if "lon" in ordered.columns else np.nan,
        juld=row0["juld"] if "juld" in ordered.columns else np.nan,
        profile_id=str(selected_profile.profile_key),
    )

    warnings: list[str] = []
    if int(selected_profile.valid_level_count) < 24:
        warnings.append(
            "После приведения к глубинной сетке осталось мало валидных уровней; BGC-предсказания могут быть неустойчивыми."
        )
    elif int(selected_profile.valid_level_count) < 40:
        warnings.append(
            "Число валидных уровней ограничено; вертикальная структура для BGC-инференса восстановлена не полностью."
        )

    if not np.isfinite(float(selected_profile.lat)) or not np.isfinite(float(selected_profile.lon)) or not np.isfinite(float(selected_profile.juld)):
        warnings.append(
            "Отсутствуют `lat`, `lon` или `juld`; meta-features для пространственно-сезонного контекста будут частично обнулены."
        )

    if float(selected_profile.coverage) < 0.50:
        warnings.append(
            "Покрытие глубинной сетки слабое; модель получает ограниченный физический контекст по профилю."
        )
    elif float(selected_profile.coverage) < 0.70:
        warnings.append(
            "Покрытие глубинной сетки умеренное; интерпретацию BGC-профиля стоит делать с осторожностью."
        )

    warnings.append(
        "BBP700 по текущим результатам менее устойчив, чем DOXY и CHLA; интерпретируйте этот канал как ориентировочный."
    )
    return {"predictions": bgc_df, "warnings": warnings}


def _build_bgc_chart(predictions_df: pd.DataFrame, value_column: str, title: str, unit_label: str, color: str):
    chart_df = predictions_df.loc[
        predictions_df["core_valid"].eq(1) & predictions_df[value_column].notna(),
        ["pres", value_column],
    ].copy()
    chart_df.columns = ["Pressure, dbar", title]

    line = (
        alt.Chart(chart_df)
        .mark_line(strokeWidth=2.7, color=color)
        .encode(
            x=alt.X(f"{title}:Q", title=f"{title}, {unit_label}"),
            y=alt.Y("Pressure, dbar:Q", title="Pressure, dbar", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip(f"{title}:Q", format=".5f"),
            ],
        )
    )
    points = (
        alt.Chart(chart_df)
        .mark_circle(size=24, color=color, opacity=0.6)
        .encode(
            x=alt.X(f"{title}:Q"),
            y=alt.Y("Pressure, dbar:Q", scale=alt.Scale(reverse=True)),
            tooltip=[
                alt.Tooltip("Pressure, dbar:Q", format=".1f"),
                alt.Tooltip(f"{title}:Q", format=".5f"),
            ],
        )
    )
    return (line + points).properties(height=360).interactive()


def _build_vertical_structure_table(structure_summary: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "indicator": "Depth of max |dT/dp|",
                "value": round(float(structure_summary["temp_grad_peak_depth_dbar"]), 1) if np.isfinite(structure_summary["temp_grad_peak_depth_dbar"]) else np.nan,
                "units": "dbar",
            },
            {
                "indicator": "Depth of max |dS/dp|",
                "value": round(float(structure_summary["psal_grad_peak_depth_dbar"]), 1) if np.isfinite(structure_summary["psal_grad_peak_depth_dbar"]) else np.nan,
                "units": "dbar",
            },
            {
                "indicator": "Depth of oxygen minimum",
                "value": round(float(structure_summary["doxy_min_depth_dbar"]), 1) if np.isfinite(structure_summary["doxy_min_depth_dbar"]) else np.nan,
                "units": "dbar",
            },
            {
                "indicator": "Depth of chlorophyll maximum",
                "value": round(float(structure_summary["chla_max_depth_dbar"]), 1) if np.isfinite(structure_summary["chla_max_depth_dbar"]) else np.nan,
                "units": "dbar",
            },
            {
                "indicator": "Valid depth span",
                "value": round(float(structure_summary["valid_depth_span_dbar"]), 1) if np.isfinite(structure_summary["valid_depth_span_dbar"]) else np.nan,
                "units": "dbar",
            },
            {
                "indicator": "Temperature range",
                "value": round(float(structure_summary["temp_range_valid"]), 3) if np.isfinite(structure_summary["temp_range_valid"]) else np.nan,
                "units": "°C",
            },
            {
                "indicator": "Salinity range",
                "value": round(float(structure_summary["psal_range_valid"]), 3) if np.isfinite(structure_summary["psal_range_valid"]) else np.nan,
                "units": "PSU",
            },
        ]
    )


def _build_processed_profile_export_table(
    selected_profile,
    pchip_df: pd.DataFrame,
    block_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    bgc_df: pd.DataFrame | None,
) -> pd.DataFrame:
    export_df = pd.DataFrame(
        {
            "pres": selected_profile.grid.astype(np.float32),
            "temp_resampled": selected_profile.x_raw[:, 0].astype(np.float32),
            "psal_resampled": selected_profile.x_raw[:, 1].astype(np.float32),
            "temp_grad": selected_profile.gradients[:, 0].astype(np.float32),
            "psal_grad": selected_profile.gradients[:, 1].astype(np.float32),
            "core_valid": selected_profile.valid_mask[:, 0].astype(int),
            "temp_pchip": pchip_df["temp_imputed"].to_numpy(dtype=np.float32),
            "psal_pchip": pchip_df["psal_imputed"].to_numpy(dtype=np.float32),
            "temp_block": block_df["temp_imputed"].to_numpy(dtype=np.float32),
            "psal_block": block_df["psal_imputed"].to_numpy(dtype=np.float32),
            "temp_hybrid": hybrid_df["temp_imputed"].to_numpy(dtype=np.float32),
            "psal_hybrid": hybrid_df["psal_imputed"].to_numpy(dtype=np.float32),
            "temp_missing": hybrid_df["temp_missing"].to_numpy(dtype=int),
            "psal_missing": hybrid_df["psal_missing"].to_numpy(dtype=int),
        }
    )
    if bgc_df is not None:
        export_df["pred_doxy"] = bgc_df["pred_doxy"].to_numpy(dtype=np.float32)
        export_df["pred_chla"] = bgc_df["pred_chla"].to_numpy(dtype=np.float32)
        export_df["pred_bbp700"] = bgc_df["pred_bbp700"].to_numpy(dtype=np.float32)
    return export_df


def _build_profile_export_summary(
    *,
    source_name: str,
    selected_profile,
    profile_frame: pd.DataFrame,
    analytics_summary: dict[str, Any],
    pattern_info: dict[str, Any],
    bgc_df: pd.DataFrame | None,
    bgc_warnings: list[str],
    structure_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "source_name": source_name,
        "profile_id": selected_profile.profile_key,
        "profile_passport": {
            "latitude": float(selected_profile.lat),
            "longitude": float(selected_profile.lon),
            "juld": float(selected_profile.juld),
            "profile_datetime": selected_profile.profile_datetime,
            "source_row_count": int(selected_profile.source_row_count),
            "raw_depth_min": float(profile_frame["pres"].min()) if profile_frame["pres"].notna().any() else np.nan,
            "raw_depth_max": float(profile_frame["pres"].max()) if profile_frame["pres"].notna().any() else np.nan,
            "coverage": float(selected_profile.coverage),
            "valid_level_count": int(selected_profile.valid_level_count),
            "grid_level_count": int(len(selected_profile.grid)),
        },
        "imputation": {
            "detected_pattern": pattern_info,
            "analytics_summary": analytics_summary,
        },
        "bgc": {
            "available": bgc_df is not None,
            "warnings": bgc_warnings,
            "vertical_structure_summary": structure_summary,
        },
    }


def _render_method_panel(
    *,
    profile_frame: pd.DataFrame,
    result_df: pd.DataFrame,
    title: str,
    caption: str,
    method_label: str,
    explanation: str,
    restored_color_temp: str,
    restored_color_psal: str,
) -> None:
    st.subheader(title)
    st.caption(caption)
    st.info(explanation)

    temp_col, psal_col = st.columns(2, gap="large")
    with temp_col:
        st.altair_chart(
            _build_restoration_chart(
                profile_frame,
                result_df,
                channel="temp",
                title="Temperature",
                unit_label="°C",
                restored_label=method_label,
                restored_color=restored_color_temp,
            ),
            use_container_width=True,
        )
    with psal_col:
        st.altair_chart(
            _build_restoration_chart(
                profile_frame,
                result_df,
                channel="psal",
                title="Salinity",
                unit_label="PSU",
                restored_label=method_label,
                restored_color=restored_color_psal,
            ),
            use_container_width=True,
        )


setup_page("Анализ профиля")
render_sidebar("Анализ профиля")
render_hero(
    "Анализ профиля",
    "Экран детального анализа одного профиля после QC, научной предобработки и восстановления пропусков. "
    "Ниже собраны паспорт профиля, оценка надёжности результата и итоговая аналитика по физическим и BGC-параметрам.",
)

prepared_df = st.session_state.get(SESSION_KEYS["prepared_df"])
dataset_ready = bool(st.session_state.get(SESSION_KEYS["dataset_ready"], False))
preprocessing_batch = st.session_state.get(SESSION_KEYS["preprocessing"])
source_name = st.session_state.get(SESSION_KEYS["source_name"], "uploaded table")
validation = st.session_state.get(SESSION_KEYS["validation"])

if prepared_df is None or preprocessing_batch is None or not dataset_ready:
    if validation and validation.get("errors"):
        st.warning(
            f"Current dataset is not ready for Profile Lab: {validation['errors'][0]}"
        )
    st.info("Сначала загрузите файл, исправьте QC-ошибки и дождитесь scientific preprocessing на странице `Загрузка данных`.")
    render_text_page_link("pages/3_Inference_Workbench.py", "Открыть загрузку данных")
    render_footer()
    st.stop()

profile_keys = _profile_options(preprocessing_batch)
if not profile_keys:
    st.warning("No profiles are available after preprocessing.")
    render_footer()
    st.stop()
default_profile = st.session_state.get(SESSION_KEYS["selected_profile"], profile_keys[0])
selected_profile_key = st.selectbox(
    "Выбор профиля",
    options=profile_keys,
    index=profile_keys.index(default_profile) if default_profile in profile_keys else 0,
    help="Показывается один профиль из уже загруженного и предобработанного набора.",
)
st.session_state[SESSION_KEYS["selected_profile"]] = selected_profile_key

selected_profile = _find_preprocessed_profile(preprocessing_batch, selected_profile_key)
profile_frame = _get_profile_frame(prepared_df, selected_profile_key)
raw_depth_min, raw_depth_max = _raw_depth_range(profile_frame)

with st.spinner("Анализирую структуру пропусков и подготавливаю итоговое восстановление профиля..."):
    imputation_bundle = _compute_imputation_bundle(profile_frame)
st.session_state[SESSION_KEYS["imputation_bundle"]] = imputation_bundle

pattern_info = imputation_bundle["pattern_info"]
pchip_df = imputation_bundle["pchip_df"]
block_df = imputation_bundle["block_df"]
hybrid_df = imputation_bundle["hybrid_df"]
analytics = imputation_bundle["analytics"]
analytics_summary = analytics.summary
level_diagnostics = analytics.level_diagnostics

restoration_reliability, restoration_reliability_reason = _restoration_reliability_label(analytics_summary)
bgc_readiness, bgc_readiness_reason = _bgc_readiness_label(selected_profile, analytics_summary)
applied_method = _applied_method_label(analytics_summary["used_method"])
depth_range_text = (
    f"{_format_float(raw_depth_min, 1)} .. {_format_float(raw_depth_max, 1)}"
    if np.isfinite(raw_depth_min) and np.isfinite(raw_depth_max)
    else "n/a"
)

st.subheader(
    "Паспорт профиля",
    help="Краткая карточка профиля: где и когда он измерен, насколько полно покрыт данными и достаточно ли у него метаданных.",
)
passport_row_1 = st.columns(4)
passport_row_1[0].metric("Profile ID", selected_profile.profile_key, help="Идентификатор выбранного профиля в текущем наборе.")
passport_row_1[1].metric("Дата", _format_date(selected_profile.profile_datetime), help="Дата или время измерения профиля.")
passport_row_1[2].metric("Широта, °", _format_float(selected_profile.lat, 3), help="Широта точки измерения.")
passport_row_1[3].metric("Долгота, °", _format_float(selected_profile.lon, 3), help="Долгота точки измерения.")

passport_row_2 = st.columns(4)
passport_row_2[0].metric("Строк исходного файла", str(selected_profile.source_row_count), help="Сколько строк исходной таблицы относится к выбранному профилю.")
passport_row_2[1].metric("Диапазон глубин, dbar", depth_range_text, help="Минимальная и максимальная глубина или давление в профиле.")
passport_row_2[2].metric("Покрытие, %", f"{selected_profile.coverage * 100:.1f}%", help="Доля общей глубинной сетки, реально заполненная наблюдениями.")
passport_row_2[3].metric("Полнота метаданных", _metadata_completeness(selected_profile), help="Показывает, доступны ли координаты и время профиля.")

st.subheader(
    "Готовность и доверие к результату",
    help="Краткая сводка по итоговому восстановлению: какой метод применён, насколько устойчив результат и стоит ли запускать BGC-ветку.",
)
trust_row_1 = st.columns(3)
trust_row_1[0].metric("Применённый метод", applied_method, help="Итоговый метод восстановления, который система использует для этого профиля.")
trust_row_1[1].metric("Качество входа", analytics_summary["input_quality"], help="Насколько исходный профиль удобен для восстановления пропусков.")
trust_row_1[2].metric("Надёжность восстановления", restoration_reliability, help="Оценка устойчивости итогового восстановления с учётом покрытия и зон осторожной интерпретации.")

trust_row_2 = st.columns(3)
trust_row_2[0].metric("Готовность к BGC", bgc_readiness, help="Насколько профиль подходит для запуска BGC-модуля по плотности физического профиля и наличию метаданных.")
trust_row_2[1].metric("Доля пропусков, %", f"{analytics_summary['missing_fraction'] * 100:.1f}%", help="Какая часть валидного диапазона профиля содержит пропуски.")
trust_row_2[2].metric("Крупнейший gap, dbar", _format_float(analytics_summary["dominant_span_meters"], 1), help="Размер самого крупного непрерывного участка пропуска.")

raw_temp_col, raw_psal_col = st.columns(2, gap="large")

with raw_temp_col:
    st.subheader("Температура: исходный профиль и восстановленные gap-зоны")
    st.caption("Серая линия показывает наблюдённый профиль, красная линия и точки показывают уровни, восстановленные моделью. График интерактивный.")
    st.altair_chart(
        _build_profile_gap_overlay_chart(
            profile_frame,
            hybrid_df,
            channel="temp",
            title="Temperature",
            unit_label="°C",
        ),
        use_container_width=True,
    )

with raw_psal_col:
    st.subheader("Солёность: исходный профиль и восстановленные gap-зоны")
    st.caption("Серая линия показывает наблюдённый профиль, красная линия и точки показывают уровни, восстановленные моделью. График интерактивный.")
    st.altair_chart(
        _build_profile_gap_overlay_chart(
            profile_frame,
            hybrid_df,
            channel="psal",
            title="Salinity",
            unit_label="PSU",
        ),
        use_container_width=True,
    )

st.subheader("Легенда качества и надёжности", help="Справочник по категориям качества входа и надёжности восстановления, используемым на странице.")
st.dataframe(_build_quality_legend_table(), use_container_width=True, hide_index=True)

st.subheader("BGC analytical branch", help="Ветка анализа, где по физическому профилю строятся предсказания биогеохимических параметров.")
st.caption(
    "Вторая аналитическая ветка использует уже вынесенный BGC-модуль и строит вертикальные предсказания "
    "DOXY, CHLA и BBP700 по выбранному core-профилю."
)

bgc_error = None
bgc_bundle = None
bgc_df = None
bgc_warnings: list[str] = []
structure_summary = None
with st.spinner("Строю BGC-предсказания для выбранного профиля..."):
    try:
        bgc_bundle = _compute_bgc_bundle(profile_frame, selected_profile)
        st.session_state[SESSION_KEYS["bgc_bundle"]] = bgc_bundle
    except Exception as exc:
        bgc_error = str(exc)
        st.session_state.pop(SESSION_KEYS["bgc_bundle"], None)

if bgc_error:
    st.warning(f"BGC-ветка недоступна для текущего профиля: {bgc_error}")
else:
    bgc_df = bgc_bundle["predictions"]
    bgc_warnings = bgc_bundle["warnings"]
    structure_summary = summarize_vertical_structure_profile(selected_profile, bgc_predictions=bgc_df).summary

    bgc_metrics = st.columns(4)
    bgc_metrics[0].metric("Valid levels", str(int(bgc_df["core_valid"].sum())), help="Сколько уровней использовалось в BGC-предсказании.")
    bgc_metrics[1].metric("Coverage", f"{selected_profile.coverage * 100:.1f}%", help="Доля сетки, покрытая реальными данными профиля.")
    bgc_metrics[2].metric("Latitude / longitude", "ok" if np.isfinite(selected_profile.lat) and np.isfinite(selected_profile.lon) else "missing", help="Есть ли координаты, которые улучшают контекст BGC-модели.")
    bgc_metrics[3].metric("Time metadata", "ok" if np.isfinite(selected_profile.juld) else "missing", help="Есть ли временная метка, которая помогает сезонной интерпретации профиля.")

    warning_col, summary_col = st.columns([1.0, 1.0], gap="large")
    with warning_col:
        st.subheader("Interpretability warnings")
        for warning_text in bgc_warnings:
            st.write(f"- {warning_text}")
    with summary_col:
        st.subheader("Scientific note")
        st.info(
            "DOXY и CHLA можно рассматривать как основные предсказанные BGC-профили. "
            "Канал BBP700 на текущем этапе помечен как менее устойчивый и подходит скорее для осторожной качественной интерпретации."
        )

    bgc_col1, bgc_col2, bgc_col3 = st.columns(3, gap="large")
    with bgc_col1:
        st.subheader("Predicted DOXY")
        st.caption("Растворённый кислород по глубине. Единицы: umol kg^-1.")
        st.altair_chart(
            _build_bgc_chart(bgc_df, "pred_doxy", "DOXY", "umol kg^-1", "#1F5A94"),
            use_container_width=True,
        )
    with bgc_col2:
        st.subheader("Predicted CHLA")
        st.caption("Хлорофилл-a по глубине. Единицы: mg m^-3.")
        st.altair_chart(
            _build_bgc_chart(bgc_df, "pred_chla", "CHLA", "mg m^-3", "#2E6F57"),
            use_container_width=True,
        )
    with bgc_col3:
        st.subheader("Predicted BBP700")
        st.caption("Обратное рассеяние на 700 нм. Единицы: m^-1. Канал менее устойчив по текущим результатам.")
        st.altair_chart(
            _build_bgc_chart(bgc_df, "pred_bbp700", "BBP700", "m^-1", "#A86C1D"),
            use_container_width=True,
        )

    st.subheader("Vertical structure summary", help="Простые индикаторы того, на каких глубинах в профиле наблюдаются наиболее заметные особенности вертикальной структуры.")
    structure_left, structure_right = st.columns([1.0, 1.0], gap="large")
    with structure_left:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Max |dT/dp| depth", _format_float(structure_summary["temp_grad_peak_depth_dbar"], 1, " dbar"))
        s2.metric("Max |dS/dp| depth", _format_float(structure_summary["psal_grad_peak_depth_dbar"], 1, " dbar"))
        s3.metric("Oxygen minimum", _format_float(structure_summary["doxy_min_depth_dbar"], 1, " dbar"))
        s4.metric("Chla maximum", _format_float(structure_summary["chla_max_depth_dbar"], 1, " dbar"))
        st.caption(
            "Глубины экстремумов рассчитываются по общей глубинной сетке. Для градиентов используется максимум абсолютной величины, "
            "для BGC-параметров — минимум DOXY и максимум CHLA."
        )
    with structure_right:
        st.dataframe(_build_vertical_structure_table(structure_summary), use_container_width=True, hide_index=True)

st.subheader("Экспорт результатов")
st.caption(
    "Сохранение одной аналитической сессии в `runs/`: CSV-таблицы, ключевые графики в HTML "
    "и, если доступно, дополнительные PNG-файлы, а также `summary.json` и `manifest.json`."
)

profile_export_charts = {
    "raw_temperature_profile": _build_raw_profile_chart(profile_frame, "temp", "Temperature", "°C", "#C05A3D"),
    "raw_salinity_profile": _build_raw_profile_chart(profile_frame, "psal", "Salinity", "PSU", "#1F5A94"),
    "missing_mask": _build_missing_mask_chart(hybrid_df),
    "low_reliability_map": _build_reliability_chart(level_diagnostics),
    "pchip_temperature": _build_restoration_chart(
        profile_frame,
        pchip_df,
        channel="temp",
        title="Temperature",
        unit_label="°C",
        restored_label="PCHIP restored",
        restored_color="#D07C34",
    ),
    "pchip_salinity": _build_restoration_chart(
        profile_frame,
        pchip_df,
        channel="psal",
        title="Salinity",
        unit_label="PSU",
        restored_label="PCHIP restored",
        restored_color="#3D79B5",
    ),
    "block_temperature": _build_restoration_chart(
        profile_frame,
        block_df,
        channel="temp",
        title="Temperature",
        unit_label="°C",
        restored_label="Neural restored",
        restored_color="#B44E3A",
    ),
    "block_salinity": _build_restoration_chart(
        profile_frame,
        block_df,
        channel="psal",
        title="Salinity",
        unit_label="PSU",
        restored_label="Neural restored",
        restored_color="#245D94",
    ),
    "hybrid_temperature": _build_restoration_chart(
        profile_frame,
        hybrid_df,
        channel="temp",
        title="Temperature",
        unit_label="°C",
        restored_label="Hybrid restored",
        restored_color="#9F3F35",
    ),
    "hybrid_salinity": _build_restoration_chart(
        profile_frame,
        hybrid_df,
        channel="psal",
        title="Salinity",
        unit_label="PSU",
        restored_label="Hybrid restored",
        restored_color="#1F5A94",
    ),
}
if bgc_df is not None:
    profile_export_charts["predicted_doxy"] = _build_bgc_chart(bgc_df, "pred_doxy", "DOXY", "umol kg^-1", "#1F5A94")
    profile_export_charts["predicted_chla"] = _build_bgc_chart(bgc_df, "pred_chla", "CHLA", "mg m^-3", "#2E6F57")
    profile_export_charts["predicted_bbp700"] = _build_bgc_chart(bgc_df, "pred_bbp700", "BBP700", "m^-1", "#A86C1D")

processed_profile_export = _build_processed_profile_export_table(selected_profile, pchip_df, block_df, hybrid_df, bgc_df)
profile_export_summary = _build_profile_export_summary(
    source_name=source_name,
    selected_profile=selected_profile,
    profile_frame=profile_frame,
    analytics_summary=analytics_summary,
    pattern_info=pattern_info,
    bgc_df=bgc_df,
    bgc_warnings=bgc_warnings,
    structure_summary=structure_summary,
)

export_left, export_right = st.columns([0.72, 1.28], gap="large")
with export_left:
    if st.button("Сохранить Profile Lab run", type="primary", use_container_width=True):
        export_result = export_analysis_run(
            run_kind="profile_lab",
            source_name=source_name,
            profile_id=selected_profile.profile_key,
            tables={
                "raw_profile": profile_frame,
                "processed_profile": processed_profile_export,
                "pchip_profile": pchip_df,
                "block_profile": block_df,
                "hybrid_profile": hybrid_df,
                "reliability_levels": level_diagnostics,
                **({"bgc_predictions": bgc_df} if bgc_df is not None else {}),
            },
            charts=profile_export_charts,
            summary=profile_export_summary,
        )
        st.session_state[SESSION_KEYS["last_export_dir"]] = str(export_result.run_dir)
    last_profile_export = st.session_state.get(SESSION_KEYS["last_export_dir"])
    if last_profile_export:
        st.success(f"Результаты сохранены в `{last_profile_export}`")
with export_right:
    st.write("- `processed_profile.csv` содержит сеточный профиль, valid-mask, градиенты, imputation и BGC-предсказания.")
    st.write("- В `figures/` сохраняются ключевые графики аналитического экрана как HTML; PNG добавляются автоматически, если поддерживаются в окружении.")
    st.write("- `summary.json` фиксирует профиль, ключевые QC/imputation/BGC summary и делает прогон воспроизводимым.")

render_footer()
