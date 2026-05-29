from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.layout import render_footer, render_hero, render_sidebar, render_text_page_link, setup_page
from app.services import (
    export_analysis_run,
    predict_bgc_batch_map,
    summarize_bgc_batch,
    summarize_imputation_batch,
    summarize_vertical_structure_batch,
)

SESSION_KEYS = {
    "dataset_ready": "input_dataset_ready",
    "prepared_df": "input_prepared_df",
    "source_name": "input_source_name",
    "validation": "input_validation",
    "batch_summary": "imputation_batch_summary",
    "last_export_dir": "batch_review_last_export_dir",
}

TABLE_COLUMNS = [
    "profile_id",
    "gap_type",
    "coverage",
    "missing_fraction",
    "missing_level_count",
    "valid_level_count",
    "used_method",
    "input_quality",
    "low_reliability_fraction",
    "dominant_span_meters",
    "contiguous_segments",
    "temp_grad_peak_depth_dbar",
    "psal_grad_peak_depth_dbar",
    "doxy_min_depth_dbar",
    "chla_max_depth_dbar",
    "valid_depth_span_dbar",
    "vertical_structure_quality",
    "bgc_available",
    "bgc_valid_level_count",
    "pred_doxy_mean",
    "pred_doxy_min",
    "pred_chla_mean",
    "pred_chla_max",
    "pred_bbp700_mean",
    "pred_bbp700_max",
]


@st.cache_data(show_spinner=False)
def _build_batch_summary(frame: pd.DataFrame) -> pd.DataFrame:
    imputation_summary = summarize_imputation_batch(frame.copy())
    bgc_predictions_map = predict_bgc_batch_map(frame.copy())
    bgc_summary = summarize_bgc_batch(frame.copy(), predictions_by_profile=bgc_predictions_map)
    structure_summary = summarize_vertical_structure_batch(frame.copy(), predictions_by_profile=bgc_predictions_map)
    summary = imputation_summary.merge(structure_summary, on="profile_id", how="left", suffixes=("", "_structure"))
    summary = summary.merge(bgc_summary, on="profile_id", how="left", suffixes=("", "_bgc"))
    summary = summary.sort_values(
        ["missing_fraction", "low_reliability_fraction", "coverage"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    return summary


def _format_ratio_series(series: pd.Series) -> pd.Series:
    return (series.astype(float) * 100.0).round(1)


def _prepare_display_table(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary[TABLE_COLUMNS].copy()
    display["coverage_pct"] = _format_ratio_series(display["coverage"])
    display["missing_fraction_pct"] = _format_ratio_series(display["missing_fraction"])
    display["low_reliability_pct"] = _format_ratio_series(display["low_reliability_fraction"])
    display["dominant_span_meters"] = display["dominant_span_meters"].round(1)
    for column in [
        "temp_grad_peak_depth_dbar",
        "psal_grad_peak_depth_dbar",
        "doxy_min_depth_dbar",
        "chla_max_depth_dbar",
        "valid_depth_span_dbar",
        "pred_doxy_mean",
        "pred_doxy_min",
        "pred_chla_max",
        "pred_bbp700_mean",
        "bgc_valid_level_count",
    ]:
        display[column] = display[column].round(1)
    display["bgc_available"] = display["bgc_available"].fillna(False).astype(bool)
    return display[
        [
            "profile_id",
            "gap_type",
            "used_method",
            "input_quality",
            "vertical_structure_quality",
            "coverage_pct",
            "missing_fraction_pct",
            "low_reliability_pct",
            "missing_level_count",
            "valid_level_count",
            "dominant_span_meters",
            "contiguous_segments",
            "bgc_available",
            "bgc_valid_level_count",
            "pred_doxy_mean",
            "pred_doxy_min",
            "pred_chla_max",
            "pred_bbp700_mean",
            "temp_grad_peak_depth_dbar",
            "psal_grad_peak_depth_dbar",
            "doxy_min_depth_dbar",
            "chla_max_depth_dbar",
            "valid_depth_span_dbar",
        ]
    ].rename(
        columns={
            "profile_id": "profile_id",
            "gap_type": "gap_type",
            "used_method": "used_method",
            "input_quality": "input_quality",
            "vertical_structure_quality": "structure_quality",
            "coverage_pct": "coverage, %",
            "missing_fraction_pct": "missing, %",
            "low_reliability_pct": "low_reliability, %",
            "missing_level_count": "missing_levels",
            "valid_level_count": "valid_levels",
            "dominant_span_meters": "dominant_span, dbar",
            "contiguous_segments": "gap_segments",
            "bgc_available": "bgc_available",
            "bgc_valid_level_count": "bgc_valid_levels",
            "pred_doxy_mean": "DOXY mean",
            "pred_doxy_min": "DOXY min",
            "pred_chla_max": "CHLA max",
            "pred_bbp700_mean": "BBP700 mean",
            "temp_grad_peak_depth_dbar": "max_|dT/dp| depth, dbar",
            "psal_grad_peak_depth_dbar": "max_|dS/dp| depth, dbar",
            "doxy_min_depth_dbar": "DOXY min depth, dbar",
            "chla_max_depth_dbar": "CHLA max depth, dbar",
            "valid_depth_span_dbar": "valid span, dbar",
        }
    )


def _build_coverage_chart(summary: pd.DataFrame):
    chart_df = summary.copy()
    chart_df["coverage_pct"] = chart_df["coverage"] * 100.0
    return (
        alt.Chart(chart_df)
        .mark_bar(color="#1F5A94", opacity=0.85)
        .encode(
            x=alt.X("coverage_pct:Q", title="Coverage, %", bin=alt.Bin(maxbins=16)),
            y=alt.Y("count():Q", title="Profiles"),
            tooltip=[
                alt.Tooltip("count():Q", title="Profiles"),
            ],
        )
        .properties(height=280)
    )


def _build_method_chart(summary: pd.DataFrame):
    chart_df = (
        summary.groupby(["used_method", "gap_type"], dropna=False)
        .size()
        .reset_index(name="profile_count")
    )
    return (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("used_method:N", title="Selected method"),
            y=alt.Y("profile_count:Q", title="Profiles"),
            color=alt.Color(
                "gap_type:N",
                title="Gap type",
                scale=alt.Scale(
                    domain=["local", "mixed", "block"],
                    range=["#77A7D8", "#D6A34B", "#C05A3D"],
                ),
            ),
            tooltip=[
                alt.Tooltip("used_method:N", title="Method"),
                alt.Tooltip("gap_type:N", title="Gap type"),
                alt.Tooltip("profile_count:Q", title="Profiles"),
            ],
        )
        .properties(height=280)
    )


def _build_missingness_aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        summary.groupby("gap_type", dropna=False)
        .agg(
            profiles=("profile_id", "count"),
            mean_coverage=("coverage", "mean"),
            mean_missing_fraction=("missing_fraction", "mean"),
            mean_low_reliability=("low_reliability_fraction", "mean"),
            mean_missing_levels=("missing_level_count", "mean"),
        )
        .reset_index()
    )
    grouped["mean_coverage"] = _format_ratio_series(grouped["mean_coverage"])
    grouped["mean_missing_fraction"] = _format_ratio_series(grouped["mean_missing_fraction"])
    grouped["mean_low_reliability"] = _format_ratio_series(grouped["mean_low_reliability"])
    grouped["mean_missing_levels"] = grouped["mean_missing_levels"].round(1)
    return grouped.rename(
        columns={
            "gap_type": "gap_type",
            "profiles": "profiles",
            "mean_coverage": "mean_coverage, %",
            "mean_missing_fraction": "mean_missing, %",
            "mean_low_reliability": "mean_low_reliability, %",
            "mean_missing_levels": "mean_missing_levels",
        }
    )


def _build_structure_aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"indicator": "Median depth of max |dT/dp|", "value": float(summary["temp_grad_peak_depth_dbar"].median())},
        {"indicator": "Median depth of max |dS/dp|", "value": float(summary["psal_grad_peak_depth_dbar"].median())},
        {"indicator": "Median depth of oxygen minimum", "value": float(summary["doxy_min_depth_dbar"].median())},
        {"indicator": "Median depth of chlorophyll maximum", "value": float(summary["chla_max_depth_dbar"].median())},
        {"indicator": "Median valid depth span", "value": float(summary["valid_depth_span_dbar"].median())},
    ]
    grouped = pd.DataFrame(rows)
    grouped["value"] = grouped["value"].round(1)
    return grouped


def _build_bgc_aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    bgc = summary.loc[summary["bgc_available"].fillna(False)].copy()
    if bgc.empty:
        return pd.DataFrame(
            [
                {"indicator": "Profiles with BGC predictions", "value": 0},
                {"indicator": "Mean BGC-valid levels", "value": np.nan},
                {"indicator": "Median DOXY mean", "value": np.nan},
                {"indicator": "Median CHLA max", "value": np.nan},
                {"indicator": "Median BBP700 mean", "value": np.nan},
            ]
        )

    rows = [
        {"indicator": "Profiles with BGC predictions", "value": int(len(bgc))},
        {"indicator": "Mean BGC-valid levels", "value": float(bgc["bgc_valid_level_count"].mean())},
        {"indicator": "Median DOXY mean", "value": float(bgc["pred_doxy_mean"].median())},
        {"indicator": "Median CHLA max", "value": float(bgc["pred_chla_max"].median())},
        {"indicator": "Median BBP700 mean", "value": float(bgc["pred_bbp700_mean"].median())},
    ]
    table = pd.DataFrame(rows)
    table["value"] = table["value"].round(3)
    return table


def _build_bgc_distribution_chart(summary: pd.DataFrame, column: str, title: str, x_title: str, color: str):
    bgc = summary.loc[summary["bgc_available"].fillna(False) & summary[column].notna(), [column]].copy()
    if bgc.empty:
        return alt.Chart(pd.DataFrame({column: []})).mark_bar()
    return (
        alt.Chart(bgc)
        .mark_bar(color=color, opacity=0.82)
        .encode(
            x=alt.X(f"{column}:Q", title=x_title, bin=alt.Bin(maxbins=18)),
            y=alt.Y("count():Q", title="Profiles"),
            tooltip=[alt.Tooltip("count():Q", title="Profiles")],
        )
        .properties(title=title, height=260)
    )


def _build_bgc_boxplot_chart(summary: pd.DataFrame):
    bgc = summary.loc[summary["bgc_available"].fillna(False)].copy()
    if bgc.empty:
        return None

    long_df = pd.concat(
        [
            pd.DataFrame({"metric": "DOXY mean", "value": bgc["pred_doxy_mean"]}),
            pd.DataFrame({"metric": "CHLA max", "value": bgc["pred_chla_max"]}),
            pd.DataFrame({"metric": "BBP700 mean", "value": bgc["pred_bbp700_mean"]}),
        ],
        ignore_index=True,
    ).dropna()
    if long_df.empty:
        return None
    metric_counts = long_df.groupby("metric")["value"].count()
    if metric_counts.min() < 3:
        return (
            alt.Chart(long_df)
            .mark_circle(size=90, opacity=0.8)
            .encode(
                x=alt.X("metric:N", title=None),
                y=alt.Y("value:Q", title="Predicted value"),
                color=alt.Color(
                    "metric:N",
                    title=None,
                    scale=alt.Scale(domain=["DOXY mean", "CHLA max", "BBP700 mean"], range=["#1F5A94", "#2E6F57", "#A86C1D"]),
                ),
                tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("value:Q", format=".6f")],
            )
            .properties(height=280)
        )
    return (
        alt.Chart(long_df)
        .mark_boxplot(size=34, extent="min-max")
        .encode(
            x=alt.X("metric:N", title=None),
            y=alt.Y("value:Q", title="Predicted value"),
            color=alt.Color(
                "metric:N",
                title=None,
                scale=alt.Scale(domain=["DOXY mean", "CHLA max", "BBP700 mean"], range=["#1F5A94", "#2E6F57", "#A86C1D"]),
            ),
            tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("value:Q", format=".6f")],
        )
        .properties(height=280)
    )


setup_page("Сводка по набору")
render_sidebar("Сводка по набору")
render_hero(
    "Сводка по набору",
    "Общая сводка по загруженному набору профилей: QC, восстановление пропусков, вертикальная структура и BGC-предсказания в одной таблице.",
)

prepared_df = st.session_state.get(SESSION_KEYS["prepared_df"])
dataset_ready = bool(st.session_state.get(SESSION_KEYS["dataset_ready"], False))
source_name = st.session_state.get(SESSION_KEYS["source_name"], "uploaded table")
validation = st.session_state.get(SESSION_KEYS["validation"])

if prepared_df is None or not dataset_ready:
    if validation and validation.get("errors"):
        st.warning(
            f"Current dataset is not ready for batch analysis: {validation['errors'][0]}"
        )
    st.info("Сначала загрузите файл, исправьте QC-ошибки и дождитесь scientific preprocessing на странице `Загрузка данных`.")
    render_text_page_link("pages/3_Inference_Workbench.py", "Открыть загрузку данных")
    render_footer()
    st.stop()

st.caption("Это самый ресурсоёмкий экран приложения. Для больших наборов построение полной сводки может занять заметное время.")
with st.spinner("Собираю batch-аналитику по восстановлению пропусков..."):
    batch_summary = _build_batch_summary(prepared_df)
st.session_state[SESSION_KEYS["batch_summary"]] = batch_summary

if batch_summary.empty:
    st.warning("Batch summary is unavailable for the current dataset.")
    render_footer()
    st.stop()

display_table = _prepare_display_table(batch_summary)
missingness_table = _build_missingness_aggregate(batch_summary)
structure_table = _build_structure_aggregate(batch_summary)
bgc_table = _build_bgc_aggregate(batch_summary)
coverage_chart = _build_coverage_chart(batch_summary)
method_chart = _build_method_chart(batch_summary)
bgc_doxy_chart = _build_bgc_distribution_chart(batch_summary, "pred_doxy_mean", "DOXY", "Mean predicted DOXY", "#1F5A94")
bgc_chla_chart = _build_bgc_distribution_chart(batch_summary, "pred_chla_max", "CHLA", "Maximum predicted CHLA", "#2E6F57")
bgc_bbp700_chart = _build_bgc_distribution_chart(batch_summary, "pred_bbp700_mean", "BBP700", "Mean predicted BBP700", "#A86C1D")
bgc_boxplot_chart = _build_bgc_boxplot_chart(batch_summary)

profile_count = int(len(batch_summary))
mean_coverage = float(batch_summary["coverage"].mean())
mean_missing_fraction = float(batch_summary["missing_fraction"].mean())
block_share = float((batch_summary["used_method"] == "improved_block_net").mean())
bgc_available_share = float(batch_summary["bgc_available"].fillna(False).mean())
bgc_available_count = int(batch_summary["bgc_available"].fillna(False).sum())

st.caption(f"Source: `{source_name}` · profiles in batch summary: `{profile_count}`")

metrics = st.columns(4)
metrics[0].metric("Profiles", str(profile_count), help="Сколько профилей вошло в текущую batch-сводку.")
metrics[1].metric(
    "Mean coverage",
    f"{mean_coverage * 100:.1f}%",
    help="Средняя доля глубинной сетки, заполненная данными по всему набору.",
)
metrics[2].metric(
    "Mean missing fraction",
    f"{mean_missing_fraction * 100:.1f}%",
    help="Средняя доля пропусков в обязательных полях профиля.",
)
metrics[3].metric(
    "BGC predictions built",
    f"{bgc_available_share * 100:.1f}%",
    help="Доля профилей, для которых удалось построить BGC-предсказания. Для этого профиль должен пройти более строгие требования BGC-preprocessing.",
)

if bgc_available_count == 0:
    st.info(
        "Для текущего набора BGC-предсказания не были построены ни для одного профиля. "
        "Обычно это значит, что после приведения к глубинной сетке профили не набирают достаточно валидных уровней для BGC-модели."
    )
elif bgc_available_share < 0.15:
    st.caption(
        f"BGC coverage is limited in this dataset: predictions were built for {bgc_available_count} of {profile_count} profiles. "
        "Обычно это связано с тем, что BGC-модуль требует более плотного и устойчивого физического профиля после preprocessing."
    )

top_left, top_right = st.columns([0.95, 1.05], gap="large")

with top_left:
    st.subheader("Missingness aggregate", help="Сводка по типам пропусков: сколько их, насколько профили покрыты данными и как часто встречаются ненадёжные зоны.")
    st.caption("Сводка по типам пропусков: сколько профилей, каковы coverage, missingness и доля low-reliability уровней.")
    st.dataframe(missingness_table, use_container_width=True, hide_index=True)

with top_right:
    st.subheader("Method selection", help="Показывает, какой метод восстановления чаще выбирается для разных типов пропусков.")
    st.caption("Где выбирается `PCHIP`, а где `Improved BLOCK Net`, с разбиением по типу пропуска.")
    st.altair_chart(method_chart, use_container_width=True)

st.subheader("Integrated batch system", help="Объединённая сводка по качеству данных, восстановлению пропусков, вертикальной структуре и BGC-предсказаниям.")
st.caption(
    "Единая система объединяет первую часть batch-аналитики по восстановлению пропусков и вторую BGC-ветку. "
    "Ниже показаны согласованные агрегаты, распределения и единая экспортируемая таблица."
)

st.subheader("Coverage distribution", help="Распределение покрытия глубинной сетки по профилям. Высокое покрытие обычно делает анализ устойчивее.")
st.caption("Распределение coverage по профилям после приведения к общей глубинной сетке.")
st.altair_chart(coverage_chart, use_container_width=True)

st.subheader("Vertical structure snapshot", help="Простые вертикальные индикаторы по всему набору: где чаще наблюдаются резкие изменения температуры, солёности и BGC-параметров.")
st.caption(
    "Простые и объяснимые показатели вертикальной структуры по батчу: глубины максимумов градиента, "
    "минимума кислорода, максимума хлорофилла и валидный вертикальный диапазон."
)
st.dataframe(structure_table, use_container_width=True, hide_index=True)

st.subheader("BGC batch summary", help="Сводные характеристики по предсказанным биогеохимическим параметрам на всём наборе.")
st.caption(
    "Агрегированные показатели по предсказанным `DOXY`, `CHLA`, `BBP700`. "
    "Используются только уже построенные BGC-предсказания на загруженном наборе профилей."
)
st.dataframe(bgc_table, use_container_width=True, hide_index=True)

bgc_dist_tab, bgc_box_tab = st.tabs(["Distributions", "Summary by metric"])
with bgc_dist_tab:
    d1, d2, d3 = st.columns(3, gap="large")
    with d1:
        st.altair_chart(bgc_doxy_chart, use_container_width=True)
    with d2:
        st.altair_chart(bgc_chla_chart, use_container_width=True)
    with d3:
        st.altair_chart(bgc_bbp700_chart, use_container_width=True)
with bgc_box_tab:
    if bgc_boxplot_chart is None:
        st.info("Для boxplot пока недостаточно BGC-профилей. Этот блок появится, когда в наборе накопится больше валидных BGC-предсказаний.")
    elif bgc_available_count < 3:
        st.caption("В текущем наборе слишком мало BGC-профилей для полноценного boxplot, поэтому показаны отдельные точки по каждому доступному профилю.")
        st.altair_chart(bgc_boxplot_chart, use_container_width=True)
    else:
        st.altair_chart(bgc_boxplot_chart, use_container_width=True)

st.subheader("Profile table", help="Подробная таблица по каждому профилю с QC-, imputation- и BGC-показателями.")
st.caption(
    "Ключевые QC, imputation, vertical-structure и BGC indicators по каждому профилю. "
    "Таблица отсортирована по missing fraction и low-reliability."
)
st.dataframe(display_table, use_container_width=True, hide_index=True)

csv_bytes = batch_summary.to_csv(index=False).encode("utf-8")
st.download_button(
    "Экспорт CSV",
    data=csv_bytes,
    file_name="integrated_profile_batch_summary.csv",
    mime="text/csv",
    use_container_width=False,
)

st.subheader("Export run")
st.caption(
    "Сохранение batch-аналитики в `runs/`: интегрированная таблица, агрегаты, ключевые графики, "
    "`summary.json` и `manifest.json` для воспроизводимого хранения одного прогона."
)

export_summary = {
    "source_name": source_name,
    "profile_count": profile_count,
    "mean_coverage": mean_coverage,
    "mean_missing_fraction": mean_missing_fraction,
    "block_share": block_share,
    "bgc_available_share": bgc_available_share,
    "tables": {
        "missingness_aggregate_rows": int(len(missingness_table)),
        "vertical_structure_rows": int(len(structure_table)),
        "bgc_summary_rows": int(len(bgc_table)),
        "integrated_summary_rows": int(len(batch_summary)),
    },
}

export_col_left, export_col_right = st.columns([0.72, 1.28], gap="large")
with export_col_left:
    if st.button("Сохранить Batch Review run", type="primary", use_container_width=True):
        export_result = export_analysis_run(
            run_kind="batch_review",
            source_name=source_name,
            tables={
                "integrated_batch_summary": batch_summary,
                "display_batch_table": display_table,
                "missingness_aggregate": missingness_table,
                "vertical_structure_snapshot": structure_table,
                "bgc_batch_summary": bgc_table,
            },
            charts={
                "coverage_distribution": coverage_chart,
                "method_selection": method_chart,
                "bgc_doxy_distribution": bgc_doxy_chart,
                "bgc_chla_distribution": bgc_chla_chart,
                "bgc_bbp700_distribution": bgc_bbp700_chart,
                "bgc_boxplot": bgc_boxplot_chart,
            },
            summary=export_summary,
        )
        st.session_state[SESSION_KEYS["last_export_dir"]] = str(export_result.run_dir)
    last_batch_export = st.session_state.get(SESSION_KEYS["last_export_dir"])
    if last_batch_export:
        st.success(f"Batch results saved in `{last_batch_export}`")
with export_col_right:
    st.write("- `tables/` содержит полную интегрированную batch-таблицу и агрегаты по missingness, vertical structure и BGC.")
    st.write("- `figures/` сохраняет обзорные графики как HTML; PNG добавляются автоматически, если доступны в окружении.")
    st.write("- `summary.json` фиксирует размер батча и ключевые средние показатели текущего запуска.")

render_footer()
