from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.layout import render_footer, render_hero, render_sidebar, setup_page
from app.services import load_benchmark_artifacts


def _build_gapfill_comparison_frame(gapfill_results: dict) -> pd.DataFrame:
    frame = pd.DataFrame(gapfill_results.get("comparison_df", []))
    if frame.empty:
        raise ValueError("Gap-filling comparison table is missing in final_results.json.")
    return frame


def _build_gapfill_overview_chart(frame: pd.DataFrame):
    chart_df = frame.copy()
    return (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("model:N", title="Model", sort=None),
            y=alt.Y("rmse:Q", title="RMSE"),
            color=alt.Color(
                "scenario:N",
                title="Scenario",
                scale=alt.Scale(domain=["MCAR", "BLOCK"], range=["#77A7D8", "#C05A3D"]),
            ),
            column=alt.Column("scenario:N", title=None),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("mae:Q", format=".5f", title="MAE"),
                alt.Tooltip("rmse:Q", format=".5f", title="RMSE"),
                alt.Tooltip("overall_accuracy:Q", format=".3f", title="Accuracy"),
            ],
        )
        .properties(height=300)
    )


def _build_gapfill_accuracy_chart(frame: pd.DataFrame):
    chart_df = frame.copy()
    chart_df["overall_accuracy_pct"] = chart_df["overall_accuracy"] * 100.0
    return (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("model:N", title="Model", sort=None),
            y=alt.Y("overall_accuracy_pct:Q", title="Accuracy within tolerance, %"),
            color=alt.Color(
                "scenario:N",
                title="Scenario",
                scale=alt.Scale(domain=["MCAR", "BLOCK"], range=["#77A7D8", "#C05A3D"]),
            ),
            column=alt.Column("scenario:N", title=None),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("overall_accuracy_pct:Q", format=".2f", title="Accuracy, %"),
                alt.Tooltip("passed_85:N", title="Passed 85%"),
            ],
        )
        .properties(height=300)
    )


def _build_bgc_compare_frame(bgc_results: dict) -> pd.DataFrame:
    frame = pd.DataFrame(bgc_results.get("metrics_compare", []))
    if frame.empty:
        raise ValueError("BGC comparison table is missing in bgc_results.json.")
    return frame


def _build_bgc_metric_chart(frame: pd.DataFrame, metric: str, title: str):
    long_df = frame.melt(
        id_vars=["parameter"],
        value_vars=[f"{metric}_baseline", f"{metric}_model"],
        var_name="source",
        value_name=metric,
    )
    long_df["source"] = long_df["source"].map(
        {
            f"{metric}_baseline": "Baseline",
            f"{metric}_model": "Model",
        }
    )
    return (
        alt.Chart(long_df)
        .mark_bar()
        .encode(
            x=alt.X("parameter:N", title="Parameter"),
            y=alt.Y(f"{metric}:Q", title=title),
            color=alt.Color(
                "source:N",
                title=None,
                scale=alt.Scale(domain=["Baseline", "Model"], range=["#D9E5F4", "#1F5A94"]),
            ),
            xOffset="source:N",
            tooltip=[
                alt.Tooltip("parameter:N", title="Parameter"),
                alt.Tooltip("source:N", title="Source"),
                alt.Tooltip(f"{metric}:Q", format=".6f", title=title),
            ],
        )
        .properties(height=300)
    )


def _build_bgc_accuracy_frame(bgc_results: dict) -> pd.DataFrame:
    model_df = pd.DataFrame(bgc_results.get("accuracy_test", []))
    baseline_df = pd.DataFrame(bgc_results.get("accuracy_baseline", []))
    if model_df.empty or baseline_df.empty:
        return pd.DataFrame()
    model_df = model_df.rename(columns={"accuracy": "accuracy_model"})
    baseline_df = baseline_df.rename(columns={"accuracy": "accuracy_baseline"})
    merged = model_df.merge(
        baseline_df[["parameter", "accuracy_baseline"]],
        on="parameter",
        how="left",
    )
    return merged


def _build_bgc_accuracy_chart(frame: pd.DataFrame):
    long_df = frame.melt(
        id_vars=["parameter"],
        value_vars=["accuracy_baseline", "accuracy_model"],
        var_name="source",
        value_name="accuracy",
    )
    long_df["source"] = long_df["source"].map(
        {
            "accuracy_baseline": "Baseline",
            "accuracy_model": "Model",
        }
    )
    long_df["accuracy_pct"] = long_df["accuracy"] * 100.0
    return (
        alt.Chart(long_df)
        .mark_bar()
        .encode(
            x=alt.X("parameter:N", title="Parameter"),
            y=alt.Y("accuracy_pct:Q", title="Accuracy within tolerance, %"),
            color=alt.Color(
                "source:N",
                title=None,
                scale=alt.Scale(domain=["Baseline", "Model"], range=["#D9E5F4", "#1F5A94"]),
            ),
            xOffset="source:N",
            tooltip=[
                alt.Tooltip("parameter:N", title="Parameter"),
                alt.Tooltip("source:N", title="Source"),
                alt.Tooltip("accuracy_pct:Q", format=".2f", title="Accuracy, %"),
            ],
        )
        .properties(height=300)
    )


def _pick_best_model(frame: pd.DataFrame, scenario: str) -> pd.Series:
    subset = frame.loc[frame["scenario"] == scenario].copy()
    if subset.empty:
        raise ValueError(f"No benchmark rows found for scenario `{scenario}`.")
    subset = subset.sort_values(["rmse", "mae"], ascending=[True, True], kind="stable")
    return subset.iloc[0]


setup_page("Бенчмарк моделей")
render_sidebar("Бенчмарк моделей")
render_hero(
    "Бенчмарк моделей",
    "Справочная benchmark-страница по заранее сохранённым артефактам моделей. Она не пересчитывается на загруженном пользователем файле и нужна для демонстрации качества обученных моделей.",
)

try:
    artifacts = load_benchmark_artifacts()
except Exception as exc:
    st.error(f"Не удалось загрузить benchmark-артефакты: {exc}")
    render_footer()
    st.stop()

gapfill_frame = _build_gapfill_comparison_frame(artifacts.gapfill_results)
bgc_compare_frame = _build_bgc_compare_frame(artifacts.bgc_results)
bgc_accuracy_frame = _build_bgc_accuracy_frame(artifacts.bgc_results)

best_mcar = _pick_best_model(gapfill_frame, "MCAR")
best_block = _pick_best_model(gapfill_frame, "BLOCK")
accuracy_summary = artifacts.bgc_results.get("accuracy_summary", {})

st.caption(
    f"Gap-filling source: `{artifacts.gapfill_results_path}` · "
    f"BGC source: `{artifacts.bgc_results_path}`"
)
st.info(
    "Эта страница показывает результаты, сохранённые во время отдельного benchmark-эксперимента. "
    "После загрузки нового файла содержимое здесь не меняется: для пользовательских данных используйте `Profile Lab` и `Batch Review`."
)

top_metrics = st.columns(4)
top_metrics[0].metric("Best MCAR method", str(best_mcar["model"]))
top_metrics[1].metric("Best BLOCK method", str(best_block["model"]))
top_metrics[2].metric("BGC macro accuracy", f"{accuracy_summary.get('macro_accuracy', 0.0) * 100:.1f}%")
top_metrics[3].metric("Baseline macro accuracy", f"{accuracy_summary.get('macro_accuracy_baseline', 0.0) * 100:.1f}%")

findings_left, findings_right = st.columns([1.0, 1.0], gap="large")

with findings_left:
    st.subheader("Gap-filling summary")
    st.info(
        f"Для `MCAR` лучший результат показывает `{best_mcar['model']}` с RMSE = {best_mcar['rmse']:.5f}. "
        f"Для `BLOCK` лучший результат показывает `{best_block['model']}` с RMSE = {best_block['rmse']:.5f}."
    )
    st.write("- `PCHIP baseline` лидирует в сценарии MCAR и даёт минимальные ошибки на разреженных пропусках.")
    st.write("- `Improved BLOCK Net` лидирует в сценарии BLOCK и лучше восстанавливает протяжённые gap-зоны.")

with findings_right:
    st.subheader("BGC summary")
    st.info(
        "BGC-модуль заметно улучшает `DOXY` и `CHLA` относительно baseline. "
        "`BBP700` тоже сравнивается с baseline, но его прирост по текущим метрикам существенно слабее."
    )
    st.write("- `DOXY` демонстрирует самый сильный выигрыш модели над baseline.")
    st.write("- `CHLA` улучшается умеренно, но стабильно по основным метрикам.")
    st.write("- `BBP700` остаётся самым менее устойчивым каналом по benchmark-результатам.")

st.subheader("Gap-filling benchmark")
st.caption("Сравнение baseline и моделей по двум сценариям пропусков: `MCAR` и `BLOCK`.")

gapfill_charts_left, gapfill_charts_right = st.columns(2, gap="large")
with gapfill_charts_left:
    st.altair_chart(_build_gapfill_overview_chart(gapfill_frame), use_container_width=True)
with gapfill_charts_right:
    st.altair_chart(_build_gapfill_accuracy_chart(gapfill_frame), use_container_width=True)

st.dataframe(
    gapfill_frame[
        [
            "scenario",
            "model",
            "mae",
            "rmse",
            "temp_mae",
            "psal_mae",
            "overall_accuracy",
            "passed_85",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Hybrid strategy reference")
st.caption("Справочная таблица для hybrid-логики, выведенная из экспериментальных результатов.")
hybrid_frame = pd.DataFrame(artifacts.gapfill_results.get("hybrid_strategy_df", []))
if not hybrid_frame.empty:
    st.dataframe(hybrid_frame, use_container_width=True, hide_index=True)

st.subheader("BGC benchmark")
st.caption("Сравнение baseline и BGC-модели по параметрам `DOXY`, `CHLA`, `BBP700` на заранее сохранённых тестовых артефактах.")

bgc_metric_col1, bgc_metric_col2, bgc_metric_col3 = st.columns(3, gap="large")
with bgc_metric_col1:
    st.caption("MAE")
    st.altair_chart(_build_bgc_metric_chart(bgc_compare_frame, "mae", "MAE"), use_container_width=True)
with bgc_metric_col2:
    st.caption("RMSE")
    st.altair_chart(_build_bgc_metric_chart(bgc_compare_frame, "rmse", "RMSE"), use_container_width=True)
with bgc_metric_col3:
    if not bgc_accuracy_frame.empty:
        st.caption("Accuracy within tolerance")
        st.altair_chart(_build_bgc_accuracy_chart(bgc_accuracy_frame), use_container_width=True)

bgc_table = bgc_compare_frame.rename(
    columns={
        "parameter": "parameter",
        "mae_model": "mae_model",
        "mae_baseline": "mae_baseline",
        "rmse_model": "rmse_model",
        "rmse_baseline": "rmse_baseline",
        "r2_model": "r2_model",
        "r2_baseline": "r2_baseline",
    }
)
st.dataframe(bgc_table, use_container_width=True, hide_index=True)

render_footer()
