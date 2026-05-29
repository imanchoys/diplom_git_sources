from __future__ import annotations

import runpy

import streamlit as st

from app.config import ACTIVE_PAGE_SESSION_KEY, PAGE_REGISTRY, VIEW_SCRIPT_REGISTRY
from app.layout import render_footer, render_hero, render_sidebar, render_text_page_link, setup_page

SESSION_KEYS = {
    "dataset_ready": "input_dataset_ready",
    "prepared_df": "input_prepared_df",
    "source_name": "input_source_name",
    "validation": "input_validation",
    "qc_summary": "input_qc_summary",
    "preprocessing_summary": "scientific_preprocessing_summary",
}


def _resolve_active_page() -> str:
    valid_pages = {slug for _, slug in PAGE_REGISTRY}

    state_page = st.session_state.get(ACTIVE_PAGE_SESSION_KEY)
    if state_page in valid_pages:
        return state_page

    params = st.experimental_get_query_params()
    page_values = params.get("page", [])
    page = page_values[0] if page_values else "home"
    resolved_page = page if page in valid_pages else "home"
    st.session_state[ACTIVE_PAGE_SESSION_KEY] = resolved_page
    return resolved_page


def _render_home() -> None:
    render_sidebar("Главная")
    render_hero(
        "Argo Profile Analytics",
        "Веб-интерфейс для загрузки профилей Argo и BGC-Argo, первичной QC-проверки, восстановления пропусков, профильного анализа и batch-обзора.",
    )

    prepared_df = st.session_state.get(SESSION_KEYS["prepared_df"])
    dataset_ready = bool(st.session_state.get(SESSION_KEYS["dataset_ready"], False))
    source_name = st.session_state.get(SESSION_KEYS["source_name"])
    validation = st.session_state.get(SESSION_KEYS["validation"])
    qc_summary = st.session_state.get(SESSION_KEYS["qc_summary"])
    preprocessing_summary = st.session_state.get(SESSION_KEYS["preprocessing_summary"])

    st.subheader(
        "О системе",
        help="Короткое описание того, что делает приложение и как читать основные разделы без погружения в детали моделей.",
    )
    st.write(
        "Сайт предназначен для анализа вертикальных океанографических профилей. Он позволяет загрузить табличные данные, "
        "проверить их качество, выбрать отдельный профиль для детального разбора, посмотреть сводную аналитику по набору "
        "и отдельно ознакомиться с сохранёнными benchmark-результатами моделей."
    )

    st.subheader("Разделы", help="Основные шаги работы: загрузка данных, просмотр профилей, детальный анализ и итоговая сводка.")
    st.write("- `Загрузка данных` — чтение файла, auto-mapping колонок и QC.")
    st.write("- `Карта профилей` — пространственный обзор и выбор профиля.")
    st.write("- `Анализ профиля` — один профиль, imputation и BGC.")
    st.write("- `Сводка по набору` — batch-аналитика и экспорт.")
    st.write("- `Бенчмарк моделей` — справочная страница по заранее сохранённым benchmark-артефактам.")

    quick_left, quick_right = st.columns(2, gap="large")
    with quick_left:
        render_text_page_link("upload", "Перейти к загрузке данных", key="home_quick_upload")
    with quick_right:
        render_text_page_link("map", "Открыть карту профилей", key="home_quick_map")

    if not dataset_ready or prepared_df is None or qc_summary is None:
        if validation and validation.get("errors"):
            st.warning(
                f"Current dataset `{source_name}` is not ready for analysis yet: "
                f"{validation['errors'][0]}"
            )
        st.info("Набор профилей ещё не загружен. Начните со страницы `Загрузка данных`.")
        render_text_page_link("upload", "Открыть загрузку данных")
        render_footer()
        return

    row_count = int(qc_summary.get("row_count", len(prepared_df)))
    profile_count = int(qc_summary.get("profile_count", 1))
    coverage_value = None
    if preprocessing_summary is not None:
        coverage_value = float(preprocessing_summary.get("mean_coverage", 0.0))

    metrics = st.columns(4)
    metrics[0].metric("Источник", str(source_name), help="Имя файла или локального источника, из которого был прочитан текущий набор.")
    metrics[1].metric("Строк", str(row_count), help="Общее число строк таблицы после чтения файла.")
    metrics[2].metric("Профилей", str(profile_count), help="Сколько отдельных вертикальных профилей найдено в текущем наборе.")
    metrics[3].metric(
        "Среднее покрытие",
        f"{coverage_value * 100:.1f}%" if coverage_value is not None else "n/a",
        help="Средняя доля глубинной сетки, заполненная реальными данными профиля. Чем выше значение, тем надёжнее дальнейший анализ.",
    )

    nav_left, nav_mid, nav_right = st.columns(3, gap="large")
    with nav_left:
        render_text_page_link("map", "Карта профилей", key="home_loaded_map")
    with nav_mid:
        render_text_page_link("profile", "Анализ профиля", key="home_loaded_profile")
    with nav_right:
        render_text_page_link("batch", "Сводка по набору", key="home_loaded_batch")

    st.subheader("Текущий набор", help="Краткий обзор уже подготовленного набора данных, который сейчас доступен на остальных страницах.")
    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        st.dataframe(prepared_df.head(25), use_container_width=True)
    with right:
        info_rows = [
            {"Показатель": "Наличие lat", "Значение": "да" if qc_summary.get("has_lat") else "нет"},
            {"Показатель": "Наличие lon", "Значение": "да" if qc_summary.get("has_lon") else "нет"},
            {"Показатель": "Наличие juld", "Значение": "да" if qc_summary.get("has_juld") else "нет"},
            {
                "Показатель": "Диапазон глубин, dbar",
                "Значение": (
                    f"{float(qc_summary['pres_min']):.1f} .. {float(qc_summary['pres_max']):.1f}"
                    if qc_summary.get("pres_min") is not None and qc_summary.get("pres_max") is not None
                    else "n/a"
                ),
            },
            {
                "Показатель": "Доля пропусков, %",
                "Значение": (
                    f"{float(qc_summary['missing_fraction']) * 100:.2f}"
                    if qc_summary.get("missing_fraction") is not None
                    else "n/a"
                ),
            },
        ]
        st.dataframe(info_rows, use_container_width=True, hide_index=True)

    render_footer()


setup_page("Главная")
active_page = _resolve_active_page()

if active_page == "home":
    _render_home()
else:
    runpy.run_path(str(VIEW_SCRIPT_REGISTRY[active_page]), run_name="__main__")
