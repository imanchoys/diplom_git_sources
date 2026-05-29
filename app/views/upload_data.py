from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.layout import render_footer, render_hero, render_sidebar, render_text_page_link, setup_page
from app.services import load_and_validate_user_table, preprocess_scientific_dataframe
from app.services.input_files import CANONICAL_FIELDS, REQUIRED_FIELDS

SESSION_KEYS = {
    "file_signature": "input_file_signature",
    "loaded_signature": "input_loaded_signature",
    "initial_result": "upload_initial_result",
    "dataset_ready": "input_dataset_ready",
    "raw_df": "input_raw_df",
    "prepared_df": "input_prepared_df",
    "mapping": "input_column_mapping",
    "validation": "input_validation",
    "qc_summary": "input_qc_summary",
    "source_name": "input_source_name",
    "preprocessing": "scientific_preprocessing_batch",
    "preprocessing_summary": "scientific_preprocessing_summary",
}

DOWNSTREAM_STATE_KEYS = (
    "profile_lab_selected_profile",
    "profile_lab_imputation_bundle",
    "profile_lab_bgc_bundle",
    "profile_lab_last_export_dir",
    "batch_review_last_export_dir",
    "imputation_batch_summary",
    "map_explorer_catalog",
    "map_explorer_active_profile",
)

LOCAL_SAMPLE_PATHS = {
    "BGC demo CSV": Path("artifacts/demo_datasets/bgc_argo_demo_small.csv"),
    "Core demo CSV": Path("artifacts/demo_datasets/argo_core_demo_small.csv"),
}


def _mapping_widget_key(field: str, file_signature: str) -> str:
    return f"mapping_select_{field}_{file_signature}"


def _build_qc_summary(prepared_df: pd.DataFrame, mapping: dict[str, str | None]) -> dict[str, Any]:
    row_count = int(len(prepared_df))
    profile_count = 1
    if "profile_id" in prepared_df.columns and prepared_df["profile_id"].notna().any():
        profile_count = int(prepared_df["profile_id"].dropna().nunique())

    pres_min = None
    pres_max = None
    if "pres" in prepared_df.columns and prepared_df["pres"].notna().any():
        pres_min = float(prepared_df["pres"].min())
        pres_max = float(prepared_df["pres"].max())

    present_required = [field for field in REQUIRED_FIELDS if field in prepared_df.columns]
    missing_fraction = None
    if present_required:
        total_cells = len(prepared_df) * len(present_required)
        missing_cells = int(prepared_df[present_required].isna().sum().sum())
        missing_fraction = float(missing_cells / total_cells) if total_cells > 0 else None

    return {
        "row_count": row_count,
        "profile_count": profile_count,
        "pres_min": pres_min,
        "pres_max": pres_max,
        "missing_fraction": missing_fraction,
        "has_lat": bool("lat" in prepared_df.columns and prepared_df["lat"].notna().any()),
        "has_lon": bool("lon" in prepared_df.columns and prepared_df["lon"].notna().any()),
        "has_juld": bool("juld" in prepared_df.columns and prepared_df["juld"].notna().any()),
        "mapped_fields": mapping,
    }


def _selectbox_index(options: list[str], current_value: str | None) -> int:
    if current_value is None:
        return 0
    try:
        return options.index(current_value)
    except ValueError:
        return 0


def _mapping_payload(mapping: dict[str, str | None]) -> dict[str, str]:
    return {field: column for field, column in mapping.items() if column is not None}


def _mapping_matches_detected(current_mapping: dict[str, str | None], detected_mapping: dict[str, str | None]) -> bool:
    return _mapping_payload(current_mapping) == _mapping_payload(detected_mapping)


def _persist_result(result, qc_summary: dict[str, Any]) -> None:
    st.session_state[SESSION_KEYS["raw_df"]] = result.raw_df
    st.session_state[SESSION_KEYS["prepared_df"]] = result.prepared_df
    st.session_state[SESSION_KEYS["mapping"]] = result.detection.mapping
    st.session_state[SESSION_KEYS["validation"]] = {
        "is_valid": result.validation.is_valid,
        "errors": result.validation.errors,
        "warnings": result.validation.warnings,
        "stats": result.validation.stats,
    }
    st.session_state[SESSION_KEYS["qc_summary"]] = qc_summary
    st.session_state[SESSION_KEYS["source_name"]] = result.source_name
    st.session_state[SESSION_KEYS["dataset_ready"]] = False


def _persist_preprocessing(preprocessing_result) -> None:
    st.session_state[SESSION_KEYS["preprocessing"]] = preprocessing_result
    st.session_state[SESSION_KEYS["preprocessing_summary"]] = preprocessing_result.summary
    st.session_state[SESSION_KEYS["dataset_ready"]] = True


def _clear_preprocessing_state() -> None:
    st.session_state.pop(SESSION_KEYS["preprocessing"], None)
    st.session_state.pop(SESSION_KEYS["preprocessing_summary"], None)
    st.session_state[SESSION_KEYS["dataset_ready"]] = False


def _clear_downstream_state() -> None:
    for key in DOWNSTREAM_STATE_KEYS:
        st.session_state.pop(key, None)


def _clear_loaded_source_state() -> None:
    st.session_state.pop(SESSION_KEYS["initial_result"], None)
    st.session_state.pop(SESSION_KEYS["loaded_signature"], None)


def _render_qc_summary(qc_summary: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Число строк", qc_summary["row_count"], help="Сколько строк содержит исходная таблица после чтения файла.")
    c2.metric("Число профилей", qc_summary["profile_count"], help="Сколько отдельных профилей найдено в текущем наборе.")
    depth_label = "n/a"
    if qc_summary["pres_min"] is not None and qc_summary["pres_max"] is not None:
        depth_label = f"{qc_summary['pres_min']:.1f} .. {qc_summary['pres_max']:.1f}"
    c3.metric("Диапазон глубин", depth_label, help="Минимальное и максимальное давление или глубина в наборе.")
    missing_label = "n/a"
    if qc_summary["missing_fraction"] is not None:
        missing_label = f"{qc_summary['missing_fraction'] * 100:.2f}%"
    c4.metric("Доля пропусков", missing_label, help="Доля отсутствующих значений среди обязательных полей pres, temp и psal.")

    p1, p2, p3 = st.columns(3)
    p1.metric("lat", "yes" if qc_summary["has_lat"] else "no", help="Есть ли в данных широта профиля.")
    p2.metric("lon", "yes" if qc_summary["has_lon"] else "no", help="Есть ли в данных долгота профиля.")
    p3.metric("juld", "yes" if qc_summary["has_juld"] else "no", help="Есть ли в данных время наблюдения профиля.")


def _resolve_table_source(uploaded_file, local_path_text: str, sample_name: str) -> tuple[Any | None, str | None, str | None]:
    normalized_local_path = local_path_text.strip()
    if sample_name != "— не выбрано —":
        sample_path = LOCAL_SAMPLE_PATHS[sample_name]
        return sample_path, sample_path.name, f"Локальный sample: `{sample_path}`"
    if normalized_local_path:
        local_path = Path(normalized_local_path).expanduser()
        return local_path, local_path.name, f"Локальный путь: `{local_path}`"
    if uploaded_file is not None:
        return uploaded_file, uploaded_file.name, None
    return None, None, None


setup_page("Загрузка данных")
render_sidebar("Загрузка данных")
render_hero(
    "Загрузка данных",
    "Загрузите `txt`, `csv` или `xlsx`, затем отдельно подтвердите чтение файла и подготовку набора. Это делает поток стабильнее для больших таблиц.",
)

with st.form("source_selection_form", clear_on_submit=False):
    uploaded = st.file_uploader(
        "Загрузка табличного файла профиля",
        type=["txt", "csv", "xlsx"],
        help="Поддерживаются табличные форматы .txt, .csv и .xlsx.",
    )

    st.caption("Если файл большой и браузерная загрузка нестабильна, можно прочитать его напрямую с локального диска.")
    path_col, sample_col = st.columns([1.2, 0.8], gap="large")
    with path_col:
        local_path_input = st.text_input(
            "Локальный путь к файлу",
            value="",
            placeholder=r"artifacts\demo_datasets\bgc_argo_demo_small.csv",
            help="Подходит для больших локальных CSV/XLSX, когда browser upload работает нестабильно.",
        )
    with sample_col:
        sample_choice = st.selectbox(
            "Быстрый sample",
            options=["— не выбрано —"] + list(LOCAL_SAMPLE_PATHS.keys()),
            index=0,
            help="Внутренние файлы проекта для быстрой проверки потока.",
        )
    st.caption("Шаг 1. Сначала прочитайте файл, чтобы увидеть его содержимое и автоматическое определение колонок.")
    read_requested = st.form_submit_button("Прочитать файл", type="primary")

source_object, source_name_hint, source_note = _resolve_table_source(uploaded, local_path_input, sample_choice)

if source_object is None:
    st.info("Загрузите `.txt`, `.csv` или `.xlsx`, чтобы подготовить набор профилей для Profile Lab, Batch Review и Map Explorer.")
    render_footer()
    st.stop()

source_signature_suffix = getattr(source_object, "size", "path")
file_signature = f"{source_name_hint}:{source_signature_suffix}:{local_path_input.strip()}:{sample_choice}"
current_loaded_signature = st.session_state.get(SESSION_KEYS["loaded_signature"])

if st.session_state.get(SESSION_KEYS["file_signature"]) != file_signature:
    st.session_state[SESSION_KEYS["file_signature"]] = file_signature
    _clear_loaded_source_state()
    _clear_downstream_state()
    _clear_preprocessing_state()

if read_requested:
    try:
        if source_note:
            st.info(source_note)
        with st.spinner("Читаю файл и определяю колонки..."):
            initial_result = load_and_validate_user_table(source_object, filename=source_name_hint)
        st.session_state[SESSION_KEYS["initial_result"]] = initial_result
        st.session_state[SESSION_KEYS["loaded_signature"]] = file_signature
        st.session_state[SESSION_KEYS["mapping"]] = initial_result.detection.mapping.copy()
        _clear_downstream_state()
        _clear_preprocessing_state()
    except Exception as exc:
        _clear_loaded_source_state()
        st.error(f"Не удалось прочитать файл: {exc}")
        render_footer()
        st.stop()

if st.session_state.get(SESSION_KEYS["loaded_signature"]) != file_signature:
    if source_note:
        st.info(source_note)
    st.info("Выберите источник данных и нажмите `Прочитать файл`.")
    render_footer()
    st.stop()

initial_result = st.session_state.get(SESSION_KEYS["initial_result"])
if initial_result is None:
    st.info("Выберите источник данных и нажмите `Прочитать файл`.")
    render_footer()
    st.stop()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Preview", help="Первые строки исходной таблицы. Это быстрый способ проверить, что файл прочитался правильно.")
    st.caption(f"Файл: `{initial_result.source_name}` · формат: `{initial_result.file_type}`")
    st.dataframe(initial_result.raw_df.head(50), use_container_width=True)

with right:
    st.subheader(
        "Автоопределение колонок",
        help="Система пытается сама понять, какие столбцы соответствуют давлению, температуре, солёности и метаданным.",
    )
    auto_rows = []
    for field in CANONICAL_FIELDS:
        auto_rows.append(
            {
                "field": field,
                "detected_column": initial_result.detection.mapping.get(field),
                "confidence": round(initial_result.detection.confidence.get(field, 0.0), 2),
            }
        )
    st.dataframe(pd.DataFrame(auto_rows), use_container_width=True)

st.subheader(
    "Ручное сопоставление полей",
    help="Если автоматическое определение ошиблось, здесь можно вручную указать, какая колонка отвечает за каждый параметр.",
)
st.caption("Если auto-detection определил колонки неверно или не полностью, выберите нужные вручную.")

available_columns = ["— not selected —"] + list(initial_result.raw_df.columns)
default_mapping = st.session_state.get(SESSION_KEYS["mapping"], initial_result.detection.mapping)
with st.form("mapping_and_prepare_form", clear_on_submit=False):
    mapping_columns = st.columns(4)
    current_mapping: dict[str, str | None] = {}
    for idx, field in enumerate(CANONICAL_FIELDS):
        with mapping_columns[idx % 4]:
            selected_column = st.selectbox(
                f"{field}",
                options=available_columns,
                index=_selectbox_index(available_columns, default_mapping.get(field)),
                key=_mapping_widget_key(field, file_signature),
                help="Обязательно для pres/temp/psal. Остальные поля опциональны.",
            )
            current_mapping[field] = None if selected_column == "— not selected —" else selected_column
    st.caption("Шаг 2. После проверки колонок запустите QC и научную предобработку, чтобы набор стал доступен на остальных страницах.")
    prepare_requested = st.form_submit_button("Подготовить набор", type="primary")

st.session_state[SESSION_KEYS["mapping"]] = current_mapping.copy()

result = None
preprocessing_error = None
preprocessing_result = st.session_state.get(SESSION_KEYS["preprocessing"])
qc_summary = st.session_state.get(SESSION_KEYS["qc_summary"])

if prepare_requested:
    mapping_payload = _mapping_payload(current_mapping)
    if _mapping_matches_detected(current_mapping, initial_result.detection.mapping):
        result = initial_result
    else:
        with st.spinner("Применяю выбранное сопоставление колонок..."):
            result = load_and_validate_user_table(
                source_object,
                filename=source_name_hint,
                column_mapping=mapping_payload,
            )
    qc_summary = _build_qc_summary(result.prepared_df, result.detection.mapping)
    _persist_result(result, qc_summary)

    if result.validation.is_valid:
        try:
            with st.spinner("Готовлю общую глубинную сетку и derived-features..."):
                preprocessing_result = preprocess_scientific_dataframe(result.prepared_df)
            _persist_preprocessing(preprocessing_result)
        except Exception as exc:
            preprocessing_error = str(exc)
            _clear_preprocessing_state()
            _clear_downstream_state()
            preprocessing_result = None
    else:
        _clear_preprocessing_state()
        _clear_downstream_state()
        preprocessing_result = None
elif st.session_state.get(SESSION_KEYS["prepared_df"]) is not None and st.session_state.get(SESSION_KEYS["source_name"]) == source_name_hint:
    result = type(
        "_PreparedResultView",
        (),
        {
            "prepared_df": st.session_state.get(SESSION_KEYS["prepared_df"]),
            "detection": type("_Detection", (), {"mapping": st.session_state.get(SESSION_KEYS["mapping"], default_mapping)})(),
            "validation": type(
                "_Validation",
                (),
                {
                    "is_valid": st.session_state.get(SESSION_KEYS["validation"], {}).get("is_valid", False),
                    "errors": st.session_state.get(SESSION_KEYS["validation"], {}).get("errors", []),
                    "warnings": st.session_state.get(SESSION_KEYS["validation"], {}).get("warnings", []),
                },
            )(),
        },
    )()

if result is None or qc_summary is None:
    st.info("Проверьте mapping и нажмите `Подготовить набор`, чтобы выполнить QC и scientific preprocessing.")
    render_footer()
    st.stop()

st.subheader("QC Summary", help="Короткая проверка качества данных перед последующим анализом.")
_render_qc_summary(qc_summary)

if result.validation.errors:
    st.error("Validation errors")
    for error in result.validation.errors:
        st.write(f"- {error}")
    st.info(
        "Текущий файл сохранён только как черновой просмотр. Разделы `Карта профилей`, `Анализ профиля` и "
        "`Сводка по набору` откроются после успешной QC-валидации и scientific preprocessing."
    )
else:
    st.success("Файл прошел базовую QC-валидацию.")
    render_text_page_link("pages/5_Profile_Lab.py", "Перейти в Profile Lab")

if result.validation.warnings:
    st.warning("Warnings")
    for warning in result.validation.warnings:
        st.write(f"- {warning}")

st.subheader("Итоговый mapping", help="Финальная таблица соответствия между колонками вашего файла и полями приложения.")
mapping_table = pd.DataFrame(
    [{"field": field, "column": result.detection.mapping.get(field)} for field in CANONICAL_FIELDS]
)
st.dataframe(mapping_table, use_container_width=True)

st.subheader(
    "Scientific Preprocessing",
    help="Этап, на котором профили переводятся на общую глубинную сетку и подготавливаются признаки для дальнейшего анализа.",
)
if preprocessing_error:
    st.warning(f"Scientific preprocessing is unavailable for downstream pages: {preprocessing_error}")
elif preprocessing_result is None:
    st.caption("Профильная сетка и derived-features будут сохранены после успешной QC-валидации.")
else:
    summary = preprocessing_result.summary
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Profiles prepared", summary["profile_count"], help="Сколько профилей успешно подготовлено для аналитики.")
    p2.metric("Grid levels", summary["grid_level_count"], help="Сколько уровней содержит общая глубинная сетка.")
    p3.metric(
        "Mean coverage",
        f"{summary['mean_coverage'] * 100:.1f}%",
        help="Средняя доля сетки, реально покрытая данными профиля. Чем выше значение, тем надёжнее последующий анализ.",
    )
    p4.metric(
        "Valid levels",
        f"{summary['min_valid_levels']} .. {summary['max_valid_levels']}",
        help="Минимальное и максимальное число валидных уровней среди подготовленных профилей.",
    )
    example_profile = preprocessing_result.profiles[0]
    st.caption(
        "Подготовленные профили уже сохранены в `session_state` и доступны на страницах `Карта профилей`, `Profile Lab` и `Batch Review`."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "pres": example_profile.grid,
                "temp": example_profile.x_raw[:, 0],
                "psal": example_profile.x_raw[:, 1],
                "temp_grad": example_profile.gradients[:, 0],
                "psal_grad": example_profile.gradients[:, 1],
                "core_valid": example_profile.valid_mask[:, 0].astype(int),
            }
        ).head(30),
        use_container_width=True,
    )

st.subheader("Следующий шаг", help="Куда переходить после успешной подготовки набора.")
st.write("- Перейдите в `Profile Lab`, если хотите разобрать один профиль подробно.")
st.write("- Откройте `Batch Review`, если нужен обзор по всему набору.")
st.write("- Используйте `Карта профилей`, если хотите сначала выбрать профиль по координатам.")

render_footer()
