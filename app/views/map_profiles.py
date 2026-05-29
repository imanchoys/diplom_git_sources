from __future__ import annotations

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from app.layout import render_footer, render_hero, render_sidebar, render_text_page_link, setup_page
from app.services import build_profile_catalog

SESSION_KEYS = {
    "dataset_ready": "input_dataset_ready",
    "prepared_df": "input_prepared_df",
    "source_name": "input_source_name",
    "preprocessing": "scientific_preprocessing_batch",
    "validation": "input_validation",
    "selected_profile": "profile_lab_selected_profile",
    "map_catalog": "map_explorer_catalog",
    "active_profile": "map_explorer_active_profile",
}

COVERAGE_LABELS = {
    "high": "Высокое покрытие",
    "moderate": "Умеренное покрытие",
    "limited": "Ограниченное покрытие",
}

COVERAGE_COLORS = {
    "Высокое покрытие": "#1F5A94",
    "Умеренное покрытие": "#D6A34B",
    "Ограниченное покрытие": "#C05A3D",
}


def _build_catalog(frame: pd.DataFrame, preprocessing_profiles: tuple[dict[str, float], ...]) -> pd.DataFrame:
    class _Batch:
        def __init__(self, payload):
            self.profiles = payload

    payload = []
    for item in preprocessing_profiles:
        payload.append(
            type(
                "_ProfileStub",
                (),
                {
                    "profile_key": item["profile_key"],
                    "coverage": item["coverage"],
                    "valid_level_count": item["valid_level_count"],
                },
            )()
        )
    batch = _Batch(payload)
    return build_profile_catalog(frame.copy(), preprocessing_batch=batch)


def _batch_payload(preprocessing_batch) -> tuple[dict[str, float], ...]:
    if preprocessing_batch is None:
        return tuple()
    return tuple(
        {
            "profile_key": str(profile.profile_key),
            "coverage": float(profile.coverage),
            "valid_level_count": int(profile.valid_level_count),
        }
        for profile in preprocessing_batch.profiles
    )


def _filter_catalog(
    catalog: pd.DataFrame,
    *,
    depth_range: tuple[float, float],
    require_lat_lon: bool,
    require_juld: bool,
) -> pd.DataFrame:
    filtered = catalog.copy()
    if not filtered.empty:
        filtered = filtered.loc[
            filtered["depth_max_dbar"].fillna(-np.inf).between(float(depth_range[0]), float(depth_range[1]))
        ]

    if require_lat_lon:
        filtered = filtered.loc[filtered["has_lat"] & filtered["has_lon"]]
    if require_juld:
        filtered = filtered.loc[filtered["has_juld"]]
    return filtered.reset_index(drop=True)


def _format_metadata_status(row: pd.Series) -> str:
    return "Полные метаданные" if bool(row["has_full_metadata"]) else "Частичные метаданные"


def _coverage_band(coverage: float) -> str:
    if pd.isna(coverage):
        return "Ограниченное покрытие"
    if float(coverage) >= 0.70:
        return "Высокое покрытие"
    if float(coverage) >= 0.50:
        return "Умеренное покрытие"
    return "Ограниченное покрытие"


def _build_map_figure(filtered_catalog: pd.DataFrame):
    valid_points = filtered_catalog.loc[filtered_catalog["has_lat"] & filtered_catalog["has_lon"]].copy()
    if valid_points.empty:
        return None

    valid_points["display_lon"] = ((valid_points["lon"] + 180.0) % 360.0) - 180.0
    valid_points["coverage_band"] = valid_points["coverage"].apply(_coverage_band)
    valid_points["coverage_percent"] = valid_points["coverage"].apply(
        lambda value: f"{float(value) * 100:.1f}%" if pd.notna(value) else "n/a"
    )
    valid_points["depth_range_text"] = valid_points.apply(
        lambda row: (
            f"{float(row['depth_min_dbar']):.1f} .. {float(row['depth_max_dbar']):.1f}"
            if pd.notna(row["depth_min_dbar"]) and pd.notna(row["depth_max_dbar"])
            else "n/a"
        ),
        axis=1,
    )
    valid_points["depth_text"] = valid_points["depth_max_dbar"].apply(
        lambda value: f"{float(value):.1f}" if pd.notna(value) else "n/a"
    )
    valid_points["valid_levels_text"] = valid_points["valid_level_count"].apply(
        lambda value: str(int(value)) if pd.notna(value) else "n/a"
    )
    valid_points["row_count_text"] = valid_points["row_count"].apply(
        lambda value: str(int(value)) if pd.notna(value) else "n/a"
    )
    valid_points["juld_text"] = valid_points["juld"].apply(
        lambda value: f"{float(value):.3f}" if pd.notna(value) else "n/a"
    )
    valid_points["mean_temp_text"] = valid_points["mean_temp_c"].apply(
        lambda value: f"{float(value):.2f} °C" if pd.notna(value) else "n/a"
    )
    valid_points["mean_psal_text"] = valid_points["mean_psal"].apply(
        lambda value: f"{float(value):.2f}" if pd.notna(value) else "n/a"
    )
    valid_points["mean_doxy_text"] = valid_points["mean_doxy"].apply(
        lambda value: f"{float(value):.2f}" if pd.notna(value) else "n/a"
    )
    valid_points["mean_chla_text"] = valid_points["mean_chla"].apply(
        lambda value: f"{float(value):.3f}" if pd.notna(value) else "n/a"
    )
    valid_points["mean_bbp700_text"] = valid_points["mean_bbp700"].apply(
        lambda value: f"{float(value):.4f}" if pd.notna(value) else "n/a"
    )
    valid_points["metadata_text"] = valid_points.apply(_format_metadata_status, axis=1)
    valid_points["tooltip_html"] = valid_points.apply(
        lambda row: (
            f"<b>{row['profile_id']}</b><br/>"
            f"<span style='color:#5a6c83;'>Location</span><br/>"
            f"Latitude: {float(row['lat']):.3f}<br/>"
            f"Longitude: {float(row['display_lon']):.3f}<br/>"
            f"<span style='color:#5a6c83;'>Profile summary</span><br/>"
            f"Coverage: {row['coverage_percent']}<br/>"
            f"Depth range: {row['depth_range_text']} dbar<br/>"
            f"Depth max: {row['depth_text']} dbar<br/>"
            f"Profile rows: {row['row_count_text']}<br/>"
            f"Valid grid levels: {row['valid_levels_text']}<br/>"
            f"JULD: {row['juld_text']}<br/>"
            f"Mean temperature: {row['mean_temp_text']}<br/>"
            f"Mean salinity: {row['mean_psal_text']}<br/>"
            f"Mean DOXY: {row['mean_doxy_text']}<br/>"
            f"Mean CHLA: {row['mean_chla_text']}<br/>"
            f"Mean BBP700: {row['mean_bbp700_text']}<br/>"
            f"Metadata: {row['metadata_text']}"
        ),
        axis=1,
    )
    valid_points["color"] = valid_points["coverage_band"].map(
        {
            "Высокое покрытие": [31, 90, 148, 220],
            "Умеренное покрытие": [214, 163, 75, 220],
            "Ограниченное покрытие": [192, 90, 61, 220],
        }
    )

    lat_center = float(valid_points["lat"].mean())
    lon_center = float(valid_points["display_lon"].mean())
    lat_span = float(valid_points["lat"].max() - valid_points["lat"].min()) if len(valid_points) > 1 else 20.0
    lon_span = float(valid_points["display_lon"].max() - valid_points["display_lon"].min()) if len(valid_points) > 1 else 40.0
    span = max(lat_span, lon_span, 20.0)
    zoom = 1.2 if span > 160 else 1.8 if span > 80 else 2.4 if span > 35 else 3.2

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=valid_points,
        get_position="[display_lon, lat]",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=1,
        get_radius=65000,
        pickable=True,
        stroked=True,
        filled=True,
        radius_min_pixels=4,
        radius_max_pixels=9,
    )

    return pdk.Deck(
        map_style="light",
        initial_view_state=pdk.ViewState(
            latitude=lat_center,
            longitude=lon_center,
            zoom=zoom,
            pitch=0,
        ),
        layers=[layer],
        tooltip={"html": "{tooltip_html}", "style": {"fontFamily": "IBM Plex Sans, Arial, sans-serif"}},
    )


def _render_profile_card(row: pd.Series) -> None:
    st.subheader(
        "Карточка профиля",
        help="Краткая сводка по выбранному профилю: идентификатор, положение, максимальная глубина и наличие служебных метаданных.",
    )
    st.markdown(
        f"""
        <div class="profile-card">
            <div class="profile-card-label">Profile ID</div>
            <div class="profile-card-id">{row["profile_id"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_metrics = st.columns(2, gap="medium")
    top_metrics[0].metric(
        "Максимальная глубина, dbar",
        f"{float(row['depth_max_dbar']):.1f}" if pd.notna(row["depth_max_dbar"]) else "n/a",
        help="Самое глубокое измерение давления в текущем профиле. В профилях Argo используется давление в dbar как вертикальная координата.",
    )
    top_metrics[1].metric(
        "Покрытие профиля",
        f"{float(row['coverage']) * 100:.1f}%" if pd.notna(row["coverage"]) else "n/a",
        help="Доля общей глубинной сетки, для которой у профиля есть реальные наблюдения. Чем выше покрытие, тем устойчивее последующий анализ.",
    )

    mid_metrics = st.columns(2, gap="medium")
    mid_metrics[0].metric(
        "Широта",
        f"{float(row['lat']):.3f}" if pd.notna(row["lat"]) else "n/a",
        help="Географическая широта профиля. Нужна для пространственного контекста и для части BGC-признаков.",
    )
    mid_metrics[1].metric(
        "Долгота",
        f"{float(row['lon']):.3f}" if pd.notna(row["lon"]) else "n/a",
        help="Географическая долгота профиля. Нужна для пространственного контекста и для части BGC-признаков.",
    )

    bottom_metrics = st.columns(2, gap="medium")
    bottom_metrics[0].metric(
        "JULD доступен",
        "да" if bool(row["has_juld"]) else "нет",
        help="JULD — это дата/время профиля в формате Argo. Важна для сезонных и временных признаков.",
    )
    bottom_metrics[1].metric(
        "Метаданные",
        "полные" if bool(row["has_full_metadata"]) else "частичные",
        help="Полные метаданные означают, что одновременно доступны широта, долгота и время профиля.",
    )

    st.caption(
        "Карточка нужна как короткий паспорт профиля перед переходом к подробному разбору в разделе `Анализ профиля`."
    )


setup_page("Карта профилей")
render_sidebar("Карта профилей")
render_hero(
    "Карта профилей",
    "Пространственный обзор загруженного набора: фильтры по профилям, выбор точки наблюдения и быстрый переход к подробному анализу отдельного профиля.",
)

prepared_df = st.session_state.get(SESSION_KEYS["prepared_df"])
dataset_ready = bool(st.session_state.get(SESSION_KEYS["dataset_ready"], False))
preprocessing_batch = st.session_state.get(SESSION_KEYS["preprocessing"])
source_name = st.session_state.get(SESSION_KEYS["source_name"], "uploaded table")
validation = st.session_state.get(SESSION_KEYS["validation"])

if prepared_df is None or not dataset_ready:
    if validation and validation.get("errors"):
        st.warning(f"Current dataset is not ready for the map view: {validation['errors'][0]}")
    st.info("Сначала загрузите файл, исправьте QC-ошибки и дождитесь scientific preprocessing на странице `Загрузка данных`.")
    render_text_page_link("upload", "Открыть загрузку данных")
    render_footer()
    st.stop()

with st.spinner("Собираю каталог профилей для карты..."):
    catalog = _build_catalog(prepared_df, _batch_payload(preprocessing_batch))
st.session_state[SESSION_KEYS["map_catalog"]] = catalog

if catalog.empty:
    st.warning("Profile catalog is unavailable for the current dataset. Check that the table contains at least `pres`, `temp`, and `psal`.")
    render_footer()
    st.stop()

depth_min = float(catalog["depth_max_dbar"].min()) if catalog["depth_max_dbar"].notna().any() else 0.0
depth_max = float(catalog["depth_max_dbar"].max()) if catalog["depth_max_dbar"].notna().any() else 2000.0

active_profile_id = st.session_state.get(SESSION_KEYS["active_profile"])
profile_options = catalog["profile_id"].astype(str).tolist()
default_index = 0
if active_profile_id in profile_options:
    default_index = profile_options.index(str(active_profile_id))

controls_left, controls_mid, controls_right = st.columns([1.0, 1.0, 0.85], gap="large")
with controls_left:
    depth_range = st.slider(
        "Фильтр по максимальной глубине, dbar",
        min_value=float(depth_min),
        max_value=float(depth_max),
        value=(float(depth_min), float(depth_max)),
        step=max((depth_max - depth_min) / 100.0, 1.0),
        help="Ограничивает набор профилей по их максимальной глубине. Удобно, если нужно посмотреть только мелкие или только глубокие профили.",
    )
with controls_mid:
    selected_profile_id = st.selectbox(
        "Профиль для просмотра",
        options=profile_options,
        index=default_index,
        help="Это основной выбор профиля для карточки и для последующего перехода в подробный анализ. У списка есть встроенный поиск по вводу.",
    )
    st.session_state[SESSION_KEYS["active_profile"]] = str(selected_profile_id)
with controls_right:
    require_lat_lon = st.checkbox(
        "Только профили с lat/lon",
        value=True,
        help="Оставляет только профили, у которых известны координаты. Для карты это обычно полезно включать.",
    )
    require_juld = st.checkbox(
        "Только профили с JULD",
        value=False,
        help="Оставляет только профили, у которых есть временная метка. Это бывает полезно для последующего BGC-анализа.",
    )
    show_all_profiles = st.checkbox(
        "Показывать на карте все профили из файла",
        value=True,
        help="Если включено, карта показывает весь текущий набор после фильтров. Если выключено, карта оставляет только выбранный профиль.",
    )

filtered_catalog = _filter_catalog(
    catalog,
    depth_range=depth_range,
    require_lat_lon=require_lat_lon,
    require_juld=require_juld,
)

st.caption(f"Источник: `{source_name}` · профилей в каталоге: `{len(catalog)}` · после фильтров: `{len(filtered_catalog)}`")

if filtered_catalog.empty:
    st.info("После текущих фильтров не осталось профилей. Ослабьте ограничения по глубине или метаданным.")
    render_footer()
    st.stop()

summary_metrics = st.columns(4)
summary_metrics[0].metric(
    "Профилей на экране",
    str(len(filtered_catalog)),
    help="Сколько профилей остаётся после текущих фильтров и участвует в обзорной карте.",
)
summary_metrics[1].metric(
    "С координатами",
    str(int((filtered_catalog['has_lat'] & filtered_catalog['has_lon']).sum())),
    help="Количество профилей, для которых доступны и широта, и долгота.",
)
summary_metrics[2].metric(
    "С JULD",
    str(int(filtered_catalog["has_juld"].sum())),
    help="Количество профилей, для которых известна дата/время профиля.",
)
summary_metrics[3].metric(
    "Среднее покрытие",
    f"{filtered_catalog['coverage'].dropna().mean() * 100:.1f}%" if filtered_catalog["coverage"].notna().any() else "n/a",
    help="Средняя доля глубинной сетки, заполненная данными, по всем профилям после фильтрации.",
)

if str(selected_profile_id) not in filtered_catalog["profile_id"].astype(str).tolist():
    fallback_profile_id = filtered_catalog.iloc[0]["profile_id"]
    selected_profile_id = str(fallback_profile_id)
    st.session_state[SESSION_KEYS["active_profile"]] = selected_profile_id

map_catalog = filtered_catalog
if not show_all_profiles:
    map_catalog = filtered_catalog.loc[filtered_catalog["profile_id"].astype(str) == str(selected_profile_id)].reset_index(drop=True)

map_col, card_col = st.columns([1.1, 0.9], gap="large")

with map_col:
    st.subheader("Карта профилей", help="Пространственное распределение профилей по координатам. Цвет точки показывает, насколько полно профиль покрывает глубинную сетку.")
    st.caption(
        "По умолчанию карта показывает все профили из текущего файла после фильтров. Цвет точки показывает покрытие профиля: синий означает хорошее покрытие, жёлтый — умеренное, красный — ограниченное."
    )
    map_figure = _build_map_figure(map_catalog)
    if map_figure is None:
        st.warning("No profiles with `lat/lon` remain after filtering.")
        st.session_state.pop(SESSION_KEYS["active_profile"], None)
    else:
        st.markdown("<div class='plot-frame'>", unsafe_allow_html=True)
        st.pydeck_chart(map_figure, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            "Карта используется как обзорный spatial layer. Для подробной аналитики профиль выбирается через поле `Профиль для просмотра`."
        )

active_row = None
if selected_profile_id:
    matched = filtered_catalog.loc[filtered_catalog["profile_id"].astype(str) == str(selected_profile_id)]
    if not matched.empty:
        active_row = matched.iloc[0]

with card_col:
    if active_row is None and not filtered_catalog.empty:
        active_row = filtered_catalog.iloc[0]
        st.session_state[SESSION_KEYS["active_profile"]] = str(active_row["profile_id"])

    if active_row is None:
        st.info("Выберите профиль в поле `Профиль для просмотра`, чтобы увидеть его краткую карточку.")
    else:
        _render_profile_card(active_row)
        if st.button(
            "Открыть анализ профиля",
            use_container_width=True,
            help="Передаёт выбранный профиль на страницу детального анализа.",
        ):
            st.session_state[SESSION_KEYS["selected_profile"]] = str(active_row["profile_id"])
            st.success("Профиль установлен как активный для раздела `Анализ профиля`.")

st.subheader(
    "Таблица отфильтрованных профилей",
    help="Компактный список профилей после применения фильтров. Подходит для быстрой сверки координат, глубины и полноты метаданных.",
)
st.caption("Таблица полезна, если нужно быстро сопоставить профиль на карте с его координатами, глубиной и наличием времени наблюдения.")
st.dataframe(
    filtered_catalog[
        [
            "profile_id",
            "lat",
            "lon",
            "depth_max_dbar",
            "coverage",
            "has_juld",
            "has_full_metadata",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

render_footer()
