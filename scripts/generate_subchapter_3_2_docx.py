from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


PLAN = [
    "Поддерживаемые входные форматы и место подсистемы подготовки в общем вычислительном конвейере.",
    "Автоматическое чтение таблицы, распознавание колонок и сценарий ручного сопоставления.",
    "Валидация табличных данных и прикладной контроль качества перед профильной обработкой.",
    "Построение единой глубинной сетки, derived-features и профильных структур для алгоритмов.",
    "Формирование каталога профилей и итоговая пригодность данных для последующих вычислительных подсистем.",
]


BODY = """3.2 Реализация подготовки и унификации входных данных

Подготовка и унификация входных данных в системе организованы как отдельный вычислительный слой, который принимает пользовательскую таблицу произвольного происхождения и переводит ее в строго определенное профильное представление. Архитектурно этот слой связывает внешний контур загрузки данных с последующими алгоритмами восстановления пропусков, прогноза биогеохимических параметров и вертикальной аналитики. Его задача состоит не только в чтении файла, но и в последовательном устранении неоднозначностей структуры таблицы, проверке физической корректности значений, приведении профилей к единой глубинной геометрии и выпуске производных признаков, пригодных для дальнейшего машинного и аналитического контура.

На вход подсистема принимает табличные файлы трех типов: `CSV`, `TXT` и `XLSX`. Для электронных таблиц используется чтение выбранного листа, тогда как для текстовых форматов сначала выполняется попытка автоматического определения разделителя, а затем поочередно проверяются наиболее вероятные варианты. После чтения имена колонок очищаются от служебных пробелов, а сама таблица сохраняется одновременно в исходной и в подготовленной форме. Тем самым уже на первом этапе система решает две задачи: изолирует прикладной код от различий конкретных файлов и сохраняет возможность проследить, как каноническое представление было получено из пользовательского ввода. Эта логика чтения, первичной подготовки и последующей валидации показана в листинге 3.9.

Листинг 3.9 - Чтение пользовательской таблицы, подготовка канонических полей и валидация
```python
def read_table_to_dataframe(
    source: Any,
    *,
    filename: str | None = None,
    sheet_name: int | str = 0,
) -> tuple[pd.DataFrame, str, str]:
    source_ref, resolved_name = _resolve_input_reference(source, filename=filename)
    suffix = Path(resolved_name).suffix.lower()

    if suffix not in {".txt", ".csv", ".xlsx"}:
        raise ValueError("Unsupported file type. Supported extensions: .txt, .csv, .xlsx")

    if suffix == ".xlsx":
        _rewind_if_possible(source_ref)
        frame = pd.read_excel(source_ref, sheet_name=sheet_name)
    else:
        frame = _read_delimited_table(source_ref, suffix)

    frame = frame.copy()
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame, resolved_name, suffix.lstrip(".")


def _prepare_dataframe(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    prepared = df.copy()
    for field, column_name in mapping.items():
        if column_name is None or column_name not in prepared.columns:
            continue
        prepared[field] = prepared[column_name]

    for field in NUMERIC_FIELDS:
        if field in prepared.columns:
            prepared[field] = pd.to_numeric(prepared[field], errors="coerce")

    if "pres" in prepared.columns:
        soft_clip_mask = prepared["pres"].notna() & prepared["pres"].lt(0.0) & prepared["pres"].ge(PRESSURE_SOFT_CLIP_LOWER)
        soft_clip_count = int(soft_clip_mask.sum())
        if soft_clip_count > 0:
            prepared.loc[soft_clip_mask, "pres"] = 0.0
        prepared.attrs["pres_soft_clip_count"] = soft_clip_count

    if "profile_id" in prepared.columns:
        prepared["profile_id"] = prepared["profile_id"].astype("string")

    return prepared


def validate_profile_table(
    prepared_df: pd.DataFrame,
    *,
    mapping: dict[str, str | None],
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "row_count": int(len(prepared_df)),
        "invalid_value_counts": {},
        "nonnull_counts": {},
        "pres_soft_clip_count": int(prepared_df.attrs.get("pres_soft_clip_count", 0)),
    }

    for field in REQUIRED_FIELDS:
        mapped_col = mapping.get(field)
        if mapped_col is None:
            errors.append(f"Required column `{field}` was not mapped.")
            continue
        if field not in prepared_df.columns:
            errors.append(f"Prepared DataFrame does not contain canonical column `{field}`.")
            continue
        nonnull_count = int(prepared_df[field].notna().sum())
        stats["nonnull_counts"][field] = nonnull_count
        if nonnull_count == 0:
            errors.append(f"Column `{field}` does not contain any numeric values after parsing.")

    for field, (lower, upper) in PHYSICAL_RANGES.items():
        if field not in prepared_df.columns:
            continue
        finite_mask = prepared_df[field].notna()
        if finite_mask.sum() == 0:
            continue
        invalid_mask = finite_mask & ((prepared_df[field] < lower) | (prepared_df[field] > upper))
        invalid_count = int(invalid_mask.sum())
        stats["invalid_value_counts"][field] = invalid_count
        if invalid_count > 0:
            sample_values = prepared_df.loc[invalid_mask, field].head(3).tolist()
            errors.append(
                f"Column `{field}` contains {invalid_count} values outside [{lower}, {upper}]. "
                f"Examples: {sample_values}"
            )

    if stats["pres_soft_clip_count"] > 0:
        warnings.append(
            f"Pressure values in [{PRESSURE_SOFT_CLIP_LOWER}, 0) were clipped to 0 dbar for {stats['pres_soft_clip_count']} rows."
        )

    if "pres" in prepared_df.columns and prepared_df["pres"].notna().sum() > 1:
        decreasing = int((prepared_df["pres"].dropna().diff() < 0).sum())
        stats["pres_decreasing_steps"] = decreasing
        if decreasing > 0:
            warnings.append(
                "Pressure column is not monotonic in some rows. This is allowed, but the profile may need sorting before inference."
            )

    is_valid = len(errors) == 0
    return ValidationResult(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
        stats=stats,
    )
```

Внутренним ядром сопоставления служит система канонических полей, в которой обязательными считаются `pres`, `temp` и `psal`, а координаты, время и идентификатор профиля рассматриваются как расширяющие метаданные. Для каждого канонического поля задан набор допустимых синонимов, поэтому модуль может распознать не только точные имена, но и часто встречающиеся варианты вроде `pressure_dbar`, `temperature_c`, `salinity`, `latitude`, `longitude` или `profile`. Автоматическое определение работает через систему баллов: точное совпадение канонического имени получает максимальный приоритет, совпадение с псевдонимом оценивается почти так же высоко, а более слабые эвристики основаны на префиксах и вхождении значимой подстроки. После ранжирования выбирается лучший кандидат, а также сохраняется список альтернативных вариантов для интерфейса ручного сопоставления. Эта процедура особенно важна, потому что делает подсистему устойчивой к неоднородным схемам именования, но при этом не допускает скрытого молчаливого выбора сомнительной колонки. Алгоритм автоматического определения и формирования сценария ручного сопоставления приведен в листинге 3.10.

Листинг 3.10 - Автоматическое определение колонок и формирование payload для ручного сопоставления
```python
def detect_table_columns(df: pd.DataFrame) -> ColumnDetectionResult:
    available_columns = [str(col) for col in df.columns]

    mapping: dict[str, str | None] = {field: None for field in CANONICAL_FIELDS}
    confidence: dict[str, float] = {field: 0.0 for field in CANONICAL_FIELDS}
    suggestions: dict[str, list[str]] = {}

    for field in CANONICAL_FIELDS:
        aliases = tuple(_normalize_name(alias) for alias in COLUMN_ALIASES[field])
        long_aliases = tuple(alias for alias in aliases if len(alias) >= 4)
        scored: list[tuple[float, str]] = []
        for original_col in df.columns:
            normalized_col = _normalize_name(original_col)
            score = 0.0
            if normalized_col == field:
                score = 1.0
            elif normalized_col in aliases:
                score = 0.98
            elif normalized_col.startswith(field):
                score = 0.82
            elif any(normalized_col.startswith(alias) for alias in aliases):
                score = 0.8
            elif field in normalized_col or any(alias in normalized_col for alias in long_aliases):
                score = 0.6
            if score > 0:
                scored.append((score, str(original_col)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        suggestions[field] = [column for _, column in scored[:5]]
        if scored:
            mapping[field] = scored[0][1]
            confidence[field] = float(scored[0][0])

    used_columns: set[str] = set()
    for field in CANONICAL_FIELDS:
        candidate = mapping[field]
        if candidate is None:
            continue
        if candidate in used_columns and field not in {"lat", "lon", "juld", "profile_id"}:
            mapping[field] = None
            confidence[field] = 0.0
        else:
            used_columns.add(candidate)

    missing_required = [
        field
        for field in REQUIRED_FIELDS
        if mapping[field] is None or confidence[field] < 0.8
    ]
    manual_mapping_required = len(missing_required) > 0

    return ColumnDetectionResult(
        mapping=mapping,
        confidence=confidence,
        manual_mapping_required=manual_mapping_required,
        missing_required=missing_required,
        available_columns=available_columns,
        suggestions=suggestions,
    )


def _build_manual_mapping_payload(detection: ColumnDetectionResult) -> dict[str, Any]:
    return {
        "required_fields": list(REQUIRED_FIELDS),
        "optional_fields": list(OPTIONAL_FIELDS),
        "available_columns": detection.available_columns,
        "current_mapping": detection.mapping,
        "suggestions": detection.suggestions,
        "missing_required": detection.missing_required,
    }
```

Если хотя бы одно обязательное поле не найдено либо найдено с низкой уверенностью, система не пытается продолжать работу в полностью автоматическом режиме. Вместо этого она возвращает структуру `manual_mapping`, содержащую список обязательных и необязательных полей, перечень всех доступных колонок, текущие предположения модуля и альтернативные предложения по каждому полю. Благодаря этому пользовательский интерфейс получает не абстрактную ошибку, а уже подготовленную схему диалога для явного выбора соответствий. В smoke-тесте подсистемы этот сценарий зафиксирован отдельным примером, где стандартные колонки давления, температуры и солености заменены неоднозначным набором имен, поэтому модуль обязан вернуть payload для ручного сопоставления. Такой механизм особенно важен для реальной эксплуатации, поскольку практические входные таблицы редко следуют единому шаблону именования.

[Рисунок 3.2 - Конвейер подготовки и унификации входных данных от пользовательской таблицы к профильному представлению]

[Таблица 3.2 - Канонические поля системы и поддерживаемые варианты автоматического сопоставления]

После определения колонок данные переходят к этапу прикладной валидации и контроля качества. На этой стадии проверяется, что все обязательные поля действительно сопоставлены и после числового парсинга содержат хотя бы одно валидное значение. Затем модуль контролирует физические диапазоны давления, температуры, солености и, при наличии, координат. Значения давления в узком интервале от `-5` до `0` дбар не отбрасываются немедленно, а мягко приводятся к нулю с фиксацией числа таких исправлений в статистике подготовки. Одновременно вычисляется число нечисловых и выходящих за диапазон значений, а также формируется предупреждение, если последовательность давления внутри таблицы оказывается немонотонной. Важно, что здесь контроль качества понимается как слой инженерной и физической надежности табличного ввода. Он не заменяет океанографическую интерпретацию профиля, но гарантирует, что следующий этап обработки получает уже очищенный и формально согласованный набор наблюдений.

Следующим шагом является перевод табличных данных в единый профильный формат. Для этого система строит общую глубинную сетку. Сначала она пытается извлечь сетку из сохраненных артефактов предобработки или параметров модели; если такой артефакт недоступен, используется резервная сетка от `0` до `2000` дбар с шагом `10` дбар. За счет этого все последующие вычислительные подсистемы работают в одинаковой вертикальной геометрии и не зависят от исходного числа уровней в пользовательском профиле. Затем температура и соленость независимо ресэмплируются на эту сетку, и для каждого горизонта определяется, поддержан ли он наблюдениями одновременно по обоим каналам. Формирование единой сетки, ресэмплинг профиля и выпуск derived-features показаны в листинге 3.11.

Листинг 3.11 - Построение единой глубинной сетки и профильная предобработка
```python
def resolve_preprocessing_grid() -> np.ndarray:
    candidate_paths = [
        IMPUTATION_ARTIFACTS_DIR / "gapfill_preprocessing.npz",
        LEGACY_GAPFILL_EXPORT_DIR / "gapfill_preprocessing.npz",
    ]
    for path in candidate_paths:
        grid = _load_grid_from_npz(path)
        if grid is not None:
            return grid

    candidate_scalers = [
        Path("legacy") / "bgc_artifacts" / "bgc_scalers_p5000_f6000.npz",
        Path("legacy") / "bgc_artifacts" / "bgc_scalers.npz",
    ]
    root_dir = LEGACY_BGC_SUPPORT_PATH.parents[1]
    for relative_path in candidate_scalers:
        grid = _load_grid_from_npz(root_dir / relative_path)
        if grid is not None:
            return grid

    return FALLBACK_GRID.copy()


def preprocess_scientific_profile(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    lat: float = np.nan,
    lon: float = np.nan,
    juld: float = np.nan,
    profile_key: str = "profile_000",
    grid: np.ndarray | None = None,
) -> ScientificProfilePreprocessingResult:
    support = _load_legacy_support()
    target_grid = np.asarray(grid, dtype=np.float32) if grid is not None else resolve_preprocessing_grid()

    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    if not (len(pres_arr) == len(temp_arr) == len(psal_arr)):
        raise ValueError("`pres`, `temp` and `psal` must have equal lengths.")

    temp_g, temp_range = support.resample_profile_1d(
        pres_arr, temp_arr, target_grid, "temp", VALUE_BOUNDS, min_points=6
    )
    psal_g, psal_range = support.resample_profile_1d(
        pres_arr, psal_arr, target_grid, "psal", VALUE_BOUNDS, min_points=6
    )
    valid_levels = temp_range & psal_range & np.isfinite(temp_g) & np.isfinite(psal_g)
    valid_mask = np.repeat(valid_levels[:, None], 2, axis=1).astype(bool)
    x_raw = np.stack([temp_g, psal_g], axis=-1).astype(np.float32)
    gradients = np.stack(
        [
            _compute_vertical_gradient(temp_g, target_grid, valid_levels),
            _compute_vertical_gradient(psal_g, target_grid, valid_levels),
        ],
        axis=-1,
    ).astype(np.float32)

    profile_datetime = support.juld_to_datetime(_maybe_scalar(juld), REFERENCE_DATE)
    meta_frame = pd.DataFrame([{
        "lat": _maybe_scalar(lat),
        "lon": _maybe_scalar(lon),
        "juld": _maybe_scalar(juld),
        "profile_datetime": profile_datetime,
    }])
    meta_features = support.build_meta_features(meta_frame)[0].astype(np.float32)

    return ScientificProfilePreprocessingResult(
        profile_key=str(profile_key),
        grid=target_grid.astype(np.float32),
        x_raw=x_raw,
        valid_mask=valid_mask,
        coverage=float(valid_levels.sum() / len(target_grid)),
        valid_level_count=int(valid_levels.sum()),
        gradients=gradients,
        meta_features=meta_features,
        source_row_count=int(len(pres_arr)),
    )
```

В результате профильная предобработка выпускает не просто выровненные массивы температуры и солености, а полноценный объект вычисления. В него входят исходный двухканальный профиль `x_raw`, маска валидности `valid_mask`, покрытие профиля `coverage`, число поддержанных уровней `valid_level_count`, вертикальные градиенты обоих физических каналов и вектор `meta_features`, кодирующий географическое положение и сезонность наблюдения. Если входная таблица содержит несколько профилей, пакетная предобработка группирует строки по `profile_id`, для каждого профиля повторяет ту же процедуру и дополнительно рассчитывает сводные показатели партии, такие как число профилей, среднее покрытие и диапазон числа валидных уровней. Именно этот контракт данных затем напрямую потребляется модулями восстановления пропусков, BGC-инференса и вертикальной аналитики.

Поверх подготовленного профильного представления строится каталог профилей, который играет роль мостика между низкоуровневой численной обработкой и пользовательскими сценариями обзора данных. Каталог формируется по группам `profile_id` и для каждого профиля сохраняет объем исходных строк, глубинный диапазон, полноту метаданных, покрытие после ресэмплинга, число валидных уровней и усредненные значения доступных физических и биогеохимических переменных. Для поиска summary-признаков используется отдельный слой разрешения имен, поэтому система может извлечь средние значения температуры, солености, кислорода, хлорофилла и `BBP700` даже тогда, когда входные колонки названы немного по-разному. Построение каталога профилей показано в листинге 3.12.

Листинг 3.12 - Формирование каталога профилей и summary-признаков
```python
OPTIONAL_PROFILE_SUMMARY_COLUMNS: dict[str, tuple[str, ...]] = {
    "mean_temp_c": ("temp", "temperature", "temp_c"),
    "mean_psal": ("psal", "salinity", "sal"),
    "mean_doxy": ("doxy", "oxygen", "o2"),
    "mean_chla": ("chla", "chlorophyll", "chlor_a"),
    "mean_bbp700": ("bbp700", "bbp"),
}


def build_profile_catalog(
    prepared_df: pd.DataFrame,
    *,
    preprocessing_batch: Any | None = None,
) -> pd.DataFrame:
    if prepared_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    coverage_map: dict[str, float] = {}
    valid_levels_map: dict[str, int] = {}
    summary_columns = {
        summary_name: _resolve_summary_column(prepared_df.columns, aliases)
        for summary_name, aliases in OPTIONAL_PROFILE_SUMMARY_COLUMNS.items()
    }

    if preprocessing_batch is not None:
        for profile in preprocessing_batch.profiles:
            coverage_map[str(profile.profile_key)] = float(profile.coverage)
            valid_levels_map[str(profile.profile_key)] = int(profile.valid_level_count)

    if "profile_id" in prepared_df.columns and prepared_df["profile_id"].notna().any():
        groups = prepared_df.groupby("profile_id", sort=False, dropna=False)
    else:
        groups = [(None, prepared_df)]

    for index, (profile_id, group) in enumerate(groups):
        row0 = group.iloc[0]
        profile_key = _to_profile_key(profile_id, index)

        lat = float(row0["lat"]) if "lat" in group.columns and pd.notna(row0["lat"]) else np.nan
        lon = float(row0["lon"]) if "lon" in group.columns and pd.notna(row0["lon"]) else np.nan
        juld = float(row0["juld"]) if "juld" in group.columns and pd.notna(row0["juld"]) else np.nan
        depth_min = float(group["pres"].min()) if "pres" in group.columns and group["pres"].notna().any() else np.nan
        depth_max = float(group["pres"].max()) if "pres" in group.columns and group["pres"].notna().any() else np.nan

        rows.append(
            {
                "profile_id": profile_key,
                "row_count": int(len(group)),
                "lat": lat,
                "lon": lon,
                "juld": juld,
                "has_lat": bool(np.isfinite(lat)),
                "has_lon": bool(np.isfinite(lon)),
                "has_juld": bool(np.isfinite(juld)),
                "has_full_metadata": bool(np.isfinite(lat) and np.isfinite(lon) and np.isfinite(juld)),
                "depth_min_dbar": depth_min,
                "depth_max_dbar": depth_max,
                "depth_span_dbar": float(depth_max - depth_min) if np.isfinite(depth_min) and np.isfinite(depth_max) else np.nan,
                "coverage": coverage_map.get(profile_key, np.nan),
                "valid_level_count": valid_levels_map.get(profile_key, np.nan),
                "mean_temp_c": _safe_group_mean(group, summary_columns["mean_temp_c"]),
                "mean_psal": _safe_group_mean(group, summary_columns["mean_psal"]),
                "mean_doxy": _safe_group_mean(group, summary_columns["mean_doxy"]),
                "mean_chla": _safe_group_mean(group, summary_columns["mean_chla"]),
                "mean_bbp700": _safe_group_mean(group, summary_columns["mean_bbp700"]),
            }
        )

    catalog = pd.DataFrame(rows)
    if not catalog.empty:
        catalog["profile_label"] = catalog["profile_id"].astype(str)
    return catalog
```

Итогом подготовки является многослойное, но строго согласованное представление данных. На табличном уровне система получает канонические поля и проверенную физическую корректность значений. На профильном уровне она формирует единую глубинную сетку, маски валидности, градиенты, метапризнаки и показатели покрытия. На обзорном уровне она выпускает каталог профилей со summary-признаками и признаками полноты метаданных. Благодаря этому последующие алгоритмы не тратят вычислительную логику на разбор пользовательского файла, а получают уже унифицированный объект с предсказуемой структурой, в котором явно разделены исходные наблюдения, производные признаки и сводные характеристики. Именно это делает данные пригодными для устойчивого применения модулей восстановления пропусков, прогноза биогеохимических параметров и вертикальной аналитики в рамках единого вычислительного проекта.
"""


USED_FILES = [
    r"C:\Users\anchoys\Documents\diplom\universal_subchapter_prompt_rules.md",
    r"C:\Users\anchoys\Documents\diplom\app\services\input_files.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\profile_preprocessing.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\profile_catalog.py",
    r"C:\Users\anchoys\Documents\diplom\scripts\smoke_test_input_files.py",
    r"C:\Users\anchoys\Documents\diplom\legacy\diplom_report_current.md",
    r"C:\Users\anchoys\Documents\diplom\legacy\Черновик диплома Краюшкина.docx",
]


USED_LITERATURE = [
    "Внешние литературные источники в тексте подглавы не использовались; содержание опирается на локальные материалы проекта и фактическую реализацию подсистемы подготовки данных.",
]


MANUAL_ADD = [
    "Проверить сквозную нумерацию листингов, рисунка и таблицы внутри всей главы 3.",
    "Заполнить рисунок 3.2 архитектурной схемой конвейера подготовки данных.",
    "При необходимости сократить листинги под кафедральные ограничения по объему кодовых вставок, сохранив именно показанные ключевые фрагменты.",
]


def add_code_block(document: Document, code: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(code)
    font = run.font
    font.name = "Courier New"
    font.size = Pt(9)
    rfonts = run._element.rPr.rFonts
    rfonts.set(qn("w:ascii"), "Courier New")
    rfonts.set(qn("w:hAnsi"), "Courier New")
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Pt(0)


def add_text_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    if text.startswith("Листинг") or text.startswith("["):
        paragraph.paragraph_format.first_line_indent = Pt(0)
    else:
        paragraph.paragraph_format.first_line_indent = Pt(24)
    paragraph.add_run(text)


def iter_body_blocks(body: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    lines = body.splitlines()
    current_text: list[str] = []
    current_code: list[str] = []
    in_code = False

    for line in lines:
        if line.strip() == "```python":
            if current_text:
                blocks.append(("text", "\n".join(current_text).strip()))
                current_text = []
            in_code = True
            current_code = []
            continue
        if line.strip() == "```":
            blocks.append(("code", "\n".join(current_code).rstrip()))
            current_code = []
            in_code = False
            continue
        if in_code:
            current_code.append(line)
            continue
        if not line.strip():
            if current_text:
                blocks.append(("text", "\n".join(current_text).strip()))
                current_text = []
            continue
        current_text.append(line)

    if current_text:
        blocks.append(("text", "\n".join(current_text).strip()))
    return blocks


def build_docx(output_path: Path) -> None:
    document = Document()

    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("3.2 Реализация подготовки и унификации входных данных")
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)

    for block_type, block_value in iter_body_blocks(BODY):
        if block_value == "3.2 Реализация подготовки и унификации входных данных":
            continue
        if block_type == "code":
            add_code_block(document, block_value)
        else:
            add_text_paragraph(document, block_value)

    document.save(output_path)


def main() -> None:
    output_path = Path(r"C:\Users\anchoys\Documents\diplom\3.2_Реализация_подготовки_и_унификации_входных_данных.docx")
    build_docx(output_path)
    reopened = Document(output_path)
    print(f"saved={output_path}")
    print(f"paragraphs={len(reopened.paragraphs)}")


if __name__ == "__main__":
    main()
