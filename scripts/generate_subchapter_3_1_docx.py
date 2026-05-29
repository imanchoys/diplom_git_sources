from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


PLAN = [
    "Назначение вычислительного ядра и две модельные ветви, которые оно поддерживает.",
    "Сквозной поток данных от профильных измерений к прогнозам и аналитическим summary.",
    "Унифицированное профильное представление как общий контракт между preprocessing, gap-filling и BGC-прогнозом.",
    "Архитектурная роль ветви восстановления пропусков, включая выбор между PCHIP и Improved BLOCK Net.",
    "Архитектурная роль ветви прогноза DOXY, CHLA и BBP700 по core-профилю и метапризнакам.",
    "Общие вспомогательные вычисления: глубинная сетка, маски валидности, вертикальные градиенты, метапризнаки, каталог профилей и вертикальная аналитика.",
    "Итоговая логика взаимодействия компонентов вычислительного ядра.",
]


BODY = """3.1 Архитектура вычислительного ядра системы

Вычислительное ядро системы решает две связанные задачи. Первая ветвь восстанавливает пропуски в профилях температуры и солености. Вторая по тому же core-профилю строит прогноз растворенного кислорода, хлорофилла a и коэффициента обратного рассеяния на длине волны 700 нм. Обе ветви работают не с произвольной таблицей исходных измерений, а с согласованным профильным представлением, в котором вертикальная координата, физические каналы, маски валидности и производные признаки приведены к общей форме. Поэтому архитектуру ядра удобнее описывать как вычислительный pipeline, где меняется целевая модель, но не логика подготовки и согласования данных.

Исходной единицей обработки служит один профиль. На табличном входе строки сначала группируются по `profile_id`, а если идентификатор отсутствует, весь набор трактуется как один профиль. Для каждой группы ядро принимает одномерные последовательности `pres`, `temp` и `psal`, при наличии дополняет их координатами `lat`, `lon` и временем `juld`, а затем переводит столбцовую форму в сеточное представление фиксированной длины. После этого профиль может быть направлен в ветвь восстановления пропусков, в ветвь BGC-прогноза или сразу в слой вертикальной аналитики. В пакетном режиме поверх той же структуры строятся карта BGC-предсказаний по профилям, сводная таблица восстановления и каталог профилей, где на каждый профиль приходится одна строка с описанием глубинного диапазона, покрытия и средних значений переменных. Общая схема такого перехода от измерений к предсказаниям должна быть вынесена на рисунок 3.1.

[Рисунок 3.1 - Схема вычислительного ядра: переход от профильных измерений к preprocessing, восстановлению пропусков, BGC-прогнозу и вертикальной аналитике]

Общий контракт между ветвями задается на этапе научной предобработки. Здесь ядро не просто выравнивает профиль по глубине, а материализует набор структур, которые затем переиспользуются во всех дальнейших вычислениях. Сначала выбирается единая глубинная сетка. Если в артефактах восстановления или BGC-модели уже сохранен массив глубин, используется именно он; в противном случае берется резервная сетка от `0` до `2000` дбар с шагом `10` дбар. Затем температура и соленость независимо ресэмплируются на эту сетку, а пересечение допустимых интервалов формирует маску поддержанных уровней. На выходе получается объект профиля, в котором `grid` задает вертикальную геометрию, `x_raw` хранит двухканальный профиль размера `[G, 2]`, `valid_mask` отмечает пригодные к расчету уровни тем же размером `[G, 2]`, `gradients` хранит вертикальные производные температуры и солености, а `meta_features` кодирует пространственно-временной контекст профиля. Формирование этого контракта показано в листинге 3.1.

Листинг 3.1 - Формирование унифицированного профильного контракта
```python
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
    lat_value = _maybe_scalar(lat)
    lon_value = _maybe_scalar(lon)
    juld_value = _maybe_scalar(juld)
    profile_datetime = support.juld_to_datetime(juld_value, REFERENCE_DATE)
    meta_frame = pd.DataFrame(
        [{"lat": lat_value, "lon": lon_value, "juld": juld_value, "profile_datetime": profile_datetime}]
    )
    meta_features = support.build_meta_features(meta_frame)[0].astype(np.float32)
    valid_level_count = int(valid_levels.sum())
    coverage = float(valid_level_count / len(target_grid)) if len(target_grid) > 0 else 0.0

    return ScientificProfilePreprocessingResult(
        profile_key=str(profile_key),
        grid=target_grid.astype(np.float32),
        x_raw=x_raw,
        valid_mask=valid_mask,
        gradients=gradients,
        meta_features=meta_features,
        coverage=coverage,
        valid_level_count=valid_level_count,
        source_row_count=int(len(pres_arr)),
        lat=lat_value,
        lon=lon_value,
        juld=juld_value,
        profile_datetime=profile_datetime,
    )
```

Этот контракт важен в двух смыслах. Во-первых, он делает обе модельные ветви независимыми от исходной дискретизации профиля. Во-вторых, он задает точный набор массивов, из которых строятся входные тензоры и аналитические таблицы. В пакетном режиме тот же этап выпускает `ScientificPreprocessingBatchResult`, а поверх него строится каталог профилей. Каталог нужен не для интерфейса, а для численной организации партии профилей: в нем по каждой группе сохраняются `row_count`, `depth_span_dbar`, `coverage`, `valid_level_count`, признаки полноты метаданных и усредненные значения доступных физических и биогеохимических переменных. Эти сведения помогают согласовать табличный уровень обработки с сеточным и служат общим табличным слоем ядра. При этом ветви восстановления и BGC-прогноза не обязаны получать готовый объект предобработки как аргумент функции. Для runtime-инференса достаточно, чтобы они заново воспроизвели ту же схему `grid -> x_raw -> valid_mask -> производные признаки` по тем же правилам.

[Таблица 3.1 - Унифицированные структуры данных вычислительного ядра и их роль на этапах обработки]

Ветвь восстановления пропусков использует тот же профильный контракт, но дополняет его картой отсутствующих значений. После повторного ресэмплинга на общую сетку формируется `x_phys` размера `[G, 2]`, затем строится `missing_mask` размера `[G, 2]`. Она не копирует исходные `NaN` механически: одиночный пропуск привязывается к ближайшему узлу сетки, а непрерывный разрыв превращается в целый интервал узлов между верхней и нижней границами отсутствующего участка. Дальше профиль стандартизуется, и для модели создается `x_z` размера `[1, G, 2]`, в котором неопределенные значения уже заменены нулями. На этой базе runtime-детектор вычисляет `combined_missing`, длину доминирующего gap-участка, число его узлов и долю глубин, где одновременно отсутствуют оба канала. Если выраженного блока нет, ядро ограничивается гладкой интерполяцией `PCHIP`. Если обнаружен протяженный совместный разрыв, запускается `Improved BLOCK Net`, которая корректирует базовый интерполяционный профиль, а не предсказывает его с нуля. Логика подготовки входа и выбора метода показана в листинге 3.2.

Листинг 3.2 - Подготовка данных для ветви восстановления и hybrid-выбор метода
```python
def _prepare_profile_arrays(pres: Any, temp: Any, psal: Any, artifacts: ImputationArtifacts):
    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    temp_grid, temp_range = _resample_profile_1d(pres_arr, temp_arr, artifacts.grid, "temp")
    psal_grid, psal_range = _resample_profile_1d(pres_arr, psal_arr, artifacts.grid, "psal")
    valid_range_mask = temp_range & psal_range
    x_phys = np.stack([temp_grid, psal_grid], axis=-1).astype(np.float32)
    valid_mask = np.repeat(valid_range_mask[:, None], 2, axis=1).astype(bool)
    x_z = np.nan_to_num(
        _standardize_with_mask(x_phys[None, ...], artifacts.mu, artifacts.sigma),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    temp_missing_grid = _build_missing_grid_mask(pres_arr, temp_arr, artifacts.grid, valid_range_mask)
    psal_missing_grid = _build_missing_grid_mask(pres_arr, psal_arr, artifacts.grid, valid_range_mask)
    missing_mask = np.stack([temp_missing_grid, psal_missing_grid], axis=-1).astype(bool)
    missing_mask &= valid_mask

    return {"x_phys": x_phys, "x_z": x_z, "valid_mask": valid_mask, "missing_mask": missing_mask}


def impute_profile_hybrid(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    pattern_info = detect_missingness_pattern(pres, temp, psal, artifacts=bundle)

    if pattern_info["pattern"] == "block":
        out = impute_profile_with_block_model(pres, temp, psal, artifacts=bundle)
        selected_method = "improved_block_net"
    else:
        out = impute_profile_with_pchip(pres, temp, psal, artifacts=bundle)
        selected_method = "pchip"

    out["detected_pattern"] = pattern_info["pattern"]
    out["selected_method"] = selected_method
    return out
```

Внутри блочной ветви общий контракт расширяется до наиболее насыщенного тензорного представления во всем ядре. К двум стандартизованным каналам температуры и солености добавляются два канала baseline-восстановления, два канала маски наблюденных уровней, канал нормированной глубины, индикатор нахождения внутри gap-области, расстояния до верхней и нижней границы, относительная позиция внутри разрыва, верхние и нижние опорные значения, а также линейный мост между границами. В сумме получается входной тензор `[1, G, 17]`. Выход ветви всегда остается табличным: она возвращает DataFrame с полями `pres`, `temp_input`, `psal_input`, `temp_imputed`, `psal_imputed`, бинарными индикаторами пропусков, полем `core_valid` и признаками выбранного метода. За счет этого результат восстановления сразу совместим с batch-summary и последующей вертикальной аналитикой.

Ветвь прогноза биогеохимических параметров использует тот же профильный фундамент, но собирает из него другую форму признаков. После приведения `temp` и `psal` к общей сетке ядро требует не менее `24` валидных уровней и строит `x_raw` размера `[G, 2]`, массив вертикальных градиентов `x_grad` того же размера, двухканальную `valid_mask` и канал глубины. Эти компоненты после стандартизации объединяются в профильный тензор `x_net` размера `[1, G, 7]`: два канала температуры и солености, два канала их градиентов, два канала валидности и один канал нормированной глубины. Параллельно из `lat`, `lon` и `juld` строится вектор `meta_z` размера `[1, 5]`, включающий нормированную широту, синус и косинус долготы, а также синус и косинус сезонной фазы. Модель получает два входа, `profile_input` и `meta_input`, а на выходе возвращает три профиля: `pred_doxy`, `pred_chla` и `pred_bbp700`. Формирование этих входов и выпуск прогноза показаны в листинге 3.3.

Листинг 3.3 - Формирование профильного и мета-входа для BGC-прогноза
```python
def _preprocess_core_profile_for_model(
    pres: np.ndarray,
    temp: np.ndarray,
    psal: np.ndarray,
    lat: float,
    lon: float,
    juld: float,
    artifacts: BGCInferenceArtifacts,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    temp_g, temp_range = support.resample_profile_1d(
        pres, temp, artifacts.grid, "temp", artifacts.value_bounds, min_points=6
    )
    psal_g, psal_range = support.resample_profile_1d(
        pres, psal, artifacts.grid, "psal", artifacts.value_bounds, min_points=6
    )
    core_valid = temp_range & psal_range & np.isfinite(temp_g) & np.isfinite(psal_g)

    x_raw = np.stack([temp_g, psal_g], axis=-1).astype(np.float32)
    x_grad = np.stack(
        [
            _compute_vertical_gradient(temp_g, artifacts.grid, core_valid),
            _compute_vertical_gradient(psal_g, artifacts.grid, core_valid),
        ],
        axis=-1,
    ).astype(np.float32)
    valid_mask = np.repeat(core_valid[:, None], 2, axis=1).astype(np.float32)

    x_z = support.standardize_tensor(x_raw[None, ...], artifacts.core_mu, artifacts.core_sigma)
    x_grad_z = support.standardize_tensor(x_grad[None, ...], artifacts.grad_mu, artifacts.grad_sigma)
    depth = np.broadcast_to((artifacts.grid / artifacts.grid.max())[None, :, None], (1, len(artifacts.grid), 1))
    x_net = np.concatenate([x_z, x_grad_z, valid_mask[None, ...], depth], axis=-1).astype(np.float32)
    dt = support.juld_to_datetime(juld, REFERENCE_DATE)
    doy = float(dt.dayofyear) if pd.notna(dt) else 182.0
    lon_rad = np.deg2rad(lon if np.isfinite(lon) else 0.0)
    doy_angle = 2.0 * np.pi * (doy / 366.0)
    meta = np.array(
        [[
            (lat if np.isfinite(lat) else 0.0) / 90.0,
            np.sin(lon_rad),
            np.cos(lon_rad),
            np.sin(doy_angle),
            np.cos(doy_angle),
        ]],
        dtype=np.float32,
    )
    meta_z = ((meta - artifacts.meta_mu) / artifacts.meta_sigma).astype(np.float32)
    return x_net, meta_z, core_valid.astype(bool), x_raw


def predict_bgc_for_profile(...):
    x_net, meta_z, core_valid, x_raw = _preprocess_core_profile_for_model(...)
    pred_z = bundle.model.predict({"profile_input": x_net, "meta_input": meta_z}, verbose=0)
    pred_tf = _destandardize_tensor(pred_z, bundle.target_mu, bundle.target_sigma)
    pred_raw = support.inverse_transform_targets(pred_tf, list(bundle.target_params), bundle.target_transforms)
    pred = _postprocess_bgc_predictions(pred_raw, baseline_raw, bbp700_blend_alpha=bundle.bbp700_blend_alpha)[0]

    out = pd.DataFrame(
        {
            "pres": bundle.grid.astype(np.float32),
            "temp_input": x_raw[:, 0].astype(np.float32),
            "psal_input": x_raw[:, 1].astype(np.float32),
            "core_valid": core_valid.astype(int),
            "pred_doxy": pred[:, 0].astype(np.float32),
            "pred_chla": pred[:, 1].astype(np.float32),
            "pred_bbp700": pred[:, 2].astype(np.float32),
        }
    )
    return out
```

Архитектурно важно, что BGC-ветвь не разрывает связь с общим ядром. Она использует ту же сетку глубин, те же правила ресэмплинга и ту же логику вычисления вертикальных градиентов, что и preprocessing. Даже ее постобработка устроена как продолжение общего контракта: прогноз после обратного преобразования остается привязанным к `grid`, получает бинарное поле `core_valid` и возвращается в таблице, которая по структуре согласована с выходами восстановления. Для пакетной обработки строится отображение `dict[str, pd.DataFrame | None]`, где ключом служит профиль, а значением — таблица предсказаний на общей сетке. Отдельный batch-summary затем агрегирует эту карту до средних и экстремальных значений `DOXY`, `CHLA` и `BBP700` по профилям.

Общие вспомогательные вычисления образуют отдельный слой ядра и связывают обе ветви в единую аналитическую систему. К ним относятся: выбор и кэширование глубинной сетки, физическая фильтрация уровней, маски валидности, вертикальные градиенты, пространственно-временные метапризнаки и построение сводных таблиц по профилям. На этом же уровне работает вертикальная аналитика. Она получает объект предобработанного профиля и, при наличии, таблицу BGC-предсказаний, после чего извлекает глубины пиковых градиентов температуры и солености, положение минимума кислорода, глубину максимума хлорофилла, диапазон валидных глубин и интегральную оценку качества вертикальной структуры. Если карта BGC-предсказаний еще не была рассчитана заранее, аналитический слой может вызвать BGC-ветвь на лету. Этот момент особенно важен, потому что здесь впервые сходятся физическая и биогеохимическая ветви в одной процедуре summary. Соответствующая связка показана в листинге 3.4.

Листинг 3.4 - Сведение preprocessing, BGC-прогноза и вертикальной аналитики
```python
def summarize_vertical_structure_batch(
    frame: pd.DataFrame,
    *,
    predictions_by_profile: dict[str, pd.DataFrame | None] | None = None,
) -> pd.DataFrame:
    preprocessing_batch = preprocess_scientific_dataframe(frame)
    profile_frames: dict[str, pd.DataFrame] = {}
    for profile_id, group in frame.groupby("profile_id", sort=False, dropna=False):
        key = str(profile_id) if pd.notna(profile_id) else "profile_000"
        profile_frames[key] = group.copy()
    rows: list[dict[str, Any]] = []

    for profile in preprocessing_batch.profiles:
        group = profile_frames.get(profile.profile_key)
        bgc_predictions = predictions_by_profile.get(profile.profile_key) if predictions_by_profile is not None else None
        if group is not None and predictions_by_profile is None:
            ordered = group.sort_values("pres", kind="stable")
            row0 = ordered.iloc[0]
            bgc_predictions = predict_bgc_for_profile(
                pres=ordered["pres"].to_numpy(dtype=float),
                temp=ordered["temp"].to_numpy(dtype=float),
                psal=ordered["psal"].to_numpy(dtype=float),
                lat=row0["lat"] if "lat" in ordered.columns else np.nan,
                lon=row0["lon"] if "lon" in ordered.columns else np.nan,
                juld=row0["juld"] if "juld" in ordered.columns else np.nan,
                profile_id=profile.profile_key,
            )
        rows.append(summarize_vertical_structure_profile(profile, bgc_predictions=bgc_predictions).summary)

    return pd.DataFrame(rows)
```

Итоговая логика взаимодействия компонентов выглядит так. На вход ядро получает профильные измерения в табличной форме. Затем preprocessing переводит их в единый сеточный контракт и одновременно выпускает batch-summary для партии профилей. После этого gap-filling-ветвь при необходимости восстанавливает отсутствующие значения в `TEMP` и `PSAL`, а BGC-ветвь строит синтетические профили `DOXY`, `CHLA` и `BBP700` по уже согласованному core-профилю. Наконец, вертикальная аналитика работает поверх тех же массивов и таблиц, извлекая из них физически интерпретируемые характеристики структуры профиля. Ядро не сводится к простому набору функций. Его целостность обеспечивается общими представлениями данных: сеткой `grid`, двухканальным физическим профилем, масками валидности и пропусков, градиентами, метапризнаками и согласованными табличными выходами. Именно эта общая форма данных связывает preprocessing, gap-filling, BGC-прогноз и вертикальную аналитику в один воспроизводимый вычислительный контур.
"""


USED_FILES = [
    r"C:\Users\anchoys\Documents\diplom\universal_subchapter_prompt_rules.md",
    r"C:\Users\anchoys\Documents\diplom\app\services\__init__.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\profile_preprocessing.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\imputation.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\bgc_inference.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\bgc_batch.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\profile_structure.py",
    r"C:\Users\anchoys\Documents\diplom\app\services\profile_catalog.py",
    r"C:\Users\anchoys\Documents\diplom\legacy\bgc_support.py",
    r"C:\Users\anchoys\Documents\diplom\legacy\main_extracted.txt",
    r"C:\Users\anchoys\Documents\diplom\legacy\bgc_argo_prediction_extracted.txt",
    r"C:\Users\anchoys\Documents\diplom\legacy\diplom_report_current.md",
    r"C:\Users\anchoys\Documents\diplom\legacy\Черновик диплома Краюшкина.docx",
    r"C:\Users\anchoys\Documents\diplom\working_literature_collection.md",
    r"C:\Users\anchoys\Documents\diplom\artifacts\models\imputation\manifest.json",
    r"C:\Users\anchoys\Documents\diplom\artifacts\models\imputation\comparison_df.csv",
    r"C:\Users\anchoys\Documents\diplom\artifacts\models\imputation\hybrid_strategy_df.csv",
    r"C:\Users\anchoys\Documents\diplom\legacy\bgc_artifacts\bgc_results.json",
]


USED_LITERATURE = [
    "Pietropolli G., Manzoni L., Cossarini G. PPCon 1.0: Biogeochemical-Argo profile prediction with 1D convolutional networks. Geoscientific Model Development. 2024. Vol. 17. P. 7347-7364. DOI: https://doi.org/10.5194/gmd-17-7347-2024.",
]


MANUAL_ADD = [
    "Подготовить рисунок 3.1 со схемой потока данных и явным показом двух модельных ветвей.",
    "Заполнить таблицу 3.1 кратким описанием структур `grid`, `x_raw`, `valid_mask`, `missing_mask`, `gradients`, `meta_features`, batch-summary и BGC-таблицы предсказаний.",
    "Проверить сквозную нумерацию листингов 3.1-3.4, рисунка 3.1 и таблицы 3.1 внутри всей главы 3.",
]


def _set_run_font(run, name: str, size_pt: float, *, bold: bool = False) -> None:
    run.bold = bold
    run.font.name = name
    run.font.size = Pt(size_pt)
    rfonts = run._element.rPr.rFonts
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)


def add_code_block(document: Document, code: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(code)
    _set_run_font(run, "Courier New", 9)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Pt(0)


def add_text_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    if text.startswith("Листинг") or text.startswith("["):
        paragraph.paragraph_format.first_line_indent = Pt(0)
    else:
        paragraph.paragraph_format.first_line_indent = Pt(24)
    run = paragraph.add_run(text)
    _set_run_font(run, "Times New Roman", 12)


def add_bullet_list(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        run = paragraph.add_run(item)
        _set_run_font(run, "Times New Roman", 12)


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


def add_section_heading(document: Document, heading: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(3)
    run = paragraph.add_run(heading)
    _set_run_font(run, "Times New Roman", 12, bold=True)


def build_docx(output_path: Path) -> None:
    document = Document()

    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("3.1 Архитектура вычислительного ядра системы")
    _set_run_font(run, "Times New Roman", 14, bold=True)

    add_section_heading(document, "A. Краткий план подглавы")
    add_bullet_list(document, PLAN)

    add_section_heading(document, "B. Готовый текст подглавы")
    for block_type, block_value in iter_body_blocks(BODY):
        if block_value == "3.1 Архитектура вычислительного ядра системы":
            continue
        if block_type == "code":
            add_code_block(document, block_value)
        else:
            add_text_paragraph(document, block_value)

    add_section_heading(document, "C. Список реально использованных файлов")
    add_bullet_list(document, USED_FILES)

    add_section_heading(document, "D. Список реально использованных литературных источников")
    add_bullet_list(document, USED_LITERATURE)

    add_section_heading(document, "E. Что еще стоит добавить вручную")
    add_bullet_list(document, MANUAL_ADD)

    document.save(output_path)


def main() -> None:
    output_path = Path(r"C:\Users\anchoys\Documents\diplom\3.1_Архитектура_вычислительного_ядра_системы.docx")
    build_docx(output_path)
    reopened = Document(output_path)
    print(f"saved={output_path}")
    print(f"paragraphs={len(reopened.paragraphs)}")


if __name__ == "__main__":
    main()
