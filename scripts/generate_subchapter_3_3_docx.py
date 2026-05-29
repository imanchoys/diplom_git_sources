from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


PLAN = [
    "Архитектурная роль модуля восстановления и состав runtime-артефактов, с которыми он запускается.",
    "Подготовка профиля к восстановлению: ресэмплинг, диапазоны значений, стандартизация и построение маски пропусков.",
    "Распознавание характера пропусков и критерии перехода к блочному сценарию.",
    "Базовый интерполяционный контур, формирование многоканального входа для нейросетевой ветви и логика hybrid-выбора.",
    "Построение аналитического summary и поуровневой диагностики надежности после восстановления.",
]


BODY = """3.3 Реализация модуля восстановления пропусков

Модуль восстановления пропусков реализован как специализированный сервис, который принимает один профиль температуры и солености, строит на общей глубинной сетке карту отсутствующих значений, выбирает подходящую ветвь восстановления и затем возвращает как восстановленный профиль, так и аналитическую диагностику его надежности. Важная особенность реализации состоит в том, что runtime-модуль опирается не на произвольный набор моделей, а на заранее экспортированный пакет артефактов, включающий манифест, параметры предобработки, обученные модели и таблицы сравнительных результатов. Благодаря этому вычислительный контур воспроизводится независимо от исследовательской среды: сервис при запуске извлекает сетку глубин, средние значения и стандартные отклонения каналов, коэффициенты масштабирования остатка для блочной модели и файлы сохраненных сетей. При этом в рабочем контуре реально используются базовая интерполяция `PCHIP` и совместная модель `Improved BLOCK Net`, а модели `Residual CNN` и `Separate 1D U-Net` сохраняются в экспортированном наборе как экспериментальные ориентиры, на которых была выбрана итоговая hybrid-стратегия.

Подготовка профиля к восстановлению начинается с приведения входных последовательностей давления, температуры и солености к одномерным вещественным массивам и проверки равенства их длины. Затем оба физических канала независимо ресэмплируются на общую сетку из `201` уровня от `0` до `2000` дбар с шагом `10` дбар. Для температуры допустимым считается диапазон от `-2,5` до `40` градусов, для солености — от `2` до `42`. Если после отбрасывания нечисловых или нефизичных значений остается менее шести точек, профиль по этому каналу считается недостаточно поддержанным и на сетке возвращается пустой результат. При наличии достаточного числа точек уровни сортируются, дубликаты давления усредняются, а интерполяция выполняется через `PCHIP` с линейным резервом на случай численного сбоя. Далее модуль строит две ключевые структуры: `valid_mask`, отмечающую уровни, где оба канала находятся внутри поддержанного диапазона, и `missing_mask`, которая не просто копирует исходные `NaN`, а проектирует их на узлы общей сетки. Если пропуск соответствует одной исходной точке, он привязывается к ближайшему узлу сетки; если пропущен непрерывный отрезок, маскируется весь интервал между его верхней и нижней границами. После этого физический профиль стандартизуется с использованием сохраненных массивов `mu` и `sigma`, а все `NaN` в стандартизованном тензоре заменяются нулями, чтобы вход имел фиксированную форму. Соответствующий фрагмент подготовки профиля приведен в листинге 3.13.

Листинг 3.13 - Подготовка профиля, построение missing-mask и стандартизованного входа
```python
def _resample_profile_1d(pres, vals, grid, value_name="temp"):
    pres = np.asarray(pres, dtype=float)
    vals = np.asarray(vals, dtype=float)

    mask = np.isfinite(pres) & np.isfinite(vals)
    pres = pres[mask]
    vals = vals[mask]

    if len(pres) < 6:
        return np.full_like(grid, np.nan, dtype=float), np.zeros_like(grid, dtype=bool)

    lo, hi = VALUE_BOUNDS[value_name]
    phys = (vals >= lo) & (vals <= hi)
    pres = pres[phys]
    vals = vals[phys]

    if len(pres) < 6:
        return np.full_like(grid, np.nan, dtype=float), np.zeros_like(grid, dtype=bool)

    order = np.argsort(pres)
    pres = pres[order]
    vals = vals[order]

    uniq_pres, inv = np.unique(pres, return_inverse=True)
    if len(uniq_pres) != len(pres):
        sums = np.zeros(len(uniq_pres), dtype=float)
        counts = np.zeros(len(uniq_pres), dtype=int)
        for i, j in enumerate(inv):
            sums[j] += vals[i]
            counts[j] += 1
        pres = uniq_pres
        vals = sums / np.maximum(counts, 1)

    mask_inrange = (grid >= pres.min()) & (grid <= pres.max())
    try:
        out = PchipInterpolator(pres, vals, extrapolate=False)(grid)
    except Exception:
        out = interp1d(pres, vals, kind="linear", bounds_error=False, fill_value=np.nan)(grid)
    return out.astype(float), mask_inrange


def _build_missing_grid_mask(
    pres: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    valid_range_mask: np.ndarray,
) -> np.ndarray:
    channel_mask = np.zeros(len(grid), dtype=bool)
    raw_mask = np.isfinite(pres) & ~np.isfinite(values)
    if not raw_mask.any():
        return channel_mask

    valid_indices = np.where(raw_mask)[0]
    for chunk in _group_contiguous(valid_indices):
        chunk_pres = pres[chunk]
        chunk_pres = chunk_pres[np.isfinite(chunk_pres)]
        if chunk_pres.size == 0:
            continue
        low = float(np.nanmin(chunk_pres))
        high = float(np.nanmax(chunk_pres))
        if chunk_pres.size == 1 or np.isclose(low, high):
            idx = int(np.argmin(np.abs(grid - low)))
            channel_mask[idx] = True
        else:
            channel_mask |= (grid >= low) & (grid <= high)
    return channel_mask & valid_range_mask


def _prepare_profile_arrays(pres: Any, temp: Any, psal: Any, artifacts: ImputationArtifacts):
    pres_arr = _to_float_array(pres, name="pres")
    temp_arr = _to_float_array(temp, name="temp")
    psal_arr = _to_float_array(psal, name="psal")
    if not (len(pres_arr) == len(temp_arr) == len(psal_arr)):
        raise ValueError("`pres`, `temp` and `psal` must have equal lengths.")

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

    return {
        "x_phys": x_phys,
        "x_z": x_z,
        "valid_mask": valid_mask,
        "missing_mask": missing_mask,
    }
```

На следующем этапе модуль определяет не просто наличие пропусков, а их геометрию на общей сетке. Для этого пропуски температуры и солености объединяются в общую маску `combined_missing`, после чего система выделяет непрерывные сегменты, рассчитывает число таких сегментов, протяженность доминирующего gap-участка, число узлов в нем и долю уровней, на которых одновременно отсутствуют оба канала. Профиль относится к сценарию `block` только при одновременном выполнении трех условий: ведущий разрыв имеет протяженность не менее `150` дбар, содержит не менее `8` узлов и не менее `60 %` пропущенных уровней приходятся на совместное выпадение температуры и солености. Если эти критерии не выполнены, сценарий классифицируется как `mcar`, а при полном отсутствии пропусков возвращается `none`. Именно этот рантайм-детектор задает главный разворот вычислительной логики, поскольку от него зависит, будет ли модуль ограничиваться локальной интерполяцией или подключит нейросетевую ветвь для восстановления длинного разрыва. Определение типа пропусков показано в листинге 3.14.

Листинг 3.14 - Определение типа пропусков на общей сетке
```python
def detect_missingness_pattern(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
    block_min_span_meters: float = BLOCK_MIN_SPAN_METERS,
    block_min_points: int = BLOCK_MIN_POINTS,
) -> dict[str, Any]:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    missing_mask = prepared["missing_mask"]
    combined_missing = np.max(missing_mask, axis=-1).astype(bool)
    combined_idx = np.where(combined_missing)[0]

    temp_missing_count = int(missing_mask[:, 0].sum())
    psal_missing_count = int(missing_mask[:, 1].sum())
    total_missing_count = int(combined_missing.sum())

    if total_missing_count == 0:
        pattern = "none"
        dominant_span = 0.0
        contiguous_segments = 0
        dominant_points = 0
        overlap_ratio = 0.0
    else:
        chunks = _group_contiguous(combined_idx)
        contiguous_segments = len(chunks)
        spans = [
            float(bundle.grid[chunk[-1]] - bundle.grid[chunk[0]]) if chunk.size > 1 else 0.0
            for chunk in chunks
        ]
        sizes = [int(chunk.size) for chunk in chunks]
        dominant_idx = int(np.argmax(spans if spans else [0.0]))
        dominant_span = spans[dominant_idx] if spans else 0.0
        dominant_points = sizes[dominant_idx] if sizes else 0
        both_missing = int(np.sum(missing_mask[:, 0] & missing_mask[:, 1]))
        overlap_ratio = float(both_missing / total_missing_count) if total_missing_count else 0.0

        if (
            dominant_span >= block_min_span_meters
            and dominant_points >= block_min_points
            and overlap_ratio >= 0.6
        ):
            pattern = "block"
        else:
            pattern = "mcar"

    return {
        "pattern": pattern,
        "missing_mask": missing_mask.copy(),
        "temp_missing_count": temp_missing_count,
        "psal_missing_count": psal_missing_count,
        "total_missing_count": total_missing_count,
        "dominant_span_meters": float(dominant_span),
        "dominant_points": int(dominant_points),
        "contiguous_segments": int(contiguous_segments),
        "overlap_ratio": float(overlap_ratio),
        "valid_level_count": int(prepared["valid_mask"][:, 0].sum()),
    }
```

[Рисунок 3.3 - Логика выбора ветви восстановления в зависимости от геометрии пропусков]

Базовый интерполяционный контур используется во всех сценариях как минимум один раз. Во-первых, именно он формирует самостоятельный выход для локальных и разреженных пропусков. Во-вторых, он служит baseline для нейросетевой коррекции в блочном сценарии. Контур работает так: на стандартизованном профиле значения в пропущенных точках зануляются, затем строится `obs_mask`, которая отмечает уровни, реально поддержанные наблюдениями, а после этого для каждого канала независимо вычисляется сглаженный `PCHIP`-профиль по наблюдаемым узлам сетки. Если интерполятор оставляет `NaN` на краях, ведущие и хвостовые участки заполняются ближайшими рассчитанными значениями, чтобы baseline оставался непрерывным внутри области допустимого профиля. Далее стандартизованный baseline переводится обратно в физические единицы и собирается в выходную таблицу вместе с входным профилем, масками пропусков и полем `core_valid`. Такая реализация важна потому, что она уже сама по себе дает законченный результат для сценария `mcar`, а для блочного сценария создает физически разумную опору, к которой будет добавляться нейросетевой остаток. Базовый интерполяционный контур показан в листинге 3.15.

Листинг 3.15 - Базовый интерполяционный контур PCHIP
```python
def _baseline_pchip_fill(x_in: np.ndarray, obs_mask: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x_out = x_in.copy()
    n_samples, _, n_channels = x_in.shape
    for n in range(n_samples):
        for c in range(n_channels):
            y = x_in[n, :, c].astype(float)
            m = obs_mask[n, :, c].astype(bool)
            if m.sum() < 2:
                continue
            xp = grid[m]
            fp = y[m]
            try:
                pred = PchipInterpolator(xp, fp, extrapolate=False)(grid)
            except Exception:
                pred = interp1d(xp, fp, kind="linear", bounds_error=False, fill_value=np.nan)(grid)
            if np.isnan(pred).any():
                valid = np.isfinite(pred)
                if valid.any():
                    first = np.argmax(valid)
                    last = len(valid) - 1 - np.argmax(valid[::-1])
                    pred[:first] = pred[first]
                    pred[last + 1:] = pred[last]
            x_out[n, :, c] = pred
    return x_out


def _build_residual_inputs(x: np.ndarray, missing_mask: np.ndarray, valid_mask: np.ndarray, grid: np.ndarray, fill_value=0.0):
    x_masked = x.copy()
    x_masked[missing_mask] = fill_value
    obs_mask = (valid_mask & (~missing_mask)).astype(np.float32)
    x_base = _baseline_pchip_fill(x_masked, obs_mask, grid)
    depth = (grid / grid.max()).astype(np.float32)
    depth_chan = np.broadcast_to(depth[None, :, None], (x.shape[0], len(grid), 1))
    x_net = np.concatenate([x_masked, x_base, obs_mask, depth_chan], axis=-1).astype(np.float32)
    return x_masked.astype(np.float32), x_base.astype(np.float32), obs_mask, depth_chan.astype(np.float32), x_net


def impute_profile_with_pchip(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    x_z = prepared["x_z"]
    valid_mask = prepared["valid_mask"][None, ...]
    missing_mask = prepared["missing_mask"][None, ...]
    display_input = prepared["x_phys"].copy()
    display_input[~prepared["valid_mask"]] = np.nan
    display_input[prepared["missing_mask"]] = np.nan

    x_masked_z, x_base_z, _, _, _ = _build_residual_inputs(x_z, missing_mask, valid_mask, bundle.grid)
    x_base_phys = _destandardize(x_base_z, bundle.mu, bundle.sigma)[0]
    x_base_phys[~prepared["valid_mask"]] = np.nan

    out = pd.DataFrame(
        {
            "pres": bundle.grid.astype(np.float32),
            "temp_input": display_input[:, 0].astype(np.float32),
            "psal_input": display_input[:, 1].astype(np.float32),
            "temp_imputed": x_base_phys[:, 0].astype(np.float32),
            "psal_imputed": x_base_phys[:, 1].astype(np.float32),
            "temp_missing": prepared["missing_mask"][:, 0].astype(int),
            "psal_missing": prepared["missing_mask"][:, 1].astype(int),
            "core_valid": prepared["valid_mask"][:, 0].astype(int),
            "method": "pchip",
        }
    )
    return out
```

Для длинных совместных разрывов этого базового решения недостаточно, поэтому модуль строит расширенное входное представление для `Improved BLOCK Net`. Архитектурно эта модель представляет собой совместный `1D U-Net` с остаточными блоками, тремя уровнями энкодера-декодера, базовой шириной `32` фильтра и дилатированными блоками в bottleneck-части. Однако ключевая практическая часть модуля находится не в самой архитектуре, а в том, как формируется ее вход. К двум исходным стандартизованным каналам температуры и солености добавляются два канала baseline-восстановления, два канала маски наблюдаемых значений, один канал нормированной глубины, один индикатор нахождения внутри gap-области, два канала расстояния до верхней и нижней границы разрыва, один канал относительной позиции внутри gap-интервала, два канала верхних опорных значений, два канала нижних опорных значений и два канала линейного моста между границами разрыва. В сумме формируется тензор из `17` каналов на `201` глубинный уровень. После вызова модели сервис не использует ее предсказание как абсолютный профиль: нейросеть возвращает остаток к baseline, который затем масштабируется сохраненными коэффициентами `1,05` для температуры и `0,85` для солености и прибавляется к базовому решению. Благодаря этому модель корректирует прежде всего форму перехода внутри разрыва, а не пытается заново восстановить весь профиль. Формирование входов для нейросетевой ветви показано в листинге 3.16.

Листинг 3.16 - Формирование многоканального входа для `Improved BLOCK Net`
```python
def _compute_block_boundary_features(x_masked: np.ndarray, missing_mask: np.ndarray, obs_mask: np.ndarray):
    n_samples, grid_len, channels = x_masked.shape
    top_anchor = np.zeros_like(x_masked, dtype=np.float32)
    bottom_anchor = np.zeros_like(x_masked, dtype=np.float32)
    linear_bridge = np.zeros_like(x_masked, dtype=np.float32)
    dist_to_top = np.zeros((n_samples, grid_len, 1), dtype=np.float32)
    dist_to_bottom = np.zeros((n_samples, grid_len, 1), dtype=np.float32)
    rel_pos = np.zeros((n_samples, grid_len, 1), dtype=np.float32)

    for n in range(n_samples):
        gap_mask = np.max(missing_mask[n], axis=-1).astype(bool)
        gap_idx = np.where(gap_mask)[0]
        if gap_idx.size == 0:
            continue

        start = int(gap_idx[0])
        end = int(gap_idx[-1])
        gap_slice = slice(start, end + 1)
        rel_gap = np.linspace(0.0, 1.0, end - start + 1, dtype=np.float32)

        rel_pos[n, gap_slice, 0] = rel_gap
        dist_to_top[n, gap_slice, 0] = rel_gap
        dist_to_bottom[n, gap_slice, 0] = 1.0 - rel_gap

        for c in range(channels):
            obs_idx = np.where(obs_mask[n, :, c] > 0.5)[0]
            if obs_idx.size == 0:
                continue

            top_candidates = obs_idx[obs_idx < start]
            bottom_candidates = obs_idx[obs_idx > end]
            top_idx = int(top_candidates[-1]) if top_candidates.size else int(obs_idx[0])
            bottom_idx = int(bottom_candidates[0]) if bottom_candidates.size else int(obs_idx[-1])

            top_val = float(x_masked[n, top_idx, c])
            bottom_val = float(x_masked[n, bottom_idx, c])

            top_anchor[n, :, c] = top_val
            bottom_anchor[n, :, c] = bottom_val
            linear_bridge[n, gap_slice, c] = top_val + (bottom_val - top_val) * rel_gap

    return top_anchor, bottom_anchor, linear_bridge, dist_to_top, dist_to_bottom, rel_pos


def _build_block_joint_inputs(x: np.ndarray, missing_mask: np.ndarray, valid_mask: np.ndarray, grid: np.ndarray, fill_value=0.0):
    x_masked = x.copy()
    x_masked[missing_mask] = fill_value
    obs_mask = (valid_mask & (~missing_mask)).astype(np.float32)
    x_base = _baseline_pchip_fill(x_masked, obs_mask, grid).astype(np.float32)
    depth = (grid / grid.max()).astype(np.float32)
    depth_chan = np.broadcast_to(depth[None, :, None], (x.shape[0], len(grid), 1)).astype(np.float32)
    inside_gap = np.max(missing_mask.astype(np.float32), axis=-1, keepdims=True)
    (
        top_anchor,
        bottom_anchor,
        linear_bridge,
        dist_to_top,
        dist_to_bottom,
        rel_pos,
    ) = _compute_block_boundary_features(x_masked.astype(np.float32), missing_mask, obs_mask)
    x_net = np.concatenate(
        [
            x_masked.astype(np.float32),
            x_base,
            obs_mask,
            depth_chan,
            inside_gap,
            dist_to_top,
            dist_to_bottom,
            rel_pos,
            top_anchor,
            bottom_anchor,
            linear_bridge,
        ],
        axis=-1,
    ).astype(np.float32)
    return x_net
```

[Таблица 3.3 - Каналы входного тензора `Improved BLOCK Net` и их физический смысл]

Итоговая логика восстановления реализована как hybrid-стратегия. Экспортированные сравнительные таблицы показывают, что для сценария `MCAR` лучшим методом оказался `PCHIP baseline` с `RMSE = 0,0309` и общей точностью `0,9935`, тогда как для блочного сценария лучшим стал `Improved BLOCK Net` с `RMSE = 0,0878` и общей точностью `0,8207`. Эти результаты сохраняются в таблицах `comparison` и `hybrid_strategy`, а затем используются уже не как обучающие данные, а как основание для выбора рантайм-правила: если детектор распознает протяженный совместный разрыв, сервис вызывает нейросетевую ветвь; во всех остальных случаях возвращается результат `PCHIP`. Поверх самого восстановления модуль строит аналитический слой. Сначала он переводит геометрию пропусков в категорию `local`, `block` или `mixed` и формулирует текстовую причину такого решения. Затем по числу валидных уровней, покрытию профиля и доле пропущенных точек определяется качество входа `strong`, `moderate` или `limited`. После этого для каждого узла сетки рассчитывается поуровневая надежность: уровень помечается как низконадежный, если он принадлежит длинному gap-участку или если пропущенный сегмент поддержан наблюдениями только с одной стороны. В summary дополнительно сохраняются coverage, доля пропусков, число валидных и пропущенных уровней, использованный метод, число низконадежных уровней, длина доминирующего gap-участка, число его точек, число непрерывных сегментов и overlap-доля совместных пропусков температуры и солености. В пакетном режиме эта же логика без изменений применяется к каждой группе `profile_id`, после чего модуль возвращает профильную таблицу summary, пригодную для сравнения всей партии профилей. Эта hybrid-логика и аналитический summary показаны в листинге 3.17.

Листинг 3.17 - Hybrid-логика выбора метода и построение аналитического summary
```python
def impute_profile_hybrid(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
) -> pd.DataFrame:
    bundle = artifacts or load_imputation_artifacts()
    pattern_info = detect_missingness_pattern(pres, temp, psal, artifacts=bundle)
    pattern = pattern_info["pattern"]

    if pattern == "block":
        out = impute_profile_with_block_model(pres, temp, psal, artifacts=bundle)
        selected_method = "improved_block_net"
    else:
        out = impute_profile_with_pchip(pres, temp, psal, artifacts=bundle)
        selected_method = "pchip"

    out["detected_pattern"] = pattern
    out["selected_method"] = selected_method
    return out


def analyze_imputation_profile(
    pres: Any,
    temp: Any,
    psal: Any,
    *,
    artifacts: ImputationArtifacts | None = None,
    used_method: str | None = None,
) -> ImputationAnalyticsResult:
    bundle = artifacts or load_imputation_artifacts()
    prepared = _prepare_profile_arrays(pres, temp, psal, bundle)
    pattern_info = detect_missingness_pattern(pres, temp, psal, artifacts=bundle)
    gap_type, gap_reason = _classify_gap_type(pattern_info)

    valid_level_count = int(prepared["valid_mask"][:, 0].sum())
    total_missing_count = int(pattern_info["total_missing_count"])
    grid_level_count = int(len(bundle.grid))
    coverage = float(valid_level_count / grid_level_count) if grid_level_count > 0 else 0.0
    missing_fraction = float(total_missing_count / valid_level_count) if valid_level_count > 0 else 0.0

    if used_method is None:
        used_method = "improved_block_net" if pattern_info["pattern"] == "block" else "pchip"

    input_quality, input_quality_reason = _summarize_input_quality(
        coverage=coverage,
        missing_fraction=missing_fraction,
        valid_level_count=valid_level_count,
        gap_type=gap_type,
    )

    level_diagnostics = _build_reliability_diagnostics(
        grid=bundle.grid,
        valid_mask=prepared["valid_mask"],
        missing_mask=prepared["missing_mask"],
    )
    low_reliability_level_count = int(level_diagnostics["low_reliability"].sum())
    low_reliability_fraction = (
        float(low_reliability_level_count / total_missing_count) if total_missing_count > 0 else 0.0
    )

    summary = {
        "gap_type": gap_type,
        "gap_reason": gap_reason,
        "coverage": coverage,
        "missing_fraction": missing_fraction,
        "valid_level_count": valid_level_count,
        "missing_level_count": total_missing_count,
        "grid_level_count": grid_level_count,
        "used_method": used_method,
        "input_quality": input_quality,
        "input_quality_reason": input_quality_reason,
        "low_reliability_level_count": low_reliability_level_count,
        "low_reliability_fraction": low_reliability_fraction,
        "dominant_span_meters": float(pattern_info["dominant_span_meters"]),
        "dominant_points": int(pattern_info["dominant_points"]),
        "contiguous_segments": int(pattern_info["contiguous_segments"]),
        "overlap_ratio": float(pattern_info["overlap_ratio"]),
    }
    return ImputationAnalyticsResult(summary=summary, level_diagnostics=level_diagnostics)
```

Таким образом, модуль восстановления пропусков реализован как последовательность строго определенных вычислительных шагов. Сначала профиль переводится в унифицированную сеточную форму и получает missing-mask, отражающую геометрию разрыва. Затем runtime-детектор классифицирует характер пропусков и определяет, достаточно ли локальной `PCHIP`-интерполяции или требуется коррекция через `Improved BLOCK Net`. После восстановления модуль не ограничивается возвратом заполненного профиля, а сразу вычисляет аналитическое summary и поуровневую диагностику надежности. За счет этого он выступает не только как средство численного заполнения пропусков, но и как воспроизводимый сервис принятия решений, в котором каждая ветвь восстановления привязана к конкретному типу gap-сценария и сопровождается явной оценкой устойчивости результата.
"""


USED_FILES = [
    r"C:\Users\anchoys\Documents\diplom\universal_subchapter_prompt_rules.md",
    r"C:\Users\anchoys\Documents\diplom\app\services\imputation.py",
    r"C:\Users\anchoys\Documents\diplom\scripts\export_gapfill_artifacts.py",
    r"C:\Users\anchoys\Documents\diplom\legacy\artifacts\final_results.json",
    r"C:\Users\anchoys\Documents\diplom\legacy\artifacts\gapfill_export\comparison_df.csv",
    r"C:\Users\anchoys\Documents\diplom\legacy\artifacts\gapfill_export\hybrid_strategy_df.csv",
    r"C:\Users\anchoys\Documents\diplom\artifacts\models\imputation\manifest.json",
    r"C:\Users\anchoys\Documents\diplom\artifacts\models\imputation\gapfill_preprocessing.npz",
    r"C:\Users\anchoys\Documents\diplom\legacy\diplom_report_current.md",
    r"C:\Users\anchoys\Documents\diplom\legacy\Черновик диплома Краюшкина.docx",
]


USED_LITERATURE = [
    "Локальная коллекция материалов проекта, агрегированная в `diplom_report_current.md`.",
    "Материалы рабочего черновика диплома, извлеченные из `Черновик диплома Краюшкина.docx`.",
    "Новые внешние литературные утверждения в подглаву не вводились.",
]


MANUAL_ADD = [
    "Проверить, чтобы нумерация листингов 3.13-3.17, рисунка 3.3 и таблицы 3.3 не конфликтовала с остальной главой.",
    "Заполнить рисунок 3.3 схемой выбора ветви восстановления по геометрии пропусков.",
    "Заполнить таблицу 3.3 явным перечнем 17 входных каналов `Improved BLOCK Net`.",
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
    run = title.add_run("3.3 Реализация модуля восстановления пропусков")
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)

    for block_type, block_value in iter_body_blocks(BODY):
        if block_value == "3.3 Реализация модуля восстановления пропусков":
            continue
        if block_type == "code":
            add_code_block(document, block_value)
        else:
            add_text_paragraph(document, block_value)

    document.save(output_path)


def main() -> None:
    output_path = Path(r"C:\Users\anchoys\Documents\diplom\3.3_Реализация_модуля_восстановления_пропусков.docx")
    build_docx(output_path)
    reopened = Document(output_path)
    print(f"saved={output_path}")
    print(f"paragraphs={len(reopened.paragraphs)}")


if __name__ == "__main__":
    main()
