from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from netCDF4 import Dataset, chartostring
from requests.exceptions import ChunkedEncodingError, ConnectionError, ReadTimeout
from scipy.interpolate import PchipInterpolator, interp1d
from urllib3.exceptions import ProtocolError


def url_to_local_path(url: str, out_dir: Path) -> Path:
    ext = Path(url).suffix or ".nc"
    uid = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    return out_dir / f"{uid}{ext}"


def download_gdac_file(session, url: str, out_dir: Path, timeout: int = 60, retries: int = 3) -> Path:
    path = url_to_local_path(url, out_dir)
    if path.exists() and path.stat().st_size > 0:
        return path

    tmp_path = path.with_suffix(path.suffix + ".part")
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except OSError:
            pass

    last_err = None
    for attempt in range(1, retries + 1):
        response = None
        try:
            response = session.get(url, stream=True, timeout=timeout, allow_redirects=True)
            response.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError("Downloaded 0 bytes")
            os.replace(tmp_path, path)
            return path
        except (ChunkedEncodingError, ProtocolError, ReadTimeout, ConnectionError, Exception) as exc:
            last_err = exc
            time.sleep(min(5.0, 0.5 * (2 ** (attempt - 1))))
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except OSError:
            pass
    raise RuntimeError(f"Failed to download {url}. Last error: {last_err}")


def string_var_at(nc: Dataset, name: str, idx: int = 0) -> str:
    if name not in nc.variables:
        return ""
    arr = np.asarray(nc.variables[name][:])
    try:
        arr = chartostring(arr)
    except Exception:
        pass
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return str(arr).strip()
    return str(arr[idx]).strip()


def load_numeric_var(nc: Dataset, name: str):
    if name not in nc.variables:
        return None
    arr = np.asarray(nc.variables[name][:])
    if np.ma.isMaskedArray(arr):
        arr = arr.filled(np.nan)
    fill_value = getattr(nc.variables[name], "_FillValue", None)
    if fill_value is not None:
        arr = np.where(arr == fill_value, np.nan, arr)
    return np.asarray(arr)


def get_profile_count(nc: Dataset) -> int:
    if "N_PROF" in nc.dimensions:
        return int(len(nc.dimensions["N_PROF"]))
    return 1


def profile_vector(nc: Dataset, name: str, prof_idx: int = 0):
    arr = load_numeric_var(nc, name)
    if arr is None:
        return None
    if arr.ndim == 1:
        return arr.astype(np.float64)
    return np.asarray(arr[prof_idx]).astype(np.float64)


def qc_vector(nc: Dataset, name: str, prof_idx: int = 0):
    if name not in nc.variables:
        return None
    arr = np.asarray(nc.variables[name][:])
    if np.ma.isMaskedArray(arr):
        arr = arr.filled(b" ")
    arr = np.asarray(arr)

    # Argo QC arrays are commonly stored as S1 with shape (N_PROF, N_LEVELS).
    # We want one QC code per vertical level, not a single concatenated string.
    if arr.dtype.kind in {"S", "U"}:
        if arr.ndim == 1:
            return arr.astype("U1")
        return np.asarray(arr[prof_idx]).astype("U1")

    try:
        arr = chartostring(arr)
        arr = np.asarray(arr)
        if arr.ndim == 0:
            return np.asarray(list(str(arr.item()))).astype("U1")
        if arr.ndim == 1:
            return np.asarray(list(str(arr[prof_idx]))).astype("U1")
        return np.asarray(arr[prof_idx]).astype(str)
    except Exception:
        return np.asarray(arr[prof_idx]).astype(str)


def apply_qc(values: np.ndarray, qc: Optional[np.ndarray], good_qc_flags) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    if qc is None:
        return out
    good = np.isin(np.asarray(qc).astype(str), list(good_qc_flags))
    out[~good] = np.nan
    return out


def station_parameters_table(nc: Dataset):
    if "STATION_PARAMETERS" not in nc.variables:
        return None
    return np.asarray(chartostring(np.asarray(nc.variables["STATION_PARAMETERS"][:]))).astype(str)


def parameter_data_mode_table(nc: Dataset):
    if "PARAMETER_DATA_MODE" not in nc.variables:
        return None
    return np.asarray(chartostring(np.asarray(nc.variables["PARAMETER_DATA_MODE"][:]))).astype(str)


def extract_sprof_parameter(nc: Dataset, prof_idx: int, param_name: str, good_qc_flags, station_params=None, param_modes=None):
    data_mode = ""
    if station_params is not None and param_modes is not None and prof_idx < len(station_params):
        params = [str(x).strip() for x in station_params[prof_idx].tolist()]
        if param_name in params:
            slot = params.index(param_name)
            data_mode = str(param_modes[prof_idx][slot]).strip()

    candidates = []
    if data_mode in {"A", "D"} and f"{param_name}_ADJUSTED" in nc.variables:
        candidates.append((f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC"))
    if param_name in nc.variables:
        candidates.append((param_name, f"{param_name}_QC"))
    if f"{param_name}_ADJUSTED" in nc.variables and (f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC") not in candidates:
        candidates.append((f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC"))

    for value_name, qc_name in candidates:
        vals = profile_vector(nc, value_name, prof_idx)
        if vals is None:
            continue
        vals = apply_qc(vals, qc_vector(nc, qc_name, prof_idx), good_qc_flags)
        if np.isfinite(vals).sum() > 0:
            return vals
    return None


def extract_core_parameter(nc: Dataset, prof_idx: int, param_name: str, good_qc_flags):
    data_mode = string_var_at(nc, "DATA_MODE", prof_idx)
    candidates = []
    if data_mode in {"A", "D"} and f"{param_name}_ADJUSTED" in nc.variables:
        candidates.append((f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC"))
    if param_name in nc.variables:
        candidates.append((param_name, f"{param_name}_QC"))
    if f"{param_name}_ADJUSTED" in nc.variables and (f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC") not in candidates:
        candidates.append((f"{param_name}_ADJUSTED", f"{param_name}_ADJUSTED_QC"))
    for value_name, qc_name in candidates:
        vals = profile_vector(nc, value_name, prof_idx)
        if vals is None:
            continue
        vals = apply_qc(vals, qc_vector(nc, qc_name, prof_idx), good_qc_flags)
        if np.isfinite(vals).sum() > 0:
            return vals
    return None


def extract_profile_metadata(nc: Dataset, prof_idx: int, source_file: str) -> Dict[str, object]:
    cycle = np.asarray(load_numeric_var(nc, "CYCLE_NUMBER"))
    lat = np.asarray(load_numeric_var(nc, "LATITUDE"))
    lon = np.asarray(load_numeric_var(nc, "LONGITUDE"))
    juld = np.asarray(load_numeric_var(nc, "JULD"))
    cycle_val = float(cycle[prof_idx]) if cycle is not None and np.ndim(cycle) else np.nan
    cycle_int = int(cycle_val) if np.isfinite(cycle_val) else -1
    platform = string_var_at(nc, "PLATFORM_NUMBER", prof_idx)
    return {
        "source_file": source_file,
        "platform_number": platform,
        "cycle_number": cycle_int,
        "profile_id": f"{platform}_{cycle_int}_{prof_idx}",
        "lat": float(lat[prof_idx]) if lat is not None and np.isfinite(lat[prof_idx]) else np.nan,
        "lon": float(lon[prof_idx]) if lon is not None and np.isfinite(lon[prof_idx]) else np.nan,
        "juld": float(juld[prof_idx]) if juld is not None and np.isfinite(juld[prof_idx]) else np.nan,
    }


def extract_sprof_frames(path: Path, target_params: List[str], good_qc_flags, min_target_points: int) -> List[pd.DataFrame]:
    frames = []
    with Dataset(path, "r") as nc:
        station_params = station_parameters_table(nc)
        param_modes = parameter_data_mode_table(nc)
        for prof_idx in range(get_profile_count(nc)):
            pres = extract_sprof_parameter(nc, prof_idx, "PRES", good_qc_flags, station_params, param_modes)
            temp = extract_sprof_parameter(nc, prof_idx, "TEMP", good_qc_flags, station_params, param_modes)
            psal = extract_sprof_parameter(nc, prof_idx, "PSAL", good_qc_flags, station_params, param_modes)
            if pres is None or temp is None or psal is None:
                continue

            data = {"pres": pres, "temp": temp, "psal": psal}
            available_targets = 0
            for param in target_params:
                arr = extract_sprof_parameter(nc, prof_idx, param, good_qc_flags, station_params, param_modes)
                key = param.lower()
                if arr is None:
                    data[key] = np.full_like(pres, np.nan, dtype=np.float64)
                else:
                    data[key] = arr
                    if np.isfinite(arr).sum() >= min_target_points:
                        available_targets += 1
            if available_targets == 0:
                continue

            frame = pd.DataFrame(data)
            meta = extract_profile_metadata(nc, prof_idx, str(path))
            for key, value in meta.items():
                frame[key] = value
            frame["source_kind"] = "sprof"
            frames.append(frame)
    return frames


def extract_core_frames(path: Path, good_qc_flags) -> List[pd.DataFrame]:
    frames = []
    with Dataset(path, "r") as nc:
        for prof_idx in range(get_profile_count(nc)):
            pres = extract_core_parameter(nc, prof_idx, "PRES", good_qc_flags)
            temp = extract_core_parameter(nc, prof_idx, "TEMP", good_qc_flags)
            psal = extract_core_parameter(nc, prof_idx, "PSAL", good_qc_flags)
            if pres is None or temp is None or psal is None:
                continue
            frame = pd.DataFrame({"pres": pres, "temp": temp, "psal": psal})
            meta = extract_profile_metadata(nc, prof_idx, str(path))
            for key, value in meta.items():
                frame[key] = value
            frame["source_kind"] = "core"
            frames.append(frame)
    return frames


def build_bgc_raw_dataframe(index_df: pd.DataFrame, session, relative_gdac_url, data_dir: Path, artifacts_dir: Path, target_params: List[str], good_qc_flags, min_target_points: int) -> pd.DataFrame:
    frames = []
    failures = []
    for row in index_df.itertuples(index=False):
        url = relative_gdac_url(str(row.file))
        try:
            local_path = download_gdac_file(session, url, data_dir)
            frames.extend(extract_sprof_frames(local_path, target_params, good_qc_flags, min_target_points))
        except Exception as exc:
            failures.append((str(row.file), str(exc)))

    if failures:
        pd.DataFrame(failures, columns=["file", "error"]).to_csv(artifacts_dir / "bgc_download_failures.csv", index=False)
    if not frames:
        raise RuntimeError("Не удалось собрать ни одного BGC-профиля.")
    return pd.concat(frames, ignore_index=True)


def juld_to_datetime(juld: float, reference_date) -> pd.Timestamp:
    if not np.isfinite(juld):
        return pd.NaT
    return reference_date + pd.to_timedelta(float(juld), unit="D")


def resample_profile_1d(pres, vals, grid, value_name: str, value_bounds: Dict[str, tuple], min_points: int = 6):
    pres = np.asarray(pres, dtype=float)
    vals = np.asarray(vals, dtype=float)
    mask = np.isfinite(pres) & np.isfinite(vals)
    pres = pres[mask]
    vals = vals[mask]
    if len(pres) < min_points:
        return np.full_like(grid, np.nan, dtype=float), np.zeros_like(grid, dtype=bool)

    bounds = value_bounds.get(value_name)
    if bounds is not None:
        lo, hi = bounds
        good = (vals >= lo) & (vals <= hi)
        pres = pres[good]
        vals = vals[good]
    if len(pres) < min_points:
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


def split_groups(groups: np.ndarray, train_frac=0.7, val_frac=0.15, seed: int = 7):
    unique_groups = np.array(sorted(pd.Series(groups).dropna().astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    n_total = len(unique_groups)
    n_train = max(1, int(round(n_total * train_frac)))
    n_val = max(1, int(round(n_total * val_frac)))
    n_train = min(n_train, n_total - 2) if n_total >= 3 else max(1, n_total - 2)
    n_val = min(n_val, n_total - n_train - 1) if n_total - n_train >= 2 else max(0, n_total - n_train - 1)
    train_groups = unique_groups[:n_train]
    val_groups = unique_groups[n_train:n_train + n_val]
    test_groups = unique_groups[n_train + n_val:]
    if len(test_groups) == 0:
        test_groups = val_groups[-1:]
        val_groups = val_groups[:-1]
    return train_groups, val_groups, test_groups


def masked_channel_mean_std(X: np.ndarray, mask: np.ndarray):
    mu = []
    sigma = []
    for c in range(X.shape[-1]):
        vals = X[:, :, c][mask[:, :, c]]
        mu.append(float(np.nanmean(vals)))
        sigma.append(float(np.nanstd(vals) + 1e-6))
    return np.array(mu, dtype=np.float32), np.array(sigma, dtype=np.float32)


def standardize_tensor(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    out = ((X - mu[None, None, :]) / sigma[None, None, :]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def transform_targets(Y: np.ndarray, target_params: List[str], target_transforms: Dict[str, str]) -> np.ndarray:
    out = Y.astype(np.float32).copy()
    for i, param in enumerate(target_params):
        if target_transforms[param] == "log1p":
            out[:, :, i] = np.where(np.isfinite(out[:, :, i]), np.log1p(np.clip(out[:, :, i], a_min=0.0, a_max=None)), np.nan)
    return out


def inverse_transform_targets(Y_t: np.ndarray, target_params: List[str], target_transforms: Dict[str, str]) -> np.ndarray:
    out = Y_t.astype(np.float32).copy()
    for i, param in enumerate(target_params):
        if target_transforms[param] == "log1p":
            out[:, :, i] = np.where(np.isfinite(out[:, :, i]), np.expm1(out[:, :, i]), np.nan)
    return out


def build_meta_features(meta_df: pd.DataFrame) -> np.ndarray:
    dt = pd.to_datetime(meta_df["profile_datetime"], errors="coerce")
    dayofyear = dt.dt.dayofyear.fillna(182).to_numpy(dtype=np.float32)
    lat = meta_df["lat"].fillna(0.0).to_numpy(dtype=np.float32) / 90.0
    lon_rad = np.deg2rad(meta_df["lon"].fillna(0.0).to_numpy(dtype=np.float32))
    doy_angle = 2.0 * np.pi * (dayofyear / 366.0)
    return np.stack([lat, np.sin(lon_rad), np.cos(lon_rad), np.sin(doy_angle), np.cos(doy_angle)], axis=-1).astype(np.float32)
