from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import IMPUTATION_ARTIFACTS_DIR, LEGACY_ARTIFACTS_DIR, LEGACY_MAIN_NOTEBOOK_PATH


def to_jsonable(value):
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        return to_jsonable(value.to_dict(orient="records"))
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            return value.tolist()
        except TypeError:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def run_notebook(nb_path: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    quiet_fit_patched = False

    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        print(f"\n===== EXEC CELL {i} =====", flush=True)
        try:
            exec(compile(src, f"{nb_path.name}:cell_{i}", "exec"), ns)
            if not quiet_fit_patched and "keras" in ns:
                orig_fit = ns["keras"].Model.fit

                def quiet_fit(self, *args, **kwargs):
                    kwargs["verbose"] = 0
                    return orig_fit(self, *args, **kwargs)

                ns["keras"].Model.fit = quiet_fit
                quiet_fit_patched = True
        except Exception:
            print(f"\nERROR IN CELL {i}", flush=True)
            print(src[:4000], flush=True)
            traceback.print_exc()
            raise
    return ns


def ensure_output_dir(force: bool) -> Path:
    out_dir = LEGACY_ARTIFACTS_DIR / "gapfill_export"
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise FileExistsError(
            f"{out_dir} already contains files. Re-run with --force if you want to overwrite them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_model_if_present(ns: dict, key: str, path: Path) -> bool:
    model = ns.get(key)
    if model is None:
        return False
    model.save(path)
    return True


def export_artifacts(ns: dict, out_dir: Path) -> None:
    manifest = {
        "models": {},
        "arrays": {},
        "tables": {},
    }

    model_map = {
        "model_res_mcar": "residual_cnn_mcar.keras",
        "model_res_block": "residual_cnn_block.keras",
        "model_block_joint": "improved_block_net.keras",
    }
    for key, filename in model_map.items():
        path = out_dir / filename
        if save_model_if_present(ns, key, path):
            manifest["models"][key] = filename

    for scenario_name in ("models_unet_mcar", "models_unet_block"):
        scenario_models = ns.get(scenario_name, {})
        if not isinstance(scenario_models, dict):
            continue
        for channel_name, model in scenario_models.items():
            filename = f"{scenario_name}_{channel_name}.keras"
            model.save(out_dir / filename)
            manifest["models"][f"{scenario_name}.{channel_name}"] = filename

    arrays_path = out_dir / "gapfill_preprocessing.npz"
    np.savez(
        arrays_path,
        grid=np.asarray(ns["GRID"], dtype=np.float32),
        mu=np.asarray(ns["mu"], dtype=np.float32),
        sigma=np.asarray(ns["sigma"], dtype=np.float32),
        block_joint_scale_factors=np.asarray(ns["block_joint_scale_factors"], dtype=np.float32),
        temp_tol=np.asarray([ns.get("TEMP_TOL", 0.5)], dtype=np.float32),
        psal_tol=np.asarray([ns.get("PSAL_TOL", 0.1)], dtype=np.float32),
    )
    manifest["arrays"]["gapfill_preprocessing"] = arrays_path.name

    for table_key in ("comparison_df", "hybrid_strategy_df"):
        if table_key in ns and hasattr(ns[table_key], "to_csv"):
            table_path = out_dir / f"{table_key}.csv"
            ns[table_key].to_csv(table_path, index=False)
            manifest["tables"][table_key] = table_path.name

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(to_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved gap-filling export manifest to {manifest_path}")


def publish_artifacts(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)
    print(f"Published gap-filling artifacts to {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Safely export gap-filling artifacts by executing legacy/main.ipynb as-is and "
            "serializing the in-memory models plus preprocessing arrays afterwards."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting files in legacy/artifacts/gapfill_export.",
    )
    args = parser.parse_args()

    out_dir = ensure_output_dir(force=args.force)
    old_cwd = Path.cwd()
    try:
        os.chdir(LEGACY_MAIN_NOTEBOOK_PATH.parent)
        ns = run_notebook(LEGACY_MAIN_NOTEBOOK_PATH)
    finally:
        os.chdir(old_cwd)

    export_artifacts(ns, out_dir)
    publish_artifacts(out_dir, IMPUTATION_ARTIFACTS_DIR)
    print("Export complete.")


if __name__ == "__main__":
    main()
