from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from app.config import RUNS_DIR


@dataclass(frozen=True)
class RunExportResult:
    run_dir: Path
    summary_path: Path
    manifest_path: Path
    csv_paths: tuple[Path, ...]
    chart_paths: tuple[Path, ...]


def _slugify(value: str | None, *, fallback: str) -> str:
    if value is None:
        return fallback
    text = re.sub(r"[^0-9a-zA-Z_-]+", "_", str(value).strip())
    text = re.sub(r"_+", "_", text).strip("_").lower()
    return text[:80] if text else fallback


def _timestamp_label() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_run_directory(*, run_kind: str, profile_id: str | None = None, source_name: str | None = None) -> Path:
    root = RUNS_DIR / run_kind
    root.mkdir(parents=True, exist_ok=True)
    suffix = _slugify(profile_id or source_name, fallback="run")
    base_name = f"{_timestamp_label()}_{suffix}"
    run_dir = root / base_name
    counter = 1
    while run_dir.exists():
        run_dir = root / f"{base_name}_{counter:02d}"
        counter += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "tables").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    return run_dir


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def export_dataframe_map(run_dir: Path, tables: dict[str, pd.DataFrame]) -> tuple[Path, ...]:
    saved: list[Path] = []
    for name, frame in tables.items():
        target = run_dir / "tables" / f"{_slugify(name, fallback='table')}.csv"
        frame.to_csv(target, index=False, encoding="utf-8")
        saved.append(target)
    return tuple(saved)


def _save_chart_html(chart: alt.TopLevelMixin, target: Path) -> None:
    chart.save(str(target))


def _save_chart_png(chart: alt.TopLevelMixin, target: Path) -> bool:
    try:
        chart.save(str(target), format="png")
        return True
    except Exception:
        return False


def export_chart_map(run_dir: Path, charts: dict[str, alt.TopLevelMixin]) -> tuple[Path, ...]:
    saved: list[Path] = []
    for name, chart in charts.items():
        stem = _slugify(name, fallback="chart")
        html_target = run_dir / "figures" / f"{stem}.html"
        _save_chart_html(chart, html_target)
        saved.append(html_target)

        png_target = run_dir / "figures" / f"{stem}.png"
        if _save_chart_png(chart, png_target):
            saved.append(png_target)
    return tuple(saved)


def write_run_summary(run_dir: Path, summary: dict[str, Any]) -> Path:
    target = run_dir / "summary.json"
    target.write_text(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def write_run_manifest(
    run_dir: Path,
    *,
    run_kind: str,
    source_name: str | None,
    profile_id: str | None,
    csv_paths: tuple[Path, ...],
    chart_paths: tuple[Path, ...],
    summary_path: Path,
) -> Path:
    manifest = {
        "run_kind": run_kind,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_name": source_name,
        "profile_id": profile_id,
        "summary": summary_path.relative_to(run_dir).as_posix(),
        "tables": [path.relative_to(run_dir).as_posix() for path in csv_paths],
        "figures": [path.relative_to(run_dir).as_posix() for path in chart_paths],
    }
    target = run_dir / "manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def export_analysis_run(
    *,
    run_kind: str,
    source_name: str | None,
    profile_id: str | None = None,
    tables: dict[str, pd.DataFrame],
    charts: dict[str, alt.TopLevelMixin],
    summary: dict[str, Any],
) -> RunExportResult:
    run_dir = create_run_directory(run_kind=run_kind, profile_id=profile_id, source_name=source_name)
    csv_paths = export_dataframe_map(run_dir, tables)
    chart_paths = export_chart_map(run_dir, charts)
    summary_path = write_run_summary(run_dir, summary)
    manifest_path = write_run_manifest(
        run_dir,
        run_kind=run_kind,
        source_name=source_name,
        profile_id=profile_id,
        csv_paths=csv_paths,
        chart_paths=chart_paths,
        summary_path=summary_path,
    )
    return RunExportResult(
        run_dir=run_dir,
        summary_path=summary_path,
        manifest_path=manifest_path,
        csv_paths=csv_paths,
        chart_paths=chart_paths,
    )
