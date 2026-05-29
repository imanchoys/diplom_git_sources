from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from app.config import ARTIFACTS_DIR, LEGACY_ARTIFACTS_DIR, LEGACY_BGC_ARTIFACTS_DIR, ROOT_DIR


@dataclass(frozen=True)
class BenchmarkArtifacts:
    gapfill_results_path: Path
    bgc_results_path: Path
    gapfill_results: dict[str, Any]
    bgc_results: dict[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_existing_path(candidates: list[Path], *, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find `{label}` artifact. Checked: {[str(path) for path in candidates]}")


def load_benchmark_artifacts() -> BenchmarkArtifacts:
    gapfill_candidates = [
        ARTIFACTS_DIR / "final_results.json",
        ROOT_DIR / "artifacts" / "final_results.json",
        LEGACY_ARTIFACTS_DIR / "final_results.json",
    ]
    bgc_candidates = [
        ROOT_DIR / "bgc_artifacts" / "bgc_results.json",
        ARTIFACTS_DIR / "bgc_results.json",
        LEGACY_BGC_ARTIFACTS_DIR / "bgc_results.json",
    ]

    gapfill_results_path = _resolve_existing_path(gapfill_candidates, label="final_results.json")
    bgc_results_path = _resolve_existing_path(bgc_candidates, label="bgc_results.json")

    return BenchmarkArtifacts(
        gapfill_results_path=gapfill_results_path,
        bgc_results_path=bgc_results_path,
        gapfill_results=_load_json(gapfill_results_path),
        bgc_results=_load_json(bgc_results_path),
    )
