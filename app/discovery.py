from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.config import LEGACY_DIR


def _count_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file())


def _format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def legacy_summary() -> dict[str, object]:
    if not LEGACY_DIR.exists():
        return {
            "exists": False,
            "folder_count": 0,
            "file_count": 0,
            "total_size": "0 B",
        }

    folders = [item for item in LEGACY_DIR.iterdir() if item.is_dir()]
    files = [item for item in LEGACY_DIR.iterdir() if item.is_file()]
    total_size = sum(item.stat().st_size for item in LEGACY_DIR.rglob("*") if item.is_file())

    return {
        "exists": True,
        "folder_count": len(folders),
        "file_count": _count_files(LEGACY_DIR),
        "top_level_files": len(files),
        "total_size": _format_size(total_size),
    }


def legacy_tree(limit: int = 24) -> pd.DataFrame:
    if not LEGACY_DIR.exists():
        return pd.DataFrame(columns=["path", "type"])

    rows: list[dict[str, str]] = []
    for item in sorted(LEGACY_DIR.iterdir(), key=lambda value: (not value.is_dir(), value.name.lower()))[:limit]:
        rows.append(
            {
                "path": item.relative_to(LEGACY_DIR).as_posix(),
                "type": "directory" if item.is_dir() else "file",
            }
        )
    return pd.DataFrame(rows)


def expected_modules() -> pd.DataFrame:
    rows = [
        {"module": "app.py", "role": "Главная точка входа и обзор проекта", "status": "ready"},
        {"module": "pages/", "role": "Многостраничная навигация Streamlit", "status": "ready"},
        {"module": "app/layout.py", "role": "Единый layout, sidebar и общие блоки", "status": "ready"},
        {"module": "app/discovery.py", "role": "Безопасный обзор структуры проекта", "status": "ready"},
        {"module": "legacy/", "role": "Исследовательские ноутбуки, артефакты и материалы", "status": "ready"},
        {"module": "future app/services/", "role": "Будущие сервисы инференса", "status": "planned"},
        {"module": "future app/models/", "role": "Обертки над моделями и артефактами", "status": "planned"},
    ]
    return pd.DataFrame(rows)
