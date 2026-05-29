from __future__ import annotations

from pathlib import Path

APP_TITLE = "Argo Profile Analytics"
APP_SUBTITLE = "Анализ профилей Argo и BGC-Argo: QC, восстановление пропусков, профильная и batch-аналитика."
ACTIVE_PAGE_SESSION_KEY = "ui_active_page"

ROOT_DIR = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT_DIR / "pages"
VIEWS_DIR = ROOT_DIR / "app" / "views"
LEGACY_DIR = ROOT_DIR / "legacy"
SCRIPTS_DIR = ROOT_DIR / "scripts"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RUNS_DIR = ROOT_DIR / "runs"
MODELS_ARTIFACTS_DIR = ARTIFACTS_DIR / "models"
IMPUTATION_ARTIFACTS_DIR = MODELS_ARTIFACTS_DIR / "imputation"

LEGACY_ARGO_DATA_DIR = LEGACY_DIR / "argo_data"
LEGACY_ARTIFACTS_DIR = LEGACY_DIR / "artifacts"
LEGACY_GAPFILL_EXPORT_DIR = LEGACY_ARTIFACTS_DIR / "gapfill_export"
LEGACY_BGC_DATA_DIR = LEGACY_DIR / "bgc_argo_data"
LEGACY_BGC_ARTIFACTS_DIR = LEGACY_DIR / "bgc_artifacts"
LEGACY_BGC_SUPPORT_PATH = LEGACY_DIR / "bgc_support.py"
LEGACY_MAIN_NOTEBOOK_PATH = LEGACY_DIR / "main.ipynb"

PAGE_REGISTRY = [
    ("Главная", "home"),
    ("Загрузка данных", "upload"),
    ("Карта профилей", "map"),
    ("Анализ профиля", "profile"),
    ("Сводка по набору", "batch"),
    ("Бенчмарк моделей", "benchmark"),
]

VIEW_SCRIPT_REGISTRY = {
    "upload": VIEWS_DIR / "upload_data.py",
    "map": VIEWS_DIR / "map_profiles.py",
    "profile": VIEWS_DIR / "profile_lab.py",
    "batch": VIEWS_DIR / "batch_review.py",
    "benchmark": VIEWS_DIR / "model_benchmark.py",
}

SCIENCE_COLORS = {
    "ink": "#132033",
    "accent": "#1F5A94",
    "accent_soft": "#D9E5F4",
    "line": "#C9D5E6",
    "surface": "#FFFFFF",
    "surface_soft": "#F7FAFD",
    "success": "#2E6F57",
    "warning": "#A86C1D",
}
