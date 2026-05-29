from __future__ import annotations

import streamlit as st

from app.config import ACTIVE_PAGE_SESSION_KEY, APP_TITLE, PAGE_REGISTRY, SCIENCE_COLORS

_PAGE_CONFIGURED = False


BASE_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@600;700&display=swap');

html, body, [class*="css"] {{
    font-family: "IBM Plex Sans", "Trebuchet MS", sans-serif;
    color: {SCIENCE_COLORS["ink"]};
}}

h1, h2, h3 {{
    font-family: "Source Serif 4", Georgia, serif;
    letter-spacing: -0.02em;
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 2.25rem;
    max-width: 1280px;
}}

[data-testid="stSidebar"] {{
    border-right: 1px solid {SCIENCE_COLORS["line"]};
    background:
        linear-gradient(180deg, rgba(31, 90, 148, 0.08), rgba(31, 90, 148, 0.00) 180px),
        #f7fafd;
}}

.hero-card {{
    padding: 1.5rem 1.7rem;
    border: 1px solid {SCIENCE_COLORS["line"]};
    border-radius: 20px;
    background:
        radial-gradient(circle at top right, rgba(31, 90, 148, 0.14), transparent 38%),
        linear-gradient(135deg, #ffffff, #f7fafd);
    box-shadow: 0 16px 40px rgba(19, 32, 51, 0.06);
    margin-bottom: 1rem;
}}

.section-card {{
    padding: 1.1rem 1.15rem;
    border: 1px solid {SCIENCE_COLORS["line"]};
    border-radius: 16px;
    background: {SCIENCE_COLORS["surface"]};
    box-shadow: 0 10px 24px rgba(19, 32, 51, 0.04);
}}

.eyebrow {{
    font-size: 0.82rem;
    color: {SCIENCE_COLORS["accent"]};
    font-weight: 600;
}}

.muted {{
    color: #4e5d73;
}}

.sidebar-link {{
    display: block;
    padding: 0.48rem 0.7rem;
    margin: 0.14rem 0;
    border-radius: 10px;
    text-decoration: none;
    color: {SCIENCE_COLORS["ink"]};
    border: 1px solid transparent;
}}

.sidebar-link:hover {{
    background: rgba(31, 90, 148, 0.08);
    border-color: {SCIENCE_COLORS["line"]};
}}

.sidebar-link-active {{
    display: block;
    padding: 0.48rem 0.7rem;
    margin: 0.14rem 0;
    border-radius: 10px;
    background: rgba(31, 90, 148, 0.12);
    border: 1px solid {SCIENCE_COLORS["line"]};
    font-weight: 600;
}}

[data-testid="stSidebar"] div.stButton > button {{
    width: 100%;
    justify-content: flex-start;
    text-align: left;
    border: 1px solid transparent;
    border-radius: 10px;
    background: transparent;
    color: #2f5fb6;
    box-shadow: none;
    padding: 0.42rem 0.7rem;
    font-weight: 400;
}}

[data-testid="stSidebar"] div.stButton > button:hover {{
    border-color: {SCIENCE_COLORS["accent"]};
    background: rgba(31, 90, 148, 0.06);
    color: {SCIENCE_COLORS["ink"]};
}}

[data-testid="stSidebar"] div.stButton > button:focus {{
    border-color: {SCIENCE_COLORS["line"]};
    box-shadow: none;
}}

div.stButton > button[kind="secondary"] {{
    border-radius: 12px;
    border: 1px solid {SCIENCE_COLORS["line"]};
    background: rgba(255, 255, 255, 0.92);
    color: {SCIENCE_COLORS["ink"]};
    font-weight: 500;
}}

div[data-testid="metric-container"] {{
    border: 1px solid {SCIENCE_COLORS["line"]};
    border-radius: 16px;
    padding: 0.85rem 1rem;
    background: rgba(255, 255, 255, 0.92);
    min-height: 116px;
    overflow: visible;
}}

[data-testid="stMetricLabel"] {{
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    line-height: 1.2;
}}

[data-testid="stMetricLabel"] > div {{
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}}

[data-testid="stMetricValue"] {{
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    line-height: 1.02;
}}

[data-testid="stMetricValue"] > div {{
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    font-size: clamp(1.7rem, 2.2vw, 2.5rem);
}}

.profile-card {{
    padding: 1.2rem 1.25rem;
    border: 1px solid {SCIENCE_COLORS["line"]};
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.96);
    box-shadow: 0 10px 24px rgba(19, 32, 51, 0.04);
}}

.profile-card-label {{
    color: #5a6c83;
    font-size: 0.88rem;
    margin-bottom: 0.2rem;
}}

.profile-card-id {{
    font-family: "IBM Plex Sans", "Trebuchet MS", sans-serif;
    font-size: 1.2rem;
    font-weight: 600;
    line-height: 1.25;
    word-break: break-word;
}}

.plot-frame {{
    border: 1px solid {SCIENCE_COLORS["line"]};
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.92);
    padding: 0.25rem 0.35rem 0.1rem 0.35rem;
}}
</style>
"""


def setup_page(page_title: str) -> None:
    global _PAGE_CONFIGURED
    if not _PAGE_CONFIGURED:
        st.set_page_config(
            page_title=f"{page_title} · {APP_TITLE}",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        _PAGE_CONFIGURED = True
    st.markdown(BASE_CSS, unsafe_allow_html=True)


def page_target_to_url(target: str) -> str:
    if target in ("home", "app.py"):
        return "/"
    legacy_map = {
        "pages/3_Inference_Workbench.py": "upload",
        "pages/8_Map_Explorer.py": "map",
        "pages/5_Profile_Lab.py": "profile",
        "pages/6_Batch_Review.py": "batch",
        "pages/7_Model_Benchmark.py": "benchmark",
    }
    slug = legacy_map.get(target, target)
    return f"/?page={slug}"


def _target_to_page_slug(target: str) -> str:
    if target in ("home", "app.py"):
        return "home"
    legacy_map = {
        "pages/3_Inference_Workbench.py": "upload",
        "pages/8_Map_Explorer.py": "map",
        "pages/5_Profile_Lab.py": "profile",
        "pages/6_Batch_Review.py": "batch",
        "pages/7_Model_Benchmark.py": "benchmark",
    }
    return legacy_map.get(target, target)


def navigate_to_page(target: str) -> None:
    slug = _target_to_page_slug(target)
    st.session_state[ACTIVE_PAGE_SESSION_KEY] = slug
    if slug == "home":
        st.experimental_set_query_params()
    else:
        st.experimental_set_query_params(page=slug)
    st.rerun()


def render_text_page_link(target: str, label: str, *, key: str | None = None) -> None:
    button_key = key or f"nav_button_{_target_to_page_slug(target)}_{label}"
    if st.button(label, key=button_key, type="secondary"):
        navigate_to_page(target)


def render_sidebar(active_label: str) -> None:
    with st.sidebar:
        for label, target in PAGE_REGISTRY:
            if label == active_label:
                st.markdown(f"<div class='sidebar-link-active'>{label}</div>", unsafe_allow_html=True)
            else:
                if st.button(label, key=f"sidebar_nav_{target}", use_container_width=True):
                    navigate_to_page(target)


def render_hero(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="eyebrow">{APP_TITLE}</div>
            <h1 style="margin: 0.35rem 0 0.55rem 0;">{title}</h1>
            <p class="muted" style="font-size: 1.02rem; margin: 0;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="section-card">
            <h3 style="margin-top: 0;">{title}</h3>
            <p class="muted" style="margin-bottom: 0;">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown("---")
    st.caption("Argo Profile Analytics")
