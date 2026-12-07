"""Burger navigation (app.R: burger_menu, preview_card, analysis_page).

Routing uses the ?page= query parameter. Every burger layer is a plain link
(href="?page=<id>", target="_self"), so clicking it reloads the app on that
section; hover effects and preview cards are pure CSS (no JavaScript).
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from logic import pca_calc

from .site import BY_ID, SECTIONS, STATIC, Section

PAGES = ["home"] + [s.id for s in SECTIONS]


def current_page() -> str:
    page = st.query_params.get("page", "home")
    return page if page in PAGES else "home"


def _href(page: str) -> str:
    return "?page=home" if page == "home" else f"?page={page}"


# --------------------------------------------------------------------- header
def header() -> None:
    st.html(f"""
    <div class="fg-header">
      <a class="fg-plain" href="{_href('home')}" target="_self" aria-label="Five Guys home">
        <img class="fg-logo" src="{STATIC}/five_guys_logo.png" alt="Five Guys"></a>
      <a class="fg-home" href="{_href('home')}" target="_self">Home</a>
    </div>""")


# --------------------------------------------------------------------- burger
def burger_html(compact: bool, selected: str | None = None) -> str:
    layers = []
    for s in SECTIONS:
        sel = " selected" if selected == s.id else ""
        cur = ' aria-current="page"' if sel else ""
        layers.append(
            f'<a class="ingredient {s.ingredient}{sel}" href="{_href(s.id)}" target="_self" '
            f'aria-label="{s.name}: {html.escape(s.title)}"{cur}>'
            f'<img class="burger-layer" src="{STATIC}/burger/{s.ingredient}.png" alt="">'
            f'<span class="tab-label">{s.name}</span></a>')
    cls = "burger burger-small" if compact else "burger burger-large"
    return (f'<nav class="{cls}" aria-label="Sections">'
            f'<img class="burger-layer bun" src="{STATIC}/burger/bun_top.png" alt="">'
            + "".join(layers) +
            f'<img class="burger-layer bun bottom-bun" src="{STATIC}/burger/bun_bottom.png" alt="">'
            "</nav>")


# ------------------------------------------------------------ preview cards
def _bar(label: str, value: str, pct: float, color: str) -> str:
    return (f'<div class="pv-row"><span class="pv-label">{label}</span>'
            f'<div class="pv-track"><div class="pv-fill" style="width:{pct}%;background:{color};"></div></div>'
            f'<span class="pv-val">{value}</span></div>')


def _chips(*xs: str) -> str:
    return '<div class="pv-chips">' + "".join(f"<span>{x}</span>" for x in xs) + "</div>"


@st.cache_data(show_spinner=False)
def _pca_preview() -> dict:
    """pca_preview(): read only the small results table, not the photos."""
    r = pd.read_csv(pca_calc.PCA_DIR / "study_results.csv")
    best = r.iloc[int(r["test_acc"].idxmax())]
    return {"orig": float(r["test_acc"].iloc[0]), "best": float(best["test_acc"]),
            "n_test": 400, "n_photos": 2000}


def preview_body(sid: str) -> str:
    if sid == "data1":
        return ('<div class="pv-body"><div class="pv-head">Test RMSE (lower is better)</div>'
                + _bar("Baseline", "0.906", 100, "#9CA3AF") + _bar("Genre", "0.893", 98.6, "#F9C63D")
                + _bar("Tag", "0.840", 92.8, "#CC2027") + _bar("Genre+Tag", "0.837", 92.5, "#70483C")
                + '<div class="pv-note">Tags cut error 5.9% vs genre (1,000 users)</div>'
                + _chips("Overview", "Genres &amp; Tags", "Tag Features", "Experiment", "Selection", "Results")
                + "</div>")
    if sid == "pca":
        p = _pca_preview()
        return (f'<div class="pv-body"><div class="pv-head">Test accuracy on {p["n_test"]} unseen photos</div>'
                + _bar("Original", f"{100 * p['orig']:.1f}%", 100 * p["orig"], "#9CA3AF")
                + _bar("Best", f"{100 * p['best']:.1f}%", 100 * p["best"], "#F9C63D")
                + f'<div class="pv-note">{p["n_photos"]:,} photos, 4 categories</div>'
                + _chips("Overview", "PC importance", "Validation") + "</div>")
    if sid == "data2":
        return ('<div class="pv-body"><div class="pv-head">Look-alike overlap @10, by method</div>'
                + _bar("Random", "0.1%", 1, "#9CA3AF") + _bar("Genre", "1.9%", 17, "#F9C63D")
                + _bar("Subtitle", "6.2%", 54, "#48945C") + _bar("Tag", "8.2%", 71, "#CC2027")
                + '<div class="pv-note">34,290 movies with subtitle text</div>'
                + _chips("Coverage", "Dialogue", "Title check", "Genre vs Tags", "Movie Explorer") + "</div>")
    items = ["Ethics statement signed by all 5 members", "What AI did vs. what we did, per tab",
             "A reflection from each member", "Each member's contribution"]
    rows = "".join(f'<div class="pv-row"><span class="pv-label" style="width:14px;">&bull;</span>'
                   f"<span>{x}</span></div>" for x in items)
    return ('<div class="pv-body"><div class="pv-head">What this tab contains</div>' + rows
            + '<div class="pv-note">Kim Seoyun, Kim Tae Eun, Lee Eunseo, Yang Yoonyeong, Keng Kit Wayne Wee</div>'
            + _chips("Ethics", "AI vs. Us", "Reflection", "Contribution") + "</div>")


def preview_card(s: Section) -> str:
    return (f'<div id="preview-{s.id}" class="preview-card" style="--card-accent:{s.color};">'
            f'<div class="preview-number">{s.label}</div><h2>{s.title}</h2>'
            f'<p class="preview-description">{s.description}</p>{preview_body(s.id)}'
            '<div class="preview-footer">Click the ingredient to explore →</div></div>')


def hint_card() -> str:
    rows = "".join(f'<span class="hint-dot" style="background:{s.color}"></span>'
                   f"<span><b>{s.name}</b> · {s.title}</span>" for s in SECTIONS)
    return ('<div class="preview-card hint" style="--card-accent:#E5E7EB;">'
            '<div class="preview-number">THE DATA BURGER</div>'
            '<div class="hint-title">Four layers, four analyses</div>'
            '<p class="preview-description">Hover over a layer of the burger to preview it, '
            'then click it to explore.</p>'
            f'<div class="hint-list">{rows}</div></div>')


# ---------------------------------------------------------------------- pages
def home() -> None:
    cards = hint_card() + "".join(preview_card(s) for s in SECTIONS)
    st.html(f'<div class="burger-stage"><div class="burger-wrap">{burger_html(False)}</div>'
            f'<div class="preview-panel">{cards}</div></div>')


def sidebar(section_id: str) -> None:
    with st.sidebar:
        st.html('<div class="sidebar-caption" style="margin-top:14px">THE DATA BURGER</div>'
                + burger_html(True, section_id)
                + '<div class="sidebar-caption">Pick a layer. Explore the data.</div>')


def section_header(s: Section) -> None:
    st.html(f'<div class="section-number" style="color:{s.color};">'
            f'{s.label}</div><h1 class="section-title">{s.title}</h1>'
            f'<p class="analysis-description">{s.description}</p>')


def section_page(section_id: str, render) -> None:
    s = BY_ID[section_id]
    sidebar(section_id)
    section_header(s)
    with st.container(key="analysis_card"):
        render()
