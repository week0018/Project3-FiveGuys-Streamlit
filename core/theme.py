"""Global look of the Data Burger app (ported from the CSS in app.R).

Section modules add their own small CSS (as the Shiny modules do) through
inject_css(); the accent colour of the open section is exposed as --accent.
"""
from __future__ import annotations

import streamlit as st

from .components import COMPONENT_CSS
from .site import ACCENT_INK, BY_ID

BASE_CSS = """
/* ------------------------------------------------------------ page frame */
[data-testid="stMainBlockContainer"], .block-container {
  padding-top: .6rem; padding-bottom: 4rem; max-width: 1440px;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
.stApp a.fg-plain, .stApp a.fg-plain:hover { text-decoration: none; }

/* ------------------------------------------------------------------ header */
.fg-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 6px 16px; border-bottom: 1px solid #E5E7EB;
}
.fg-logo { width: 220px; max-width: 55vw; height: auto; display: block; }
.fg-home {
  background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px;
  padding: 9px 18px; font-weight: 600; font-size: 15px; color: #202124 !important;
  text-decoration: none !important; transition: color .2s, border-color .2s;
}
.fg-home:hover { color: #CC2027 !important; border-color: #CC2027; }

/* ---------------------------------------------------------- burger (both) */
.burger { display: flex; flex-direction: column; align-items: center; position: relative; }
.burger-layer { display: block; width: 100%; height: auto; }
.burger .bun { position: relative; z-index: 10; pointer-events: none; }
.burger .bottom-bun { z-index: 0; }
.burger .ingredient {
  position: relative; display: block; width: 100%; cursor: pointer;
  background: transparent; border: 0; padding: 0; text-decoration: none !important;
  transition: transform .4s ease, opacity .3s ease; outline: none;
}
.burger .cheese { z-index: 4; --shift-x: 110px; --shift-y: -12px; }
.burger .tomato { z-index: 3; --shift-x: 140px; --shift-y: 0px; }
.burger .pickle { z-index: 2; --shift-x: 150px; --shift-y: 12px; }
.burger .patty  { z-index: 1; --shift-x: 120px; --shift-y: 24px; }
.burger .tab-label {
  position: absolute; left: 100%; top: 50%; transform: translateY(-50%);
  margin-left: 20px; font-size: 20px; font-weight: 700; color: #202124;
  white-space: nowrap; opacity: 0; pointer-events: none; transition: opacity .3s ease;
}

/* ------------------------------------------------------ landing (large) */
.burger-stage {
  display: flex; justify-content: center; align-items: flex-start; gap: 24px;
  min-height: 760px; padding: 70px 10px 40px;
}
.burger-wrap { width: 600px; flex: 0 0 600px; display: flex; justify-content: flex-start; padding-left: 40px; }
.burger-large { width: 280px; }
.burger-large .ingredient, .burger-large .bottom-bun { margin-top: -22px; }
.burger-large:hover .ingredient, .burger-large:focus-within .ingredient {
  transform: translate(var(--shift-x), var(--shift-y));
}
.burger-large .ingredient:hover, .burger-large .ingredient:focus-visible {
  transform: translate(calc(var(--shift-x) + 20px), var(--shift-y)) scale(1.04); z-index: 11;
}
.burger-large:hover .tab-label, .burger-large:focus-within .tab-label { opacity: 1; }

.preview-panel { width: 320px; flex: 0 0 320px; position: relative; padding-top: 30px; }
.preview-card {
  display: none; background: #FFFFFF; border: 1px solid #E5E7EB;
  border-top: 5px solid var(--card-accent); border-radius: 16px; padding: 24px;
  box-shadow: 0 8px 30px rgba(0,0,0,.07);
}
.preview-card.hint { display: block; border-top-color: #E5E7EB; color: #6B7280; }
.burger-stage:has(.ingredient:hover) .preview-card.hint,
.burger-stage:has(.ingredient:focus-visible) .preview-card.hint { display: none; }
.burger-stage:has(.ingredient.cheese:hover) #preview-pca,
.burger-stage:has(.ingredient.tomato:hover) #preview-data1,
.burger-stage:has(.ingredient.pickle:hover) #preview-data2,
.burger-stage:has(.ingredient.patty:hover) #preview-ai,
.burger-stage:has(.ingredient.cheese:focus-visible) #preview-pca,
.burger-stage:has(.ingredient.tomato:focus-visible) #preview-data1,
.burger-stage:has(.ingredient.pickle:focus-visible) #preview-data2,
.burger-stage:has(.ingredient.patty:focus-visible) #preview-ai {
  display: block; animation: preview-in .3s ease both;
}
@keyframes preview-in { from { opacity: 0; transform: translateX(-15px); } to { opacity: 1; transform: none; } }
.preview-number { color: #888888; font-size: 12px; font-weight: 700; letter-spacing: 1.2px; }
.preview-card h2 { font-size: 25px; font-weight: 700; margin: 16px 0 12px; padding: 0; line-height: 1.25; }
.preview-description { color: #777777; font-size: 14px; line-height: 1.6; margin: 0; }
.preview-footer { margin-top: 20px; padding-top: 16px; border-top: 1px solid #E5E7EB; font-size: 13px; font-weight: 600; }
.pv-body {
  margin-top: 20px; display: flex; flex-direction: column; gap: 6px; padding: 14px;
  background: #F7F8FA; border: 1px dashed #D1D5DB; border-radius: 10px; color: #1F2937;
}
.pv-head { font-size: 12px; font-weight: 700; color: #6B7280; margin-bottom: 4px; }
.pv-row { display: flex; align-items: center; gap: 8px; font-size: 12px; }
.pv-label { width: 64px; color: #4B5563; flex: none; }
.pv-track { flex: 1; height: 10px; background: #E5E7EB; border-radius: 6px; overflow: hidden; }
.pv-fill { height: 100%; border-radius: 6px; }
.pv-val { width: 44px; text-align: right; font-weight: 700; flex: none; }
.pv-note { margin-top: 6px; font-size: 12px; font-weight: 600; color: var(--card-accent); }
.pv-chips { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
.pv-chips span { font-size: 10.5px; background: #fff; border: 1px solid #E5E7EB; border-radius: 10px; padding: 2px 8px; color: #4B5563; }
.hint-title { font-size: 18px; font-weight: 700; color: #202124; margin: 8px 0 8px; }
.hint-list { display: grid; grid-template-columns: 14px 1fr; gap: 6px 8px; margin-top: 14px; font-size: 13px; }
.hint-dot { width: 12px; height: 12px; border-radius: 50%; margin-top: 3px; }

/* touch screens: no hover, so show the layer names all the time */
@media (hover: none) {
  .burger-large .tab-label { opacity: 1; }
  .burger-large .ingredient { transform: translate(var(--shift-x), var(--shift-y)); }
}
@media (max-width: 1100px) {
  .burger-stage { flex-direction: column; align-items: center; padding-top: 30px; }
  .burger-wrap { width: min(600px, 100%); flex-basis: auto; }
  .preview-panel { width: min(320px, 92%); flex-basis: auto; }
}
@media (max-width: 650px) {
  .burger-wrap { padding-left: 10px; }
  .burger-large { width: 160px; }
  .burger-large .ingredient { --shift-x: 45px !important; --shift-y: 0px !important; }
  .burger-large .ingredient, .burger-large .bottom-bun { margin-top: -10px; }
  .burger-large .tab-label { font-size: 14px; margin-left: 8px; }
}

/* ------------------------------------------------------- sidebar (small) */
[data-testid="stSidebar"] { border-right: 1px solid #E5E7EB; }
[data-testid="stSidebarContent"] { padding-top: .5rem; }
.sidebar-caption { font-size: 11px; color: #888888; text-align: center; letter-spacing: 1px; }
.burger-small { width: 135px; margin: 26px auto 26px 18px; }
.burger-small .ingredient, .burger-small .bottom-bun { margin-top: -10px; }
.burger-small .tab-label { opacity: 1; font-size: 12px; margin-left: 8px; }
.burger-small .ingredient:hover, .burger-small .ingredient:focus-visible { transform: translateX(10px); z-index: 11; }
.burger-small .ingredient.selected { transform: translateX(10px); }
.burger-small .ingredient.selected .tab-label { color: var(--accent-ink); font-weight: 800; }
.burger-small .ingredient:not(.selected) { opacity: .65; }
.burger-small .ingredient:not(.selected):hover { opacity: 1; }

/* -------------------------------------------------------- section header */
.section-number { font-size: 13px; font-weight: 700; letter-spacing: 1px; margin-top: 18px; }
.section-title { font-size: 34px; font-weight: 800; margin: 6px 0 6px; line-height: 1.2; color: #202124; }
.analysis-description { color: #777777; font-size: 15px; margin: 0 0 6px; }
.st-key-analysis_card {
  border: 1px solid #E5E7EB; border-top: 4px solid var(--accent); border-radius: 12px;
  padding: 22px 25px 28px; background: #FFFFFF; margin-top: 14px;
}

/* ------------------------------------------------------- tabs & widgets */
.st-key-analysis_card [role="tablist"] { gap: 22px; border-bottom: 2px solid #E5E7EB; }
.st-key-analysis_card [data-testid="stTab"] { color: #6B7280; }
.st-key-analysis_card [data-testid="stTab"] p { font-weight: 600; font-size: 15px; }
.st-key-analysis_card [data-testid="stTab"]:hover { color: var(--accent-ink); }
.st-key-analysis_card [data-testid="stTab"][aria-selected="true"] { color: var(--accent-ink); }
.st-key-analysis_card .react-aria-SelectionIndicator { background-color: var(--accent) !important; height: 3px; }
/* sliders in the section colour. The built-in fill is a gradient in the global primary
   colour, so the whole rail is painted in the accent and the unfilled part is drawn again
   as an opaque rail-grey bar from the thumb to the right. It is clipped by the slider group,
   which is exactly as wide as the thumb travels, so thumb and value label are never cut. */
.st-key-analysis_card [data-testid="stSlider"] [role="group"] { overflow-x: clip; }
.st-key-analysis_card [data-testid="stSlider"] [role="group"] > div > div:first-child {
  background-image: none !important; background-color: var(--accent) !important;
}
.st-key-analysis_card [data-testid="stSlider"] [role="group"] > div > div[style*="translate"] {
  background-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent-ink);
}
.st-key-analysis_card [data-testid="stSlider"] [role="group"] > div > div[style*="translate"]::before {
  content: ""; position: absolute; left: 50%; top: 50%; transform: translateY(-50%);
  width: 4000px; height: 4px; background: var(--rail, #E5EBF2); pointer-events: none; z-index: -1;
}
.st-key-analysis_card [data-testid="stSliderThumbValue"] p { color: var(--accent-ink); font-weight: 700; }
/* nested tab rows (Data1 02, Finding A/B) are a little smaller */
.st-key-analysis_card [data-testid="stTabPanel"] [data-testid="stTab"] p { font-size: 14px; }
"""


def inject_css(css: str) -> None:
    """Add CSS to the page (st.html with only a <style> tag adds no visible block)."""
    st.html(f"<style>{css}</style>")


def inject_base(section_id: str | None = None) -> None:
    css = BASE_CSS + COMPONENT_CSS
    if section_id:
        s = BY_ID[section_id]
        css += f":root {{ --accent: {s.color}; --accent-ink: {ACCENT_INK[section_id]}; }}"
    inject_css(css)
