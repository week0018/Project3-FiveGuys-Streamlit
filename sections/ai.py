"""AI tab - port of Project3-Shiny-App/ai_module.R.

Sub-tabs: Ethics (statement + five signatures), What AI did / What we did (per member), Reflection and Contribution (per member). All text lives in
content/ai_content.py; this file only lays it out with the Shiny ai_css styles.
"""
from __future__ import annotations

import html as _html

import streamlit as st

from content import ai_content as C
from core.theme import inject_css
from core.ui import lazy_tabs

TABS = ["Ethics", "What AI did / What we did", "Reflection", "Contribution"]

AI_CSS = """
.ai-root { color: #1F2937; }
.ai-h3 { font-size: 24px; font-weight: 800; margin: 6px 0 10px; line-height: 1.1; color: #1F2937; }
.ai-h4 { font-size: 18px; font-weight: 700; margin: 16px 0 8px; color: #70483C; line-height: 1.1; }
.ai-lead { font-size: 15px; color: #4B5563; line-height: 1.6; margin: 0 0 14px; }
.ai-quote { background: #FAFAFA; border: 1px solid #E5E7EB; border-left: 6px solid #70483C; border-radius: 10px;
  padding: 16px 20px; font-size: 15px; line-height: 1.7; font-style: italic; color: #1F2937; }
.ai-sigs { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; margin-top: 16px; }
.ai-sig { background: #fff; border: 1px solid #E5E7EB; border-radius: 12px; padding: 14px 16px; }
.ai-sig .n { font-weight: 700; margin-bottom: 10px; font-size: 14px; }
.ai-field { margin-top: 10px; }
.ai-field .k { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: #6B7280; }
.ai-line { min-height: 30px; border-bottom: 1.5px solid #9CA3AF; padding: 4px 2px; font-size: 14px; }
.ai-name { font-size: 20px; font-weight: 700; margin: 18px 0 8px; color: #70483C; line-height: 1.1; }
.ai-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 6px 0 14px; }
@media (max-width: 700px) { .ai-grid { grid-template-columns: 1fr; } }
.ai-col { background: #fff; border: 1px solid #E5E7EB; border-radius: 12px; padding: 14px 16px; border-top: 4px solid #F9C63D; }
.ai-col.we { border-top-color: #48945C; }
.ai-col .k { font-weight: 700; margin-bottom: 8px; font-size: 14px; }
.ai-box { min-height: 110px; border: 1px dashed #D1D5DB; border-radius: 8px; padding: 10px; font-size: 14px;
  line-height: 1.6; white-space: pre-wrap; background: #FAFAFA; color: #1F2937; }
.ai-box.empty:before { content: 'To be written by the team'; color: #9CA3AF; }
.ai-member { background: #fff; border: 1px solid #E5E7EB; border-radius: 12px; padding: 14px 18px; margin-bottom: 14px;
  border-left: 6px solid #70483C; }
.ai-member .n { font-weight: 700; margin-bottom: 8px; font-size: 14px; }
/* Shiny tab row: grey labels, the active one brown with a brown underline */
.st-key-analysis_card [data-testid="stTab"] { color: #6B7280; }
.st-key-analysis_card [data-testid="stTab"][aria-selected="true"] { color: #70483C; }
"""


def esc(x) -> str:
    return _html.escape(str(x))


def box(txt: str) -> str:
    """ai_box(): the text, or an empty dashed box with the 'To be written by the team' hint."""
    return f'<div class="ai-box{"" if txt else " empty"}">{esc(txt)}</div>'


def head(title: str, lead: str) -> str:
    return f'<div class="ai-h3">{esc(title)}</div><p class="ai-lead">{esc(lead)}</p>'


def tab_ethics() -> None:
    sigs = "".join(
        f'<div class="ai-sig"><div class="n">{esc(m)}</div><div class="ai-field"><div class="k">Signature</div>'
        f'<div class="ai-line">{esc(C.SIGNATURE[m])}</div></div></div>' for m in C.MEMBERS)
    st.html('<div class="ai-root">'
            + head("Ethics statement",
                   "AI use is allowed in this project. Every member certifies the following statement by signing below.")
            + f'<div class="ai-quote">“{esc(C.STATEMENT)}”</div>'
            + f'<div class="ai-sigs">{sigs}</div></div>')


def tab_summary() -> None:
    out = ['<div class="ai-root">',
           head("AI vs. our own work", "For every member: what AI helped with, and what we did ourselves.")]
    for m in C.MEMBERS:
        s = C.USE.get(m, {})
        out.append(f'<div class="ai-name">{esc(m)}</div><div class="ai-grid">'
                   f'<div class="ai-col"><div class="k">What AI did</div>{box(s.get("ai", ""))}</div>'
                   f'<div class="ai-col we"><div class="k">What we did</div>{box(s.get("we", ""))}</div></div>')
    out.append("</div>")
    st.html("".join(out))


def members(title: str, lead: str, texts: dict) -> None:
    st.html('<div class="ai-root">' + head(title, lead)
            + "".join(f'<div class="ai-member"><div class="n">{esc(m)}</div>{box(texts.get(m, ""))}</div>'
                      for m in C.MEMBERS) + "</div>")


def tab_reflection() -> None:
    members("Reflections",
            "Each member writes one or two paragraphs: what AI helped with, where it failed, and what they learned.",
            C.REFLECTION)


def tab_contribution() -> None:
    members("Individual contributions", "Each member states exactly what they did.", C.CONTRIBUTION)


def render() -> None:
    inject_css(AI_CSS)
    for tab, fn in zip(lazy_tabs(TABS, key="ai_tab"), (tab_ethics, tab_summary, tab_reflection, tab_contribution)):
        if tab.open:
            with tab:
                fn()
