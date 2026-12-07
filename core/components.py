"""HTML building blocks shared by the sections (cards, notes, tables, images)."""
from __future__ import annotations

import base64
import html as _html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

COMPONENT_CSS = """
/* Shiny renderTable(striped = TRUE, bordered = TRUE) look */
table.fg-table { width: 100%; border-collapse: collapse; font-size: 13.5px; margin: 4px 0 14px; color: #333; }
table.fg-table th { text-align: left; font-weight: 700; padding: 6px 8px; border-bottom: 2px solid #ddd; }
table.fg-table td { padding: 6px 8px; border-top: 1px solid #ddd; vertical-align: top; }
table.fg-table.bordered th, table.fg-table.bordered td { border: 1px solid #ddd; }
table.fg-table.striped tbody tr:nth-child(odd) { background: #f9f9f9; }
table.fg-table.hover tbody tr:hover { background: #f5f5f5; }
table.fg-table.small td, table.fg-table.small th { padding: 4px 6px; }
table.fg-table td.num, table.fg-table th.num { text-align: right; }
table.fg-table.auto { width: auto; min-width: 50%; }

/* grids of 64 x 64 shoe images drawn like base-R image() */
.shoe-grid { display: grid; gap: 4px 6px; align-items: end; margin: 0 auto; }
.shoe-tile { margin: 0; text-align: center; }
.shoe-tile figcaption { font-weight: 700; font-size: 13px; color: #191919; line-height: 1.25;
  white-space: pre-line; margin-bottom: 4px; }
.shoe-tile img { image-rendering: pixelated; aspect-ratio: 1 / 1; width: 100%; height: auto; display: block; margin: 0 auto; }
"""


def html_table(df: pd.DataFrame, cls: str = "striped bordered", num_cols=(), base: str = "fg-table") -> str:
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{_html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        rows.append("<tr>" + "".join(
            f'<td class="{"num" if c in num_cols else ""}">{_html.escape(str(v))}</td>'
            for c, v in zip(df.columns, r.tolist())) + "</tr>")
    return f'<table class="{base} {cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def table(df: pd.DataFrame, cls: str = "striped bordered", num_cols=(), base: str = "fg-table") -> None:
    st.html(html_table(df, cls, num_cols, base))


# --------------------------------------------------------------- images
def colorize(v: np.ndarray, palette: list[str], lo: float, hi: float) -> np.ndarray:
    """Map values to colours like graphics::image(zlim = c(lo, hi), col = palette)."""
    pal = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in palette], dtype=np.uint8)
    n = len(pal)
    idx = np.floor((np.asarray(v, dtype=float) - lo) / (hi - lo) * n) if hi > lo else np.zeros_like(v)
    idx = np.clip(np.nan_to_num(idx), 0, n - 1).astype(int)
    return pal[idx]


def png_uri(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def shoe_rgb(v: np.ndarray, kind: str, pal: dict) -> np.ndarray:
    """plot_shoe(): 'photo' = grey 0..255, 'diff' = Blue-Red 3 symmetric around 0."""
    m = np.asarray(v, dtype=float).reshape(64, 64)
    if kind == "photo":
        return colorize(np.clip(m, 0, 255), pal["gray256"], 0, 255)
    lim = float(np.abs(m).max()) or 1.0
    return colorize(m, pal["bluered101"], -lim, lim)


def tile(uri: str, title: str = "", style: str = "") -> str:
    cap = f"<figcaption>{_html.escape(title)}</figcaption>" if title else ""
    return f'<figure class="shoe-tile" style="{style}">{cap}<img src="{uri}" alt="{_html.escape(title)}"></figure>'


def grid(tiles: list[str], cols: int, max_width: str = "100%", template: str | None = None) -> str:
    tpl = template or f"repeat({cols}, minmax(0, 1fr))"
    return (f'<div class="shoe-grid" style="grid-template-columns:{tpl};max-width:{max_width};">'
            + "".join(tiles) + "</div>")
