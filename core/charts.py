"""Plotly helpers that imitate the Shiny app's chart styles.

* rbase: base-R graphics look used by the PCA tab (L-shaped axes, no grid,
  grey tick labels, bold centred title) -- base_plot_setup() in pca_module.R.
* gg: ggplot2 theme_minimal look used by Data1 / Data2 (light grid, no axis
  lines, bold left title + grey subtitle, legend at the bottom).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "Arial, 'Helvetica Neue', Helvetica, sans-serif"


def _axis_rbase(**kw) -> dict:
    a = dict(showline=True, linecolor=INK2, linewidth=1, ticks="outside", tickcolor=INK2,
             ticklen=5, tickfont=dict(color=INK2, size=11), title=dict(font=dict(color=INK, size=13)),
             showgrid=False, zeroline=False, mirror=False, automargin=True)
    a.update(kw)
    return a


def rbase(fig: go.Figure, height: int, title: str = "", xlab: str = "", ylab: str = "",
          margin: dict | None = None, **layout) -> go.Figure:
    base = dict(showlegend=False, bargap=0.2)
    base.update(layout)
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, size=12, color=INK),
        title=dict(text=f"<b>{title}</b>" if title else "", x=0.5, xanchor="center", y=0.97,
                   yanchor="top", font=dict(size=14, color=INK)),
        margin=margin or dict(l=60, r=20, t=40 if title else 15, b=50),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT)), **base)
    fig.update_xaxes(**_axis_rbase(title_text=xlab))
    fig.update_yaxes(**_axis_rbase(title_text=ylab))
    return fig


GG_GRID, GG_TICK = "#EBEBEB", "#4D4D4D"          # theme_minimal: grey92 grid, grey30 text


def gg(fig: go.Figure, height: int, title: str = "", subtitle: str = "", xlab: str = "",
       ylab: str = "", legend: bool = False, margin: dict | None = None,
       title_size: float = 13.5, legend_y: float | None = None, title_pad: int = 10,
       **layout) -> go.Figure:
    """ggplot2 theme_minimal(base_size = 13): light major grid, no axis lines or
    ticks, bold title + grey subtitle aligned with the panel, legend at the bottom."""
    t = f"<b>{title}</b>" if title else ""
    if subtitle:
        t += f"<br><span style='font-size:10.5px;color:#595959'>{subtitle}</span>"
    fig.update_layout(            # the title sits just above the panel; automargin makes room for it
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, size=12, color="#1A1A1A"),
        title=dict(text=t, x=0, xanchor="left", xref="paper", y=1, yref="paper", yanchor="bottom",
                   pad=dict(b=title_pad), automargin=True, font=dict(size=title_size, color="#1A1A1A")),
        margin=margin or dict(l=10, r=15, t=12, b=10),
        showlegend=legend,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=legend_y if legend_y is not None else -0.16,
                    yanchor="top", title=None, font=dict(size=11)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT)), **layout)
    ax = dict(showgrid=True, gridcolor=GG_GRID, gridwidth=1, zeroline=False, showline=False, ticks="",
              tickfont=dict(color=GG_TICK, size=11), title=dict(font=dict(color="#1A1A1A", size=12.5)),
              automargin=True)
    fig.update_xaxes(**ax, title_text=xlab)
    fig.update_yaxes(**ax, title_text=ylab)
    return fig


def ptxt(s: str) -> str:
    """Escape text for Plotly labels (Plotly decodes &amp; &lt; &gt; but not &quot;)."""
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def show(fig: go.Figure, key: str | None = None, modebar: bool = False) -> None:
    st.plotly_chart(fig, theme=None, key=key, width="stretch",
                    config={"displayModeBar": modebar, "displaylogo": False, "responsive": True})


def adjust(hex_color: str, alpha: float) -> str:
    """R adjustcolor(col, alpha.f)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def boxplot_stats(x: np.ndarray, coef: float = 1.5) -> dict:
    """grDevices::boxplot.stats: Tukey hinges (fivenum) and 1.5 x hinge-spread whiskers."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    n4 = np.floor((n + 3) / 2) / 2
    d = np.array([1, n4, (n + 1) / 2, n + 1 - n4, n]) - 1
    five = 0.5 * (x[np.floor(d).astype(int)] + x[np.ceil(d).astype(int)])
    iqr = five[3] - five[1]
    inside = x[(x >= five[1] - coef * iqr) & (x <= five[3] + coef * iqr)]
    return {"lower": inside.min(), "q1": five[1], "median": five[2], "q3": five[3], "upper": inside.max()}


# ------------------------------------------------- ggplot2 default axis breaks
def _extended(dmin: float, dmax: float, m: int = 5) -> np.ndarray:
    """labeling::extended() (Talbot, Lin & Hanrahan 2010): ggplot2's default continuous breaks."""
    Q, w, eps = [1, 5, 2, 2.5, 4, 3], (0.25, 0.2, 0.5, 0.05), 1e-10
    n = len(Q)
    if dmax - dmin < eps:
        return np.array([dmin])

    def simplicity(i, j, lmin, lmax, lstep):
        v = 1 if ((lmin % lstep < eps or lstep - lmin % lstep < eps) and lmin <= 0 <= lmax) else 0
        return 1 - i / (n - 1) - j + v

    def coverage(lmin, lmax):
        r = dmax - dmin
        return 1 - 0.5 * ((dmax - lmax) ** 2 + (dmin - lmin) ** 2) / (0.1 * r) ** 2

    def coverage_max(span):
        r = dmax - dmin
        if span > r:
            half = (span - r) / 2
            return 1 - 0.5 * (2 * half ** 2) / (0.1 * r) ** 2
        return 1

    def density(k, lmin, lmax):
        r = (k - 1) / (lmax - lmin)
        rt = (m - 1) / (max(lmax, dmax) - min(dmin, lmin))
        return 2 - max(r / rt, rt / r)

    density_max = lambda k: 2 - (k - 1) / (m - 1) if k >= m else 1
    best, out = -2.0, None
    j = 1
    while j < 50:
        stop = False
        for i, q in enumerate(Q):
            sm = 1 - i / (n - 1) - j + 1
            if w[0] * sm + w[1] + w[2] + w[3] < best:
                stop = True
                break
            k = 2
            while k < 100:
                dm = density_max(k)
                if w[0] * sm + w[1] + w[2] * dm + w[3] < best:
                    break
                delta = (dmax - dmin) / (k + 1) / j / q
                z = int(np.ceil(np.log10(delta)))
                while z < 30:
                    step = j * q * 10.0 ** z
                    cm = coverage_max(step * (k - 1))
                    if w[0] * sm + w[1] * cm + w[2] * dm + w[3] < best:
                        break
                    min_start = int(np.floor(dmax / step) * j - (k - 1) * j)
                    max_start = int(np.ceil(dmin / step) * j)
                    for start in range(min_start, max_start + 1):
                        lmin = start * (step / j)
                        lmax = lmin + step * (k - 1)
                        s = simplicity(i, j, lmin, lmax, step)
                        score = w[0] * s + w[1] * coverage(lmin, lmax) + w[2] * density(k, lmin, lmax) + w[3]
                        if score > best:
                            best, out = score, (lmin, lmax, step)
                    z += 1
                k += 1
        if stop:
            break
        j += 1
    lmin, lmax, step = out
    return np.round(np.arange(lmin, lmax + step / 2, step), 12)


def gg_breaks(rng: list[float]) -> tuple[list[float], list[str]]:
    """ggplot2's breaks for a continuous position scale: extended() on the expanded range,
    labelled like format() in R (same number of decimals for every label)."""
    b = [float(v) for v in _extended(rng[0], rng[1]) if rng[0] - 1e-12 <= v <= rng[1] + 1e-12]
    dec = 0
    for v in b:
        while dec < 8 and abs(round(v, dec) - v) > 1e-9 * max(1.0, abs(v)):
            dec += 1
    return b, [f"{0.0 if abs(v) < 1e-12 else v:.{dec}f}" for v in b]


def gg_axis(fig: go.Figure, axis: str, rng: list[float], **kw) -> None:
    """Set an axis range and ggplot2's default breaks for it."""
    tv, tt = gg_breaks(rng)
    (fig.update_xaxes if axis == "x" else fig.update_yaxes)(range=rng, tickmode="array", tickvals=tv, ticktext=tt, **kw)
