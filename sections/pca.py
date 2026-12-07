"""PCA tab - port of pca_module.R.

Layout follows the Shiny fluidRow/column grid (12 columns), plot heights are the
Shiny plotOutput heights, and every caption reproduces the Shiny text. All
model results come from the precomputed study; only projections, F statistics
and plots are computed here (cached).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import charts, components as cp
from core.charts import INK, INK2, GRID, adjust, boxplot_stats, rbase, show
from core.theme import inject_css
from core.ui import keep_state, lazy_tabs
from logic import pca_calc as pc

CAT_COL = {"Boots": "#70483C", "Sandals": "#F9C63D", "Shoes": "#48945C", "Slippers": "#CC2027"}
CAT_SYM = {"Boots": "circle", "Sandals": "triangle-up", "Shoes": "square", "Slippers": "diamond"}  # pch 16/17/15/18
ENG_COL = ["#7a7a7a", "#CC2027", "#F9C63D", "#48945C", "#70483C"]
HILITE, MUTED = "#CC2027", "#cfd3d8"

PCA_CSS = """
.pca-cap { background:#f7f7f5; border-left:3px solid #F9C63D; padding:10px 14px;
           font-size:13.5px; line-height:1.5; color:#333; margin:4px 0 16px 0; }
.pca-cap p { margin:0 0 6px 0; }
.pca-cap ul { padding-left:18px; margin:0 0 6px 0; }
.pca-cap li { margin: 0; }
.pca-cap-title { font-weight:700; font-size:16px; color:#191919; margin-bottom:8px; }
.pca-lead { color:#555; margin:10px 0 12px 0; font-size: 14.5px; line-height: 1.5; }
.pca-h4 { font-size: 18px; font-weight:700; color:#70483C; margin:26px 0 4px; padding-top:14px; border-top:1px solid #eee; }
.pca-h4.first { border-top:none; padding-top:0; margin-top:10px; }
"""

TABS = ["1. Overview", "2. PC importance & selection", "3. Validation"]


# =============================================================== data & helpers
@st.cache_resource(show_spinner="Loading the PCA model…")
def D() -> pc.PcaData:
    return pc.load()


def pct(x: float, d: int = 1) -> str:
    return pc.pct(x, d)


def caption(title: str, means: str | None = None, so: str | None = None) -> None:
    """caption() in R: grey box with yellow rule (means / ⇒ so). Strings may hold HTML."""
    h = f'<div class="pca-cap"><div class="pca-cap-title">{title}</div>'
    if means:
        h += f"<p><b>Means: </b>{means}</p>"
    if so:
        h += f"<p><b>⇒ </b>{so}</p>"
    st.html(h + "</div>")


def h4(text: str, first: bool = False) -> None:
    st.html(f'<div class="pca-h4{" first" if first else ""}">{text}</div>')


def shoe(v: np.ndarray, kind: str = "photo") -> str:
    return cp.png_uri(cp.shoe_rgb(v, kind, D().pal))


def stats():
    d = D()
    S_MAP, S_RES = d.map_stats, d.results
    return S_MAP, S_RES, d.orig, d.best


# ============================================================ cached figures
@st.cache_data(show_spinner=False)
def fig_scores(cid: int, K: int) -> go.Figure:
    d = D()
    z = pc.project(d.photo(cid), d, K)
    lim = float(np.abs(z).max())
    names = [f"PC{i}" for i in range(1, K + 1)] if K <= 30 else [str(i) for i in range(1, K + 1)]
    fig = go.Figure(go.Bar(x=names, y=z, marker_color=np.where(z >= 0, "#CC2027", "#F9C63D"),
                           marker_line_width=0, hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
    fig.add_hline(y=0, line_color=INK2, line_width=1)
    rbase(fig, 280, f"First {K} PC scores of the selected photo", ylab="Score", bargap=0.2)
    fig.update_yaxes(range=[-lim * 1.1, lim * 1.1])
    fig.update_xaxes(tickangle=-90, tickfont_size=9, showline=False, ticks="")
    return fig


@st.cache_data(show_spinner=False)
def fig_scree() -> go.Figure:
    ve = 100 * D().var_explained[:30]
    fig = go.Figure(go.Bar(x=list(range(1, 31)), y=ve, marker_color="#CC2027", marker_line_width=0,
                           hovertemplate="PC%{x}: %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=1, line_dash="dash", line_color=INK2, line_width=1,
                  annotation_text="1%", annotation_position="right", annotation_font=dict(size=10, color=INK2))
    rbase(fig, 300, "Variance explained by each PC", "Principal component", "Variance explained (%)",
          bargap=0.23)
    fig.update_xaxes(tickmode="linear", dtick=1, tickfont_size=9, showline=False, ticks="")
    return fig


@st.cache_data(show_spinner=False)
def fig_cumvar(K: int) -> go.Figure:
    cv = np.cumsum(D().var_explained) * 100
    n = min(100, len(cv))
    k = min(K, n)
    fig = go.Figure()
    for h in (50, 75):
        fig.add_hline(y=h, line_color=GRID, line_width=1)
    fig.add_trace(go.Scatter(x=np.arange(1, n + 1), y=cv[:n], mode="lines", line=dict(color="#CC2027", width=2.5),
                             hovertemplate="K = %{x}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[k], y=[cv[k - 1]], mode="markers+text", marker=dict(color=INK, size=13),
                             text=[f"<b>K = {k}: {cv[k - 1]:.1f}%</b>"], textposition="bottom center",
                             textfont=dict(size=12, color=INK), hoverinfo="skip"))
    rbase(fig, 300, "Cumulative variance explained", "Number of PCs (K)", "Cumulative variance (%)")
    fig.update_yaxes(range=[0, 104])
    return fig


def _cat_box(z: np.ndarray, cats: np.ndarray, title: str, ylab: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for c, col in CAT_COL.items():
        s = boxplot_stats(z[cats == c])
        fig.add_trace(go.Box(x=[c], q1=[s["q1"]], median=[s["median"]], q3=[s["q3"]],
                             lowerfence=[s["lower"]], upperfence=[s["upper"]], name=c,
                             fillcolor=adjust(col, .35), line=dict(color=col, width=1.5),
                             width=0.6, boxpoints=False, hoverinfo="y"))
    fig.add_hline(y=0, line_color=GRID, line_width=1, layer="below")
    rbase(fig, height, title, ylab=ylab)
    fig.update_xaxes(categoryorder="array", categoryarray=list(CAT_COL))
    return fig


@st.cache_data(show_spinner=False)
def fig_box_full(p: int) -> go.Figure:
    d = D()
    Fp = pc.f_stat(d.Z[:, [p - 1]], d.category)[0]
    return _cat_box(d.Z[:, p - 1], d.category,
                    f"PC{p} scores by category  (variance {pct(d.var_explained[p - 1])}, F = {Fp:.0f})",
                    f"PC{p} score")


@st.cache_data(show_spinner=False)
def fig_box_train(p: int) -> go.Figure:
    s = D().s
    Fr = int(pc.rank_desc(s["F_train"])[p - 1])
    return _cat_box(s["Ztr"][:, p - 1], s["ytr"],
                    f"PC{p}  (variance {pct(s['var_explained'][p - 1])}, F = {s['F_train'][p - 1]:.1f}, "
                    f"F rank {Fr} of 50)", f"PC{p} score")


@st.cache_data(show_spinner=False)
def fig_map2d(choice: str, cid: int) -> go.Figure:
    d = D()
    s = d.s
    S_MAP = d.map_stats
    cols = list(s["best_pair"]) if choice == "best2" else [1, 2]
    acc = S_MAP["acc"].iloc[2 if choice == "best2" else 0]
    mark = pc.study_scores(d.photo(cid), d)
    order = s["score_order"] - 1                                     # R: set.seed(1); sample()
    x, y, cats = s["Ztr"][order, cols[0] - 1], s["Ztr"][order, cols[1] - 1], s["ytr"][order]
    fig = go.Figure()
    fig.add_hline(y=0, line_color=GRID, line_width=1)
    fig.add_vline(x=0, line_color=GRID, line_width=1)
    # one trace with per-point colours keeps R's random draw order; legend via dummy traces
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", showlegend=False, customdata=cats,
        marker=dict(size=5.5, color=[adjust(CAT_COL[c], .6) for c in cats],
                    symbol=[CAT_SYM[c] for c in cats], line_width=0),
        hovertemplate="%{customdata}<extra></extra>"))
    for c, col in CAT_COL.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=c,
                                 marker=dict(size=9, color=col, symbol=CAT_SYM[c])))
    mx, my = mark[cols[0] - 1], mark[cols[1] - 1]
    fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers+text", showlegend=False,
                             marker=dict(symbol="asterisk-open", size=20, color=INK, line=dict(width=3, color=INK)),
                             text=["<b>Selected photo</b>"], textposition="top center",
                             textfont=dict(color=INK, size=12), hoverinfo="skip"))
    rbase(fig, 390, f"PC{cols[0]} × PC{cols[1]}  (matching accuracy {pct(acc)})",
          f"PC{cols[0]} score", f"PC{cols[1]} score", showlegend=True,
          legend=dict(x=1, xanchor="right", y=1, yanchor="top", bgcolor="rgba(255,255,255,0)",
                      font=dict(size=11)))
    return fig


@st.cache_data(show_spinner=False)
def fig_map3d(choice: str, cid: int) -> go.Figure:
    d = D()
    s = d.s
    cols = {"best3": list(s["best_triple"]), "second3": list(s["second_triple"])}.get(choice, [1, 2, 3])
    Z3 = s["Ztr"][:, [c - 1 for c in cols]]
    mark = pc.study_scores(d.photo(cid), d)[[c - 1 for c in cols]]
    labs = [f"PC{c}" for c in cols]
    fig = go.Figure()
    for c, col in CAT_COL.items():
        k = s["ytr"] == c
        fig.add_trace(go.Scatter3d(x=Z3[k, 0], y=Z3[k, 1], z=Z3[k, 2], mode="markers", name=c,
                                   marker=dict(size=1.6, color=col, opacity=0.9),
                                   hovertemplate=f"{c}<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[mark[0]], y=[mark[1]], z=[mark[2]], mode="markers", name="Selected photo",
                               marker=dict(size=6, color=INK, symbol="diamond-open")))
    fig.update_layout(height=390, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(itemsizing="constant", y=0.88, yanchor="top"),
                      paper_bgcolor="white", font=dict(family=charts.FONT, size=12),
                      scene=dict(aspectmode="cube", camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
                                 xaxis_title=labs[0], yaxis_title=labs[1], zaxis_title=labs[2]))
    return fig


@st.cache_data(show_spinner=False)
def fig_map_stats() -> go.Figure:
    S_MAP = D().map_stats
    order = [0, 2, 1, 4, 3]
    ms = S_MAP.iloc[order].reset_index(drop=True)
    best = int(np.argmax(S_MAP["acc"].to_numpy()))
    is_best = [o == best for o in order]
    labs = ["PC1-PC2", f"Best pair<br>{ms['map'][1]}", "PC1-PC2-PC3",
            f"2nd best triple<br>{ms['map'][3]}", f"Best triple<br>{ms['map'][4]}"]
    acc, se = 100 * ms["acc"], 100 * ms["se"]
    fig = go.Figure(go.Bar(x=labs, y=acc, marker_color=[HILITE if b else MUTED for b in is_best],
                           marker_line_width=0, error_y=dict(type="data", array=se, color=INK2, thickness=1, width=4),
                           hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    for i, (a, b) in enumerate(zip(acc, is_best)):
        fig.add_annotation(x=labs[i], y=a + 4, text=f"<b>{a:.1f}%</b>" if b else f"{a:.1f}%", showarrow=False,
                           font=dict(size=12, color=INK), yanchor="bottom")
    fig.add_vline(x=1.5, line_color=GRID, line_width=2)
    fig.add_hline(y=25, line_dash="dash", line_color=INK2, line_width=1,
                  annotation_text="chance", annotation_position="top right", annotation_font=dict(size=10, color=INK2))
    for x, t in ((0.5, "2D"), (3, "3D")):
        fig.add_annotation(x=x, y=69, text=t, showarrow=False, font=dict(size=11, color=INK2), yanchor="top")
    rbase(fig, 300, "Accuracy using only the map's axes", ylab="Matching accuracy (%)", bargap=0.17)
    fig.update_yaxes(range=[0, 70])
    fig.update_xaxes(showline=False, ticks="", tickfont=dict(size=11, color=INK2))
    return fig


@st.cache_data(show_spinner=False)
def fig_var_vs_f() -> go.Figure:
    s = D().s
    n = 30
    ve, Fv = 100 * s["var_explained"][:n], s["F_train"][:n]
    hi = set((np.argsort(-Fv, kind="stable")[:6] + 1).tolist())
    x = list(range(1, n + 1))
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        subplot_titles=["<b>Ranked by variance (what PCA maximises)</b>",
                                        "<b>Ranked by separating power (F between categories)</b>"])
    fig.add_trace(go.Bar(x=x, y=ve, marker_color="#F3B6B8", marker_line_width=0,
                         hovertemplate="PC%{x}: %{y:.2f}%<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(x=x, y=Fv, marker_color=["#CC2027" if i in hi else "#F3B6B8" for i in x],
                         marker_line_width=0, hovertemplate="PC%{x}: F = %{y:.1f}<extra></extra>"), 2, 1)
    for i in sorted(hi):
        fig.add_annotation(x=i, y=Fv[i - 1], text=f"<b>PC{i}</b>", showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=INK), row=2, col=1)
    fig.add_annotation(x=1, xref="x2 domain", y=1, yref="y2 domain", showarrow=False, xanchor="right",
                       yanchor="top", text="<span style='color:#CC2027'>■</span> six largest F",
                       font=dict(size=11, color=INK))
    rbase(fig, 420, margin=dict(l=60, r=20, t=40, b=50), bargap=0.23)
    fig.update_xaxes(showticklabels=False, showline=False, ticks="", row=1, col=1)
    fig.update_xaxes(tickmode="linear", dtick=1, tickfont_size=9, showline=False, ticks="",
                     title_text="Principal component (training PCA)", row=2, col=1)
    fig.update_yaxes(title_text="Variance (%)", row=1, col=1)
    fig.update_yaxes(title_text="F statistic", row=2, col=1)
    fig.update_annotations(selector=dict(text="<b>Ranked by variance (what PCA maximises)</b>"),
                           font=dict(size=14, color=INK))
    fig.update_annotations(selector=dict(text="<b>Ranked by separating power (F between categories)</b>"),
                           font=dict(size=14, color=INK))
    return fig


@st.cache_data(show_spinner=False)
def fig_rank_rank() -> go.Figure:
    s = D().s
    n = 50
    fr = pc.rank_desc(s["F_train"][:n])
    x = np.arange(1, n + 1)
    gap = x - fr
    col = np.where(gap >= 5, "#CC2027", np.where(gap <= -5, "#F9C63D", "#bdbdbd"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 51], y=[0, 51], mode="lines", line=dict(dash="dash", color=INK2, width=1),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=fr, mode="markers", marker=dict(size=9, color=col),
                             customdata=np.stack([x, fr], 1),
                             hovertemplate="PC%{customdata[0]}: variance rank %{x}, F rank %{y}<extra></extra>"))
    lab = sorted(set([2, 6, 15] + (np.where(np.abs(gap) >= 15)[0] + 1).tolist()))
    for i in lab:
        fig.add_annotation(x=i, y=fr[i - 1], text=f"PC{i}", showarrow=False, xanchor="left", xshift=7,
                           font=dict(size=10, color=INK))
    for j, (t, c) in enumerate([("separates better than its variance rank", "#CC2027"),
                                ("separates worse than its variance rank", "#F9C63D"),
                                ("about the same", "#bdbdbd")]):
        fig.add_annotation(x=1, xref="paper", y=1 - j * 0.06, yref="paper", xanchor="right", showarrow=False,
                           text=f"<span style='color:{c}'>●</span> {t}", font=dict(size=10.5, color=INK))
    rbase(fig, 360, "Variance rank vs F rank", "Variance rank (1 = most variance)", "F rank (1 = best separation)")
    fig.update_xaxes(range=[0, 51])
    fig.update_yaxes(range=[51, 0])
    return fig


@st.cache_data(show_spinner=False)
def fig_engine_bars() -> go.Figure:
    r = D().results
    best = int(np.argmax(r["train_acc"].to_numpy()))
    col = [HILITE if i == best else MUTED for i in range(len(r))]
    fig = go.Figure(go.Bar(y=r["engine"][::-1], x=100 * r["train_acc"][::-1], orientation="h",
                           marker_color=col[::-1], marker_line_width=0,
                           text=[f"{100 * a:.1f}%  ({n} PCs)" for a, n in zip(r["train_acc"][::-1], r["n_pc"][::-1])],
                           textposition="outside", textfont=dict(size=11, color=INK), cliponaxis=False,
                           hoverinfo="skip"))
    rbase(fig, 300, "Five engines, training photos only", "Matching accuracy on training photos (%)",
          margin=dict(l=10, r=30, t=40, b=50), bargap=0.2)
    fig.update_xaxes(range=[0, 90])
    fig.update_yaxes(showline=False, ticks="", tickfont=dict(size=11, color=INK2))
    return fig


@st.cache_data(show_spinner=False)
def fig_forward() -> go.Figure:
    d = D()
    fc, path = d.fwd_curve, d.s["fwd_path"]
    k5 = int(d.results["n_pc"].iloc[4])
    names = [f"PC{p}" for p in path]
    y = 100 * fc["mean"].to_numpy()
    fig = go.Figure(go.Bar(x=names, y=y, marker_color=["#70483C" if k <= k5 else "#CDB8B0" for k in fc["K"]],
                           marker_line_width=0, hovertemplate="step %{customdata}: +%{x} → %{y:.1f}%<extra></extra>",
                           customdata=fc["K"]))
    fig.add_hline(y=100 * d.orig["train_acc"], line_dash="dot", line_color=INK2, line_width=1.2)
    for i in (0, 2, k5 - 1):
        fig.add_annotation(x=names[i], y=y[i], text=f"{y[i]:.1f}", showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=INK))
    legend = ("<span style='color:#70483C'>■</span> kept (first %d)    <span style='color:#CDB8B0'>■</span> "
              "tried, not kept    <span style='color:#666'>┄</span> original app") % k5
    fig.add_annotation(x=0.5, xref="paper", y=1.0, yref="paper", text=legend, showarrow=False, yanchor="top",
                       font=dict(size=10.5, color=INK))
    rbase(fig, 300, "Forward selection: PCs in the order they were added", ylab="Accuracy after adding (%)",
          bargap=0.2)
    fig.update_yaxes(range=[0, 100])
    fig.update_xaxes(tickangle=-90, tickfont_size=9, showline=False, ticks="")
    return fig


@st.cache_data(show_spinner=False)
def fig_split() -> go.Figure:
    fig = go.Figure()
    shapes = [(0, 2000, 2.3, 2.85, "#e6e6e6"), (0, 1600, 1.3, 1.85, "#F3B6B8"), (1600, 2000, 1.3, 1.85, "#F9C63D")]
    for x0, x1, y0, y1, c in shapes:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=c, line=dict(color="white", width=2))
    for x, y, t, c, b in [(1000, 2.575, "2,000 photos, 500 per category", INK, False),
                          (800, 1.575, "training: 1,600", INK, True), (1800, 1.575, "test: 400", "white", True)]:
        fig.add_annotation(x=x, y=y, text=f"<b>{t}</b>" if b else t, showarrow=False, font=dict(size=12, color=c))
    for x in (800, 1800):
        fig.add_annotation(x=x, y=1.9, ax=1000, ay=2.25, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=INK2, text="")
    rbase(fig, 190, "2,000 catalogue photos", margin=dict(l=10, r=10, t=35, b=5))
    fig.update_xaxes(range=[-20, 2020], visible=False)
    fig.update_yaxes(range=[1.2, 3], visible=False)
    return fig


@st.cache_data(show_spinner=False)
def fig_test_dots() -> go.Figure:
    d = D()
    r = d.results
    n = len(r)
    yy = list(range(n, 0, -1))
    fig = go.Figure()
    for v in range(65, 86, 5):
        fig.add_vline(x=v, line_color=GRID, line_width=1, layer="below")
    fig.add_vline(x=100 * d.orig["test_acc"], line_dash="dash", line_color=INK2, line_width=1)
    for i in range(n):
        fig.add_trace(go.Scatter(x=[100 * r["lo"][i], 100 * r["hi"][i]], y=[yy[i]] * 2, mode="lines",
                                 line=dict(color=adjust(ENG_COL[i], .45), width=4), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=100 * r["train_acc"], y=yy, mode="markers",
                             marker=dict(symbol="diamond-open", size=11, color=INK2, line=dict(width=1.5)),
                             hovertemplate="training %{x:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=100 * r["test_acc"], y=yy, mode="markers+text",
                             marker=dict(size=17, color=ENG_COL, line=dict(color="white", width=2)),
                             text=[f"<b>{100 * a:.1f}</b>" for a in r["test_acc"]], textposition="top center",
                             textfont=dict(size=11, color=INK),
                             customdata=np.stack([100 * r["lo"], 100 * r["hi"]], 1),
                             hovertemplate="test %{x:.1f}% (95% CI %{customdata[0]:.1f}–%{customdata[1]:.1f})<extra></extra>"))
    leg = ("<span style='color:#191919'>●</span> test accuracy<br><span style='color:rgba(25,25,25,.45)'>━</span> "
           "95% interval<br><span style='color:#666'>◇</span> training accuracy")
    fig.add_annotation(x=1, xref="paper", y=1, yref="paper", xanchor="right", yanchor="top", align="left",
                       text=leg, showarrow=False, font=dict(size=10.5, color=INK))
    rbase(fig, 320, "Accuracy on 400 unseen test photos", "Accuracy (%)", margin=dict(l=10, r=20, t=40, b=50))
    fig.update_xaxes(range=[65, 85], dtick=5)
    fig.update_yaxes(range=[0.5, n + 0.5], tickmode="array", tickvals=yy, ticktext=list(r["engine"]),
                     showline=True, ticks="", tickfont=dict(size=11, color=INK2))
    return fig


@st.cache_data(show_spinner=False)
def fig_confusion(engine: str) -> go.Figure:
    d = D()
    s = d.s
    eng = list(s["engines"])
    names = [d.orig["engine"], engine]
    seq = d.pal["seq100"]
    scale = [[i / (len(seq) - 1), c] for i, c in enumerate(seq)]
    titles = [f"<b>{nm}  ({pct(np.mean(s['preds'][:, eng.index(nm)] == s['yte']))})</b>" for nm in names]
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles, horizontal_spacing=0.17)
    cats = pc.CATS
    for j, nm in enumerate(names, start=1):
        M = pc.confusion(s["yte"], s["preds"][:, eng.index(nm)])
        fig.add_trace(go.Heatmap(z=M, x=cats, y=cats, zmin=0, zmax=100, colorscale=scale, showscale=False,
                                 xgap=0, ygap=0, hovertemplate="true %{y}, predicted %{x}: %{z}<extra></extra>"),
                      1, j)
        for a in range(4):
            for b in range(4):
                v = int(M[a, b])
                fig.add_annotation(x=cats[b], y=cats[a], text=f"<b>{v}</b>", showarrow=False,
                                   font=dict(size=12, color="white" if v > 50 else INK), row=1, col=j)
        fig.update_xaxes(title_text="Predicted", row=1, col=j)
        fig.update_yaxes(autorange="reversed", title_text="True category", row=1, col=j)
    rbase(fig, 330, margin=dict(l=10, r=10, t=45, b=50))
    fig.update_xaxes(showline=False, ticks="", tickfont=dict(size=11, color=INK2))
    fig.update_yaxes(showline=False, ticks="", tickfont=dict(size=11, color=INK2))
    fig.update_annotations(selector=dict(text=titles[0]), font=dict(size=13, color=INK))
    fig.update_annotations(selector=dict(text=titles[1]), font=dict(size=13, color=INK))
    return fig


@st.cache_data(show_spinner=False)
def fig_agree(engine: str) -> go.Figure:
    c = pc.flips(D(), engine)["counts"]
    labels = list(c)[::-1]
    vals = [c[k] for k in labels]
    colors = {"Both right": "#bdbdbd", "Fixed by new": "#70483C", "Broken by new": "#F9C63D", "Both wrong": "#7a7a7a"}
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker_color=[colors[k] for k in labels],
                           marker_line_width=0, text=vals, textposition="outside", cliponaxis=False,
                           textfont=dict(size=12, color=INK), hoverinfo="skip"))
    rbase(fig, 250, "Original vs chosen engine", "Test photos", margin=dict(l=10, r=30, t=40, b=50), bargap=0.2)
    fig.update_xaxes(range=[0, max(vals) * 1.15])
    fig.update_yaxes(showline=False, ticks="", tickfont=dict(size=11.5, color=INK2))
    return fig


# ------------------------------------------------------------ image blocks
@st.cache_data(show_spinner=False)
def img_eigenshoes() -> str:
    d = D()
    tiles = [cp.tile(shoe(d.V[:, i], "diff"), f"PC{i + 1} ({pct(d.var_explained[i])})") for i in range(8)]
    return cp.grid(tiles, 4, "620px")


@st.cache_data(show_spinner=False)
def img_selected(cid: int) -> dict:
    d = D()
    x = d.photo(cid)
    cat = d.category[cid - 1]
    rebuild = [cp.tile(shoe(pc.rebuild(pc.project(x, d, K), d)), f"K = {K}") for K in (1, 3, 5, 20)]
    return {"sel": cp.grid([cp.tile(shoe(x), f"Selected photo: id {cid} ({cat})")], 1, "210px"),
            "avg": cp.grid([cp.tile(shoe(d.x_bar), "Average shoe")], 1, "210px"),
            "diff": cp.grid([cp.tile(shoe(x - d.x_bar, "diff"), "Photo − average shoe")], 1, "210px"),
            "rebuild": cp.grid(rebuild, 4, "760px")}


@st.cache_data(show_spinner=False)
def img_extremes(p: int) -> str:
    d = D()
    low, high = pc.extremes(d, p)
    tiles = [cp.tile(shoe(d.V[:, p - 1], "diff"), f"PC{p} eigenshoe", "grid-row: span 2; align-self: center;")]
    for i in list(low) + list(high):
        tag = "low" if i in set(low) else "high"
        tiles.append(cp.tile(shoe(d.photo(int(d.id[i]))), f"{tag}: {d.category[i]}\n{round(d.Z[i, p - 1]):.0f}"))
    return cp.grid(tiles, 6, "760px", template="1.4fr repeat(5, minmax(0, 1fr))")


@st.cache_data(show_spinner=False)
def img_study_eigen(p: int) -> str:
    return cp.grid([cp.tile(shoe(D().s["V"][:, p - 1], "diff"), f"PC{p} eigenshoe")], 1, "170px")


@st.cache_data(show_spinner=False)
def img_flips(engine: str) -> str:
    d = D()
    f = pc.flips(d, engine)
    s = d.s
    tiles = []
    for kind, label in (("fixed", "FIXED"), ("broken", "BROKEN")):
        v = f["picks"][kind]
        for j in range(6):
            if j >= len(v):
                tiles.append('<figure class="shoe-tile"></figure>')
                continue
            i = int(v[j])
            tid = int(s["test_id"][i])
            tiles.append(cp.tile(shoe(d.photo(tid)), f"{label}  id {tid}\ntrue: {s['yte'][i]}\n{f['old'][i]} → {f['new'][i]}"))
    return cp.grid(tiles, 6, "900px")


# ===================================================================== tabs
def tab_overview() -> None:
    d = D()
    c1, c2, c3 = st.columns([3, 4, 5], gap="medium")
    c1.number_input("Catalogue photo id (1-2000)", min_value=1, max_value=2000, step=1, key="pca_id")
    c2.slider("Number of PCs (K)", 1, 100, key="pca_K")
    c3.html('<p class="pca-lead">Pick any catalogue photo. Every plot on this page follows it.</p>')
    cid, K = int(st.session_state.pca_id), int(st.session_state.pca_K)
    img = img_selected(cid)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.html(img["sel"])
    with c2:
        st.html(img["avg"])
        caption("Average shoe (x̄)",
                means="the pixel-by-pixel mean of all 2,000 catalogue photos. Dark pixels are covered by most shoes; "
                      "the blurry rim is where shoes disagree in shape.",
                so="PCA describes every shoe by how it differs from this average, so the average is subtracted "
                   "first. New photos subtract the same catalogue average.")
    with c3:
        st.html(img["diff"])
        caption("Difference image (x − x̄)",
                means="the selected photo minus the average shoe. Red = the photo is brighter than average there, "
                      "blue = darker, white = no difference.",
                so="this difference, 4,096 numbers long, is what PCA compresses into a few scores.")

    c1, c2 = st.columns([8, 4], gap="medium")
    c1.html(img_eigenshoes())
    with c2:
        caption("Eigenshoes: the first eight PCs",
                means="each PC drawn as a 64 × 64 image with the share of variance it explains. A photo scores high "
                      "on a PC when it is brighter than average where the eigenshoe is red and darker where it is "
                      "blue. The sign of a PC is arbitrary, so high and low only mean opposite ends.",
                so="PC1 mostly follows how dark and large the shoe body is; PC2 contrasts the tall ankle area with "
                   "the flat toe area, i.e. shoe height. These are our interpretations, not something PCA guarantees.")

    c1, c2 = st.columns([8, 4], gap="medium")
    with c1:
        show(fig_scores(cid, K))
    with c2:
        caption("PC scores of the selected photo",
                means="score k = eigenshoe k · (x − x̄). A long bar means that eigenshoe is a large part of the "
                      "photo; the sign says which end of the PC it sits on.",
                so="the search compares these K numbers instead of 4,096 pixels: the catalogue shoes with the "
                   "closest scores are the matches.")

    c1, c2 = st.columns([8, 4], gap="medium")
    c1.html(img["rebuild"])
    with c2:
        caption("Rebuilding the photo from its scores",
                means="average shoe + Σ score × eigenshoe, using the first 1, 3, 5 and 20 PCs. The outline appears "
                      "within a few PCs; laces, textures and logos need many more.",
                so="a small K keeps the overall shape, which is what matching needs. Fine detail is mostly "
                   "ignored by the search.")

    ve = d.var_explained
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show(fig_scree())
        caption("Variance of each PC",
                means=f"PC1 alone explains {pct(ve[0])} of the pixel variance and PC2 {pct(ve[1])}; from PC12 on, "
                      "each PC adds less than 1%.",
                so="PCA ranks PCs by how much the photos vary along them. That is not the same as how well a PC "
                   "separates boots, sandals, shoes and slippers. Part 2 measures that second kind of importance.")
    with c2:
        show(fig_cumvar(K))
        caption("Cumulative variance",
                means=f"the total variance kept by the first K PCs; the dot is K = {K}, which keeps "
                      f"{pct(ve[:K].sum())}. 50 PCs keep {pct(ve[:50].sum())}.",
                so=f"K = 20 keeps {pct(ve[:20].sum())} of the variance with 0.5% of the original 4,096 numbers. "
                   "Keeping more variance does not always mean better matching (see Part 2).")

    h4("What does one PC capture?")
    c1, c2 = st.columns([8, 4], gap="medium")
    with c2:
        st.selectbox("Principal component", list(range(1, 21)), format_func=lambda i: f"PC{i}", key="pca_pc_meaning")
        caption("Shoes at the two ends of one PC",
                means="the eigenshoe, the five catalogue shoes with the lowest score (top row) and the five with "
                      "the highest (bottom row). Whatever changes between the rows is what this PC measures.",
                so="this is how we name a PC (for example PC2 = height). Names are read off the pictures; PCA "
                   "itself only gives a direction.")
    p = int(st.session_state.pca_pc_meaning)
    c1.html(img_extremes(p))

    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        show(fig_box_full(p))
    with c2:
        caption("Scores of this PC by category",
                means="boxes at different heights mean this PC tells those categories apart; boxes at the same "
                      "height mean it does not.",
                so="some low-variance PCs separate categories better than high-variance ones. Part 2 turns this "
                   "into a number.")


def tab_selection() -> None:
    d = D()
    s = d.s
    S_MAP, S_RES, S_ORIG, _ = stats()
    S_PAIR, S_TRI, S_TRI2 = S_MAP["map"][2], S_MAP["map"][3], S_MAP["map"][4]
    acc = S_MAP["acc"]
    cid = int(st.session_state.pca_id)
    st.html('<p class="pca-lead">From here on, PCA is refitted on 1,600 training photos only. The other 400 photos '
            "are locked away for Part 3. Matching accuracy below = how often a photo's five closest training shoes "
            "vote for its true category.</p>")
    h4("2D vs 3D score map", first=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        labels2 = {"top2": "PC1-PC2", "best2": f"Best pair ({S_PAIR})"}
        st.radio("2D map", list(labels2), format_func=labels2.get, horizontal=True, key="pca_map2d",
                 label_visibility="collapsed")
        show(fig_map2d(st.session_state.pca_map2d, cid))
        caption("2D score map",
                means="the 1,600 training photos on two PCs. On PC1 × PC2 boots separate along PC2, but sandals, "
                      "shoes and slippers pile on top of each other.",
                so=f"PC1 and PC2 hold {pct(S_MAP['variance'][0])} of the variance, yet they give only {pct(acc[0])} "
                   f"matching accuracy. The best pair ({S_PAIR}) holds far less variance and still does better "
                   f"({pct(acc[2])}).")
    with c2:
        labels3 = {"top3": "PC1-PC2-PC3", "second3": f"2nd best ({S_TRI2})", "best3": f"Best ({S_TRI})"}
        st.radio("3D map", list(labels3), format_func=labels3.get, horizontal=True, key="pca_map3d",
                 label_visibility="collapsed")
        show(fig_map3d(st.session_state.pca_map3d, cid), modebar=True)
        caption("3D score map (drag to rotate)",
                means="the same photos with a third PC as depth; the black diamond is the selected photo from "
                      "Part 1. PC3 lifts shoes (white soles, laces) away from boots, a split that PC1 and PC2 alone "
                      "cannot show.",
                so=f"adding PC3 raises matching accuracy from {pct(acc[0])} to {pct(acc[1])}. The best triple "
                   f"({S_TRI}) reaches {pct(acc[3])}; the best triple that keeps PC1 ({S_TRI2}) is close behind at "
                   f"{pct(acc[4])}.")

    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        show(fig_map_stats())
    with c2:
        caption("Which map separates the categories best?",
                means="matching accuracy using only the map's axes (± 1 standard error; dashed line = 25% chance). "
                      "The best pair and the two best triples were searched over all pairs and triples of PC1-PC20.",
                so=f"3D beats 2D. Both top triples keep PC2 (height) and add one axis that splits shoes from "
                   f"slippers (PC6 or PC4). {S_TRI} wins without PC1; {S_TRI2} keeps PC1 and is only "
                   f"{100 * (acc[3] - acc[4]):.1f} points behind, so PC1 is not useless, just mostly repeating "
                   "PC2's boots split.")

    h4("Variance vs separating power")
    c1, c2 = st.columns([8, 4], gap="medium")
    with c1:
        show(fig_var_vs_f())
    with c2:
        caption("Two ways to rank a PC",
                means="top: share of variance per PC (what PCA maximises). Bottom: F = (variance between category "
                      "means) ÷ (variance within categories). A large F means the four categories sit at clearly "
                      "different places on that PC.",
                so=f"the rankings disagree. PC2 has the highest F ({s['F_train'][1]:.0f}), well above PC1 "
                   f"({s['F_train'][0]:.0f}). PC6 (F = 62) outranks PC4 and PC5, and PC15 (F = 32) outranks PC5 "
                   "and PC7-PC14.")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show(fig_rank_rank())
    with c2:
        caption("Variance rank vs F rank",
                means="each of the first 50 PCs placed by its variance rank and its F rank. Red points above the "
                      "dashed diagonal separate categories better than their variance suggests; yellow points below "
                      "it carry more variance than category information.",
                so="this is the dilemma in one picture: choosing PCs by variance keeps the most information about "
                   "the photos, but not necessarily the most information about the category.")

    h4("One PC up close")
    c1, c2, c3 = st.columns([3, 5, 4], gap="medium")
    with c1:
        st.selectbox("Principal component (training PCA)", list(range(1, 51)), format_func=lambda i: f"PC{i}",
                     key="pca_pc_box")
        pb = int(st.session_state.pca_pc_box)
        st.html(img_study_eigen(pb))
    with c2:
        show(fig_box_train(pb))
    with c3:
        caption("One PC, all four categories",
                means="the chosen PC's eigenshoe and its training scores by category. Compare PC6 (small variance, "
                      "large F) with PC5 (larger variance, small F).",
                so="PC6 contrasts sleek lace-up shoes with bulky, fluffy slippers, so it splits shoes from slippers "
                   "even though it explains little variance.")

    h4("Which PCs should the search use?")
    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        show(fig_engine_bars())
    with c2:
        caption("Five ways to choose the PCs",
                means="<ul><li><b>1</b>: the Project 2 app, the first 20 PCs as they are.</li>"
                      "<li><b>2</b>: the first K PCs, with K picked by accuracy.</li>"
                      "<li><b>3</b>: the first K PCs, whitened (each score ÷ its standard deviation), so later PCs "
                      "count as much as PC1.</li>"
                      "<li><b>4</b>: the K PCs with the largest F, whitened.</li>"
                      "<li><b>5</b>: forward selection: start empty and keep adding the PC that raises accuracy "
                      "most, whitened.</li></ul>",
                so=f"choosing K alone changes little (2 vs 1). Whitening helps (3), and choosing PCs by how well "
                   f"they separate categories helps most (5: {pct(S_RES['train_acc'][4])} vs "
                   f"{pct(S_RES['train_acc'][0])}). All of this used only the training photos; Part 3 checks it on "
                   "unseen photos.")
    fp = s["fwd_path"]
    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        show(fig_forward())
    with c2:
        caption("Which PCs did forward selection pick?",
                means=f"the order in which PCs were added and the accuracy after each step; darker bars are the "
                      f"{int(S_RES['n_pc'][4])} PCs kept. It starts with PC{fp[0]}, PC{fp[1]} and PC{fp[2]}, the "
                      f"same PCs that make the best map, and adds PC1 only at step {int(np.where(fp == 1)[0][0]) + 1}.",
                so="the PC with the most variance is not the first one a category-focused search would choose.")


def tab_validation() -> None:
    d = D()
    s = d.s
    _, S_RES, S_ORIG, S_BEST = stats()
    h4("Test design", first=True)
    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        show(fig_split())
    with c2:
        caption("How the 2,000 photos were used",
                means="400 photos (100 per category, seed 2026) were set aside before anything else. PCA and every "
                      "choice in Part 2 used only the other 1,600.",
                so="each engine then searched the 1,600 training photos once for each test photo, so the test "
                   "score is an honest estimate for new photos.")
    c1, c2 = st.columns([5, 7], gap="medium")
    with c1:
        rows = []
        for nm, y in (("Training", s["ytr"]), ("Test", s["yte"])):
            cnt = [int(np.sum(y == c)) for c in pc.CATS]
            rows.append([nm] + cnt + [sum(cnt)])
        cp.table(pd.DataFrame(rows, columns=["Set"] + pc.CATS + ["Total"]),
                 num_cols=pc.CATS + ["Total"])
    with c2:
        caption("Why 400 test photos?",
                means="accuracy measured on n photos has a standard error of about √(p(1−p)/n). Near 75% accuracy, "
                      "n = 400 gives a 95% interval of about ±4 percentage points; n = 200 would give about ±6.",
                so="20% for testing keeps the interval usable and leaves 400 photos per category for the catalogue "
                   "the search runs on.")

    h4("Results on 400 unseen photos")
    c1, c2 = st.columns([8, 4], gap="medium")
    with c1:
        show(fig_test_dots())
    with c2:
        caption("Test accuracy of each engine",
                means="filled dot = accuracy on the test photos, line = 95% interval, open diamond = training "
                      "accuracy from Part 2. The dashed line is the original app.",
                so=f"{S_BEST['engine']} scores {pct(S_BEST['test_acc'])} against {pct(S_ORIG['test_acc'])} for the "
                   f"original (+{100 * (S_BEST['test_acc'] - S_ORIG['test_acc']):.1f} points, McNemar p = "
                   f"{S_BEST['p_vs_original']:.3f}). Training and test rank the engines almost identically.")
    c1, c2 = st.columns([8, 4], gap="medium")
    with c1:
        r = S_RES
        tt = pd.DataFrame({
            "Engine": r["engine"], "PCs used": r["pcs"], "Training": [pct(x) for x in r["train_acc"]],
            "Test": [f"{pct(a)}  ({pct(lo, 0)}-{pct(hi, 0)})" for a, lo, hi in zip(r["test_acc"], r["lo"], r["hi"])],
            "p vs 1": ["" if pd.isna(p) else f"{p:.3f}" for p in r["p_vs_original"]]})
        cp.table(tt, cls="striped bordered small")
    with c2:
        caption("A note on the p-values",
                means="p compares each engine with the original on the photos where the two disagree (McNemar's "
                      "test).",
                so="four engines were compared with the original, so one may look better by luck. After a "
                   "Bonferroni correction (p < 0.0125) engine 5's gain is suggestive rather than proven.")

    h4("Where the engines disagree")
    c1, c2 = st.columns([4, 8], gap="medium")
    with c1:
        st.selectbox("Compare the original with", list(S_RES["engine"][1:]), key="pca_cmp_engine")
        caption("Confusion matrices",
                means="rows = true category, columns = predicted category for the 400 test photos; the diagonal "
                      "holds the correct predictions.",
                so="most mistakes are shoes ↔ slippers and sandals ↔ slippers: low shoes look alike in "
                   "silhouette. Engine 5 removes most of the boots errors.")
    e = st.session_state.pca_cmp_engine
    with c2:
        show(fig_confusion(e))
    f = pc.flips(d, e)
    p_e = float(S_RES.loc[S_RES["engine"] == e, "p_vs_original"].iloc[0])
    c1, c2 = st.columns([5, 7], gap="medium")
    with c1:
        show(fig_agree(e))
    with c2:
        cnt = f["counts"]
        caption("Photo by photo",
                means="how many test photos both engines got right, both got wrong, or only one got right. "
                      "McNemar's test uses only the two middle bars.",
                so=f"engine {e[:1]} fixes {cnt['Fixed by new']} test photos and breaks {cnt['Broken by new']} "
                   f"(McNemar p = {p_e:.3f}); the other {cnt['Both right'] + cnt['Both wrong']} get the same "
                   "verdict from both engines.")

    h4("Examples")
    st.html(img_flips(e))
    caption("Photos fixed and broken by the new engine",
            means="top row: test photos the original got wrong and the chosen engine got right; bottom row: the "
                  "reverse. Each title shows the true category, then original → new prediction.",
            so="for engine 5 the gain is largest on the darkest quarter of test photos (64% → 75% correct). With "
               "raw scores PC1, which mostly measures how dark the shoe is, dominates the distance, so dark shoes "
               "were matched by darkness more than by shape. Whitening and forward selection let shape PCs count.")


# ==================================================================== entry
def render() -> None:
    inject_css(PCA_CSS)
    d = D()
    keep_state({"pca_id": 1, "pca_K": 20, "pca_pc_meaning": 2, "pca_map2d": "top2", "pca_map3d": "top3",
                "pca_pc_box": 6, "pca_cmp_engine": d.best["engine"]})
    t1, t2, t3 = lazy_tabs(TABS, key="pca_tab")
    if t1.open:
        with t1:
            tab_overview()
    if t2.open:
        with t2:
            tab_selection()
    if t3.open:
        with t3:
            tab_validation()
