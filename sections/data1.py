"""Data1 tab - port of data1_module.R (tabs 01, 03-07) and
data1_findings_module.R (tab 02: Findings A, B, C).

Everything shown comes from the precomputed files in data/data1 (Ridge
experiment results as CSV, Findings tables as parquet); the descriptive Finding
statistics are computed live by logic/data1_calc.py exactly as the Shiny server
does. Layout follows the Shiny grid: sidebarLayout = a grey "well" column
(width 3) beside the main panel (width 9); plot heights are the Shiny
plotOutput heights; all captions and generated texts reproduce the Shiny text.
"""
from __future__ import annotations

import html as _html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import components as cp
from core.charts import FONT, gg, ptxt, show
from core.theme import inject_css
from core.ui import keep_state, lazy_tabs, sticky_selectbox
from logic import data1_calc as d1

COL = {"red": "#CC2027", "green": "#48945C", "yellow": "#F9C63D", "brown": "#70483C",
       "grey": "#D1D5DB", "ink": "#1F2937"}                                   # d1_col
MODEL_COLS = {"Baseline": "#9CA3AF", "Genre": "#F9C63D", "Tag": "#CC2027", "Genre + Tag": "#70483C"}
FD_WITH, FD_HI, FD_GREY = "#CC2027", "#70483C", "#D1D5DB"                     # fd_col

TABS = ["01 Overview", "02 Genres & Tags", "03 Tag Features", "04 Fair Experiment",
        "05 Model Selection", "06 Final Results", "07 Conclusion"]
CONC_CHOICES = {"tag_retention": "Tag retention (% of tags kept)",
                "mean_user_share": "Mean share of one user's tag uses",
                "pct_share_above_50": "% of tags with one author > 50%"}
METRICS = {"user_macro_rmse": "User-macro RMSE (primary)", "pooled_rmse": "Pooled RMSE",
           "user_macro_mae": "User-macro MAE", "pooled_mae": "Pooled MAE"}
STAT_LABEL = {v: k for k, v in d1.FD_STAT_CHOICES.items()}
B1_METRICS = {"tag_count": "Tag applications (times used)", "movie_count": "Number of movies with the tag"}
U_METRICS = {"pos": "Share of users who rated Top Genre higher", "mean": "Mean difference (Top - Other)"}
B3_MAX_OPTIONS = 1000            # Shiny server-side selectize also lists at most 1000 matches

# Shiny defaults (selected = ... / value = ...); B-2/B-3/C defaults verified in tools/verify.py
DEFAULTS = {
    "d1_conc_x": "tag_retention", "d1_f_mov": 30, "d1_f_usr": 5,
    "d1_metric": "user_macro_rmse", "d1_cmp": "Tag_N13 vs Genre",
    "d1_a_genre": "Drama", "d1_a_min": 20, "d1_a_stat": "median_rating",
    "d1_u_min": 1, "d1_u_tg": "All", "d1_u_tg_metric": "pos",
    "d1_b1_genre": "Drama", "d1_b1_n": 10, "d1_b1_metric": "tag_count",
    "d1_b2_genre": "Drama", "d1_b2_n": 10,          # Movie A / B (296 / 79132): sticky_selectbox()
    "d1_b3_genre": "Drama", "d1_b3_q": "", "d1_b3_tag": "twist ending",
    "d1_c_genre": "Drama", "d1_c_tag": "thought-provoking", "d1_c_min": 100,
}

D1_CSS = """
.d1-h3 { font-size: 24px; font-weight: 800; margin: 6px 0 10px; color: #1F2937; line-height: 1.15; }
.d1-h3.find { margin-top: 18px; }
.d1-h4 { font-size: 18px; font-weight: 700; margin: 18px 0 8px; color: #70483C; line-height: 1.15; }
.d1-h4.tight { margin-top: 4px; }
.d1-lead { font-size: 15px; color: #4B5563; line-height: 1.6; margin: 0 0 14px; }
.d1-cards { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }
.d1-card { flex: 1; min-width: 150px; background: #fff; border: 1px solid #E5E7EB; border-radius: 12px;
  padding: 12px 16px; border-top: 4px solid #CC2027; }
.d1-card.g { border-top-color: #48945C; } .d1-card.y { border-top-color: #F9C63D; } .d1-card.b { border-top-color: #70483C; }
.d1-card .l { font-size: 12px; color: #6B7280; }
.d1-card .v { font-size: 26px; font-weight: 800; line-height: 1.2; color: #1F2937; }
.d1-card .s { font-size: 12px; color: #6B7280; }
.d1-rq { display: flex; gap: 12px; flex-wrap: wrap; }
.d1-rq > div { flex: 1; min-width: 220px; background: #FAFAFA; border: 1px solid #E5E7EB; border-radius: 12px;
  padding: 12px 14px; font-size: 14px; color: #1F2937; }
.d1-rq b { color: #CC2027; }
.d1-box { background: #FFFBEB; border-left: 4px solid #F9C63D; border-radius: 6px; padding: 10px 14px;
  margin: 10px 0; font-size: 14px; color: #1F2937; }
.d1-flow { display: flex; gap: 8px; flex-wrap: wrap; align-items: stretch; margin: 10px 0; }
.d1-step { flex: 1; min-width: 140px; text-align: center; background: #fff; border: 1px solid #E5E7EB;
  border-radius: 12px; padding: 12px 8px; }
.d1-step .v { font-size: 22px; font-weight: 800; color: #CC2027; }
.d1-step .l { font-size: 12px; color: #6B7280; }
.d1-arrow { align-self: center; color: #9CA3AF; font-size: 20px; }
.d1-foot { font-size: 12px; color: #6B7280; margin-top: 6px; line-height: 1.45; }
.d1-take { background: #fff; border: 1px solid #E5E7EB; border-left: 6px solid #CC2027; border-radius: 10px;
  padding: 12px 16px; margin: 10px 0; font-size: 14px; color: #1F2937; }
.d1-take b { color: #CC2027; }
.d1-ul { margin: 0 0 10px; padding-left: 40px; font-size: 14px; color: #1F2937; }
.d1-ul li { margin: 0; }
table.d1-tbl { width: 100%; border-collapse: collapse; font-size: 13px; color: #1F2937; }
table.d1-tbl th { background: #F3F4F6; text-align: left; padding: 6px 10px; border-bottom: 2px solid #E5E7EB; }
table.d1-tbl td { padding: 6px 10px; border-bottom: 1px solid #E5E7EB; }
.d1-val { color: #888; font-size: 14px; margin: 8px 0; }

/* Findings A/B/C (fd_css) */
.fd-story { display: flex; gap: 12px; margin: 12px 0 18px; flex-wrap: wrap; }
.fd-story-box { flex: 1; min-width: 240px; background: #FAFAFA; border-left: 4px solid #CC2027;
  padding: 10px 14px; border-radius: 4px; }
.fd-story-h { font-weight: 700; font-size: 11px; letter-spacing: .06em; text-transform: uppercase;
  color: #CC2027; margin-bottom: 4px; }
.fd-story-box p { margin: 0; font-size: 14px; color: #1F2937; }
.fd-cards { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.fd-card { flex: 1; min-width: 150px; background: #fff; border: 1px solid #E5E7EB; border-radius: 6px;
  padding: 10px 14px; }
.fd-card-label { font-size: 12px; color: #6b7580; }
.fd-card-value { font-size: 24px; font-weight: 700; color: #1f2d3a; line-height: 1.2; }
.fd-card-sub { font-size: 12px; color: #6b7580; }
.fd-note { background: #FFFBEB; border-left: 4px solid #F9C63D; padding: 10px 14px; border-radius: 4px;
  margin-top: 10px; font-size: 14px; color: #1F2937; }
.fd-note p { margin: 0 0 6px 0; }
.fd-note p:last-child { margin-bottom: 0; }
.fd-foot { font-size: 12px; color: #6b7580; margin-top: 8px; line-height: 1.45; }

/* Shiny sidebarPanel = Bootstrap .well */
[class*="st-key-d1well"] { background: #f5f5f5; border: 1px solid #e3e3e3; border-radius: 4px;
  box-shadow: inset 0 1px 1px rgba(0,0,0,.05); padding: 19px; gap: 0.9rem; }
/* Bootstrap labels are bold */
.st-key-analysis_card [data-testid="stWidgetLabel"] p { font-weight: 700; font-size: 14px; color: #333; }
.st-key-analysis_card [data-testid="stExpander"] summary p { font-size: 14px; }
/* Shiny tab row: 14px labels (all seven tabs fit on one line) */
.st-key-analysis_card [role="tablist"] { gap: 17px; }
.st-key-analysis_card [data-testid="stTab"] p { font-size: 14.5px; }
[class*="st-key-d1well"] { --rail: #DDE4EA; }
"""


# ===================================================================== helpers
def esc(x) -> str:
    return _html.escape(str(x))


def isna(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


def fd_n(x) -> str:                                   # format(x, big.mark = ",")
    if isna(x):
        return "NA"
    return f"{int(round(float(x))):,}" if float(x).is_integer() else f"{float(x):,.7g}"


def fd_f(x, k: int = 3) -> str:
    return "-" if isna(x) else f"{x:.{k}f}"


def fd_sgn(x, k: int = 3) -> str:
    return "-" if isna(x) else f"{x:+.{k}f}"


def fd_pct(x, k: int = 2) -> str:
    return "-" if isna(x) else f"{100 * x:.{k}f}%"


def d1_fmt(x, d: int = 0) -> str:                     # formatC(x, "f", digits = d, big.mark = ",")
    return "NA" if isna(x) else f"{x:,.{d}f}"


def rnum(x, d: int) -> str:                           # as.character(round(x, d))
    return "NA" if isna(x) else f"{round(float(x), d):.15g}"


def card(l: str, v: str, s: str | None = None, cls: str = "") -> str:
    sub = f'<div class="s">{s}</div>' if s is not None else ""
    return f'<div class="d1-card {cls}"><div class="l">{l}</div><div class="v">{v}</div>{sub}</div>'


def cards(*cs: str) -> str:
    return '<div class="d1-cards">' + "".join(cs) + "</div>"


def fcard(label: str, value: str, sub: str | None = None) -> str:
    s = f'<div class="fd-card-sub">{sub}</div>' if sub is not None else ""
    return (f'<div class="fd-card"><div class="fd-card-label">{label}</div>'
            f'<div class="fd-card-value">{value}</div>{s}</div>')


def fcards(*cs: str) -> str:
    return '<div class="fd-cards">' + "".join(cs) + "</div>"


def story(q: str, why: str, nxt: str) -> str:
    box = lambda h, t: f'<div class="fd-story-box"><div class="fd-story-h">{h}</div><p>{t}</p></div>'
    return ('<div class="fd-story">' + box("Question", q) + box("Why it matters", why)
            + box("Next analysis", nxt) + "</div>")


def note(first: str, *rest: str) -> str:
    ps = [f"<p><b>What the numbers say. </b>{first}</p>"] + [f"<p>{p}</p>" for p in rest if p]
    return '<div class="fd-note">' + "".join(ps) + "</div>"


def flow(*steps: tuple[str, str]) -> str:
    st_ = [f'<div class="d1-step"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in steps]
    return '<div class="d1-flow">' + '<div class="d1-arrow">→</div>'.join(st_) + "</div>"


def h3(t: str, cls: str = "") -> str:
    return f'<div class="d1-h3 {cls}">{t}</div>'


def h4(t: str, cls: str = "") -> str:
    return f'<div class="d1-h4 {cls}">{t}</div>'


def lead(t: str) -> str:
    return f'<p class="d1-lead">{t}</p>'


def foot(t: str, cls: str = "d1-foot") -> str:
    return f'<div class="{cls}">{t}</div>'


def ul(*items: str) -> str:
    return '<ul class="d1-ul">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def html(*parts: str) -> None:
    st.html("".join(parts))


def vmsg(text: str) -> None:
    """Shiny validate(need(...)) message (grey text in place of the output)."""
    if text:
        st.html(f'<div class="d1-val">{esc(text)}</div>')


def table(df: pd.DataFrame, num_cols=()) -> None:      # renderTable(striped = TRUE, hover = TRUE)
    cp.table(df, cls="striped hover auto", num_cols=num_cols)


def well(key: str):
    return st.container(key=f"d1well_{key}")


def expand(lo: float, hi: float, lo_mult: float = .05, hi_mult: float = .05) -> list[float]:
    """ggplot2 continuous scale expansion of the limits [lo, hi]."""
    span = hi - lo
    return [lo - lo_mult * span, hi + hi_mult * span]


def bar_text(fig: go.Figure) -> None:
    fig.update_traces(cliponaxis=False, textangle=0, constraintext="none", selector=dict(type="bar"))


def vline(fig: go.Figure, x: float, color: str, dash: str = "solid", width: float = 1.2, row=None, col=None) -> None:
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="y domain", xref="x",
                  line=dict(color=color, dash=dash, width=width), layer="above")


# ======================================================================= data
@st.cache_resource(show_spinner=False)
def R() -> dict:
    return d1.load_results()


@st.cache_resource(show_spinner="Loading the MovieLens summaries…")
def F() -> d1.FindingsData:
    return d1.load_findings()


@st.cache_resource(show_spinner=False)
def genre_lists() -> dict:
    f = F()
    return {"a": sorted(f.a_ratings["genre"].unique()), "r": sorted(f.ratings["genre"].unique()),
            "b": sorted(f.gts["genre"].unique()), "c": sorted(f.topt["genre"].unique()),
            "tg": ["All"] + sorted(f.top_genre_users["top_genre"])}


@st.cache_data(show_spinner=False)
def a_stats(mn: int) -> pd.DataFrame:
    return d1.a_stats(F(), mn)


@st.cache_resource(show_spinner=False)
def gts_g(genre: str) -> pd.DataFrame:
    return d1.gts_genre(F(), genre)


@st.cache_resource(show_spinner=False)
def movie_list(genre: str) -> tuple[list[int], dict]:
    x = d1.movie_choices(F(), genre)
    ids = x["movieId"].astype(int).tolist()
    return ids, {i: f"{t}  [{fd_n(c)} ratings]" for i, t, c in zip(ids, x["title"], x["rating_count"])}


@st.cache_resource(show_spinner=False)
def movie_info(mid: int, genre: str) -> dict:
    return d1.movie_info(F(), mid, genre)


@st.cache_resource(show_spinner=False)
def b3_sorted(genre: str) -> pd.DataFrame:
    x = gts_g(genre)
    return x.sort_values("tag_count", ascending=False, kind="stable")


@st.cache_data(show_spinner=False)
def b3_options(genre: str, q: str) -> tuple[list[str], int]:
    x = b3_sorted(genre)
    if q.strip():
        x = x[x["tag"].str.contains(q.strip(), case=False, regex=False)]
    return x["tag"].head(B3_MAX_OPTIONS).tolist(), len(x)


@st.cache_resource(show_spinner=False)
def b3_labels(genre: str) -> dict:
    x = b3_sorted(genre)
    return {t: f"{t}  [{fd_n(a)} uses | {fd_n(m)} movies]"
            for t, a, m in zip(x["tag"], x["tag_count"], x["movie_count"])}


@st.cache_resource(show_spinner=False)
def c_options(genre: str) -> tuple[list[str], dict]:
    o = d1.c_tag_options(F(), genre)
    tags = o["tag"].tolist()
    return tags, {t: f"{t}  [{fd_n(n)} movies]" for t, n in zip(tags, o["tagged_movie_count"])}


@st.cache_data(show_spinner=False)
def c_res(genre: str, tag: str, mn: int) -> dict:
    return d1.c_res(F(), genre, tag, mn)


# ================================================================ tab 01
def tab_overview() -> None:
    html(h3("Do audience tags predict taste better than genres?"),
         lead("Genres are broad labels set by the platform. Tags are words that real viewers attach to movies. "
              "Using MovieLens 32M, we test whether tag features predict an individual user's ratings better "
              "than genre features, and whether tags add anything on top of genre."),
         cards(card("Movies", "87,585"), card("Ratings", "32,000,204", cls="g"),
               card("Users", "200,948", cls="y"), card("Unique tags", "131,664", "~2M tag records", cls="b")),
         h4("Research questions"),
         '<div class="d1-rq">'
         "<div><b>RQ1 </b>How do genres relate to ratings?</div>"
         "<div><b>RQ2 </b>How do audience tags describe movies within a genre?</div>"
         "<div><b>RQ3 </b>How do tags relate to ratings?</div>"
         "<div><b>RQ4 </b>Does Tag / Genre + Tag predict a user's ratings better than Genre alone?</div></div>",
         '<div class="d1-box">Sections 02-03 explore the data (RQ1-RQ3). Sections 04-06 answer RQ4 with a fair, '
         "per-user prediction experiment. Section 07 summarizes.</div>")


# ================================================================ tab 03
@st.cache_data(show_spinner=False)
def fig_conc(col: str) -> go.Figure:
    df = R()["conc"]
    y = df[col].to_numpy(float)
    fig = go.Figure(go.Bar(x=df["min_movies"].astype(str), y=y, width=.6, marker_color=COL["red"],
                           text=[rnum(v, 1) for v in y], textposition="outside", textfont=dict(size=10.5),
                           hovertemplate="Min %{x} movies per tag: %{y:.3f}<extra></extra>"))
    bar_text(fig)
    gg(fig, 300, xlab="Minimum movies per tag")
    fig.update_xaxes(type="category", showgrid=True)
    fig.update_yaxes(range=expand(min(0, y.min()), max(0, y.max())))
    return fig


def sel_cand(mov: int, usr: int) -> pd.Series | None:
    p = R()["pareto"]
    s = p[(p["min_movies"] == mov) & (p["min_users"] == float(usr))]
    return s.iloc[0] if len(s) else None          # R: p[...][1, ] is an all-NA row when nothing matches


@st.cache_data(show_spinner=False)
def fig_pareto(mov: int, usr: int) -> go.Figure:
    p = R()["pareto"]
    dom = np.where(p["is_pareto"].astype(bool), "Non-dominated", "Dominated")
    x, y = p["application_retention"], p["pct_share_above_50"] / 100
    fig = go.Figure()
    for lev, colr in (("Dominated", COL["grey"]), ("Non-dominated", COL["red"])):
        m = dom == lev
        fig.add_trace(go.Scatter(
            x=x[m], y=y[m], mode="markers", name=lev, opacity=.85, marker=dict(size=9, color=colr),
            customdata=np.c_[p["candidate"][m], p["min_movies"][m], p["min_users"][m]],
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]} movies, %{customdata[2]} authors)<br>"
                          "Applications kept %{x:.1f}%<br>One author > 50%: %{y:.1%}<extra></extra>"))
    s = sel_cand(mov, usr)
    if s is not None:
        fig.add_trace(go.Scatter(x=[s["application_retention"]], y=[s["pct_share_above_50"] / 100],
                                 mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=21, symbol="circle-open", color=COL["ink"], line=dict(width=2.2))))
    fig.add_trace(go.Scatter(x=x, y=y, mode="text", text=p["candidate"], textposition="top center",
                             textfont=dict(size=9, color="#1A1A1A"), showlegend=False, hoverinfo="skip"))
    gg(fig, 360, xlab="Tag applications kept (%)", ylab="Tags with one author > 50% of uses",
       legend=True, legend_y=-0.2)
    fig.update_yaxes(tickformat=".0%", range=expand(y.min(), y.max()))
    fig.update_xaxes(range=expand(x.min(), x.max()))
    return fig


def tab_features() -> None:
    html(h3("Turning raw tags into usable features"),
         lead("Most of the 131,664 tags are rare and often written by one person. We keep tags used on enough "
              "movies by enough different authors, then compare 30 filter candidates."),
         h4("Rare tags and single-author tags"))
    col = st.selectbox("Show", list(CONC_CHOICES), format_func=CONC_CHOICES.get, key="d1_conc_x", width=340)
    show(fig_conc(col), key="d1_conc_plot")
    html(foot("x = minimum number of movies a tag must appear on."),
         h4("30 filter candidates (min movies x min authors)"))
    c1, c2 = st.columns([4, 8], gap="medium")
    with c1:
        mov = st.slider("Min movies per tag", min_value=10, max_value=100, step=10, key="d1_f_mov")
        usr = st.selectbox("Min authors per tag", [5, 10, 20, 30, 50, 100], key="d1_f_usr")
    with c2:
        s = sel_cand(mov, usr)
        if s is None:                     # R renders the NA row as-is
            html(cards(card("Candidate", "NA"), card("Tags kept", "NA", "NA% of tags"),
                       card("Movies kept", "NA%", cls="g"), card("Status", "Dominated", cls="y")))
        else:
            html(cards(card("Candidate", esc(s["candidate"])),
                       card("Tags kept", d1_fmt(s["remaining_tags"]), f"{rnum(s['tag_retention'], 1)}% of tags"),
                       card("Movies kept", f"{rnum(s['movie_retention'], 1)}%", cls="g"),
                       card("Status", "Non-dominated" if bool(s["is_pareto"]) else "Dominated", cls="y")))
    show(fig_pareto(mov, usr), key="d1_pareto_plot")
    html(foot("Each dot is a candidate. Red = non-dominated (27 of 30); grey = dominated (N02, N04, N08). "
              "Dominated = another candidate keeps more tags and has more concentrated authors at no cost."))


# ================================================================ tab 04
@st.cache_data(show_spinner=False)
def fig_split() -> go.Figure:
    s = R()["split"]
    lab = s["split"].str.title()
    colr = {"Train": COL["red"], "Validation": COL["yellow"], "Test": COL["green"]}
    y = s["ratings"].to_numpy(float)
    fig = go.Figure(go.Bar(x=lab, y=y, width=.6, marker_color=[colr[v] for v in lab],
                           text=[d1_fmt(v) for v in y], textposition="outside", textfont=dict(size=12),
                           hovertemplate="%{x}: %{y:,} ratings<extra></extra>"))
    bar_text(fig)
    gg(fig, 260, ylab="Ratings")
    ticks = np.arange(0, y.max() + 1, 5e6)
    fig.update_yaxes(range=[0, y.max() * 1.12], tickvals=ticks, ticktext=[f"{v / 1e6:.0f}M" for v in ticks])
    fig.update_xaxes(categoryorder="array", categoryarray=["Train", "Validation", "Test"])
    return fig


def tab_experiment() -> None:
    d = R()
    f = d["feat"][d["feat"]["candidate"] == "N13"].iloc[0]
    html(h3("A fair comparison for every user"),
         lead("All models see the same movies, the same users and the same split; only the features differ."),
         h4("Common sample"),
         flow(("87,585", "movies in MovieLens"), (d1_fmt(f["movies_with_both"]), "have genre and tag (N13)"),
              ("38,560", "common movies (N30 tag ∩ genre)"),
              (d1_fmt(d["split"]["users"].iloc[0]), "users with enough ratings")),
         h4("Three feature sets"),
         '<div class="d1-rq"><div><b>Genre </b>19 binary genre flags</div>'
         "<div><b>Tag </b>4,185 binary tag flags (candidate N13)</div>"
         "<div><b>Genre + Tag </b>4,204 features combined</div></div>",
         h4("Prediction target and split"),
         '<div class="d1-box">Each user\'s ratings are centered by that user\'s own Train mean, so models only '
         "learn what is above or below the user's usual taste. Ratings are split 60 / 20 / 20 into Train / "
         "Validation / Test.</div>")
    show(fig_split(), key="d1_split_plot")
    html(h4("Model", "tight"),
         '<div class="d1-box">One Ridge regression per user (glmnet, alpha = 0, binary raw features, no '
         "standardization). The penalty lambda is chosen on Validation from an 80-point grid between 1e-6 and "
         "1e3. Baseline = predict the user's Train mean (centered value 0).</div>")


# ================================================================ tab 05
@st.cache_data(show_spinner=False)
def fig_val() -> go.Figure:
    v = R()["val91"].sort_values("user_macro_rmse", kind="stable")
    x = v["user_macro_rmse"].to_numpy(float)
    fig = go.Figure(go.Bar(y=v["candidate"], x=x, orientation="h",
                           marker_color=[COL["red"] if c == "N13" else COL["grey"] for c in v["candidate"]],
                           hovertemplate="%{y}: %{x:.5f}<extra></extra>"))
    gg(fig, 320, xlab="Validation user-macro RMSE (lower is better)", bargap=0.1)
    lev = v["candidate"].tolist()[::-1]
    fig.update_yaxes(categoryorder="array", categoryarray=lev, tickmode="array", tickvals=lev,
                     showgrid=False, tickfont=dict(size=9))
    fig.update_xaxes(range=expand(x.min() - .002, x.max() + .001))
    return fig


@st.cache_data(show_spinner=False)
def fig_cfg() -> go.Figure:
    v = R()["cfg10"].copy()
    v["fam"] = v["family"].str.replace("GenrePlusTag", "Genre + Tag", regex=False)
    order = v.sort_values("user_macro_rmse", ascending=False, kind="stable")["config"].tolist()
    fig = go.Figure()
    for fam in ("Genre", "Tag", "Genre + Tag"):
        s = v[v["fam"] == fam]
        fig.add_trace(go.Bar(y=s["config"], x=s["user_macro_rmse"], orientation="h", name=fam,
                             marker_color=MODEL_COLS[fam], hovertemplate="%{y}: %{x:.5f}<extra></extra>"))
    x = v["user_macro_rmse"].to_numpy(float)
    gg(fig, 300, xlab="Validation user-macro RMSE", legend=True, legend_y=-0.24, bargap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=order, tickmode="array", tickvals=order, showgrid=False)
    fig.update_xaxes(range=expand(x.min() - .005, x.max() + .002))
    return fig


@st.cache_data(show_spinner=False)
def fig_lam() -> go.Figure:
    l = R()["lam"].sort_values("config", kind="stable")
    fig = go.Figure()
    for col, name, colr in (("lower_boundary_pct", "Lower edge", COL["yellow"]),
                            ("upper_boundary_pct", "Upper edge", COL["brown"])):
        fig.add_trace(go.Bar(x=l["config"], y=l[col], name=name, marker_color=colr,
                             hovertemplate="%{x}: %{y:.1f}% of fits<extra>" + name + "</extra>"))
    y = l[["lower_boundary_pct", "upper_boundary_pct"]].to_numpy(float)
    gg(fig, 260, ylab="% of fits", legend=True, legend_y=-0.42, barmode="group", bargap=0.1)
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(range=expand(0, max(y.max(), 1e-9)))
    return fig


def tab_selection() -> None:
    html(h3("Choosing the tag filter"),
         lead("Selection used only Validation data. The Test set stayed untouched until the final run."),
         flow(("30", "filter candidates"), ("4", "shortlisted (N01, N05, N07, N13)"),
              ("N13", "selected: 30 movies, 5 authors, 4,185 tags")),
         h4("Validation RMSE by tag filter"))
    show(fig_val(), key="d1_val_plot")
    html(h4("Validation comparison (100 pilot users)", "tight"))
    show(fig_cfg(), key="d1_cfg_plot")
    with st.expander("Lambda boundary audit"):
        html(foot("Share of per-user fits whose chosen lambda hit the lower or upper edge of the grid."))
        show(fig_lam(), key="d1_lam_plot")


# ================================================================ tab 06
@st.cache_data(show_spinner=False)
def fig_final(metric: str) -> go.Figure:
    v = d1.final_values(R()["summary"], metric)
    y = v["value"].to_numpy(float)
    fig = go.Figure(go.Bar(x=v["model"], y=y, width=.65, marker_color=[MODEL_COLS[m] for m in v["model"]],
                           text=[f"{a:.4f}" for a in y], texttemplate="<b>%{text}</b>", textposition="outside",
                           textfont=dict(size=12, color="#1A1A1A"), hovertemplate="%{x}: %{y:.5f}<extra></extra>"))
    bar_text(fig)
    gg(fig, 320, ylab="Test error (lower is better)")
    fig.update_yaxes(range=expand(y.min() * .8, y.max() * 1.03))
    return fig


@st.cache_data(show_spinner=False)
def fig_paired(cmp: str) -> go.Figure:
    x = d1.paired_rows(R()["paired"], cmp)["rmse_difference"].to_numpy(float)
    b = d1.gg_bins(x, bins=50)
    fig = go.Figure(go.Bar(x=(b["xmin"] + b["xmax"]) / 2, y=b["count"], width=b["xmax"] - b["xmin"],
                           marker=dict(color=COL["red"], line=dict(color="white", width=0.6)),
                           customdata=np.c_[b["xmin"], b["xmax"]],
                           hovertemplate="(%{customdata[0]:.3f}, %{customdata[1]:.3f}]: %{y} users<extra></extra>"))
    gg(fig, 280, xlab="Per-user RMSE difference (negative = first model better)", ylab="Users", bargap=0)
    vline(fig, 0, "#000000", "dash", 1.1)
    vline(fig, float(x.mean()), COL["brown"], "solid", 2.2)
    return fig


@st.cache_data(show_spinner=False)
def fig_boot() -> go.Figure:
    b = R()["boot"]
    order = sorted(b["comparison"])
    m, lo, hi = b["mean_difference"], b["lower_95"], b["upper_95"]
    fig = go.Figure(go.Scatter(
        x=m, y=b["comparison"], mode="markers", marker=dict(size=11, color=COL["brown"]),
        error_x=dict(type="data", symmetric=False, array=hi - m, arrayminus=m - lo, color=COL["red"],
                     thickness=2.2, width=5),
        customdata=np.c_[lo, hi],
        hovertemplate="%{y}<br>mean %{x:.4f} [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<extra></extra>"))
    gg(fig, 220, xlab="Mean user-macro RMSE difference (95% CI)")
    fig.update_yaxes(categoryorder="array", categoryarray=order, tickmode="array", tickvals=order, tickfont=dict(size=9.5))
    xs = np.r_[lo, hi, 0.0]
    fig.update_xaxes(range=expand(xs.min(), xs.max()))
    vline(fig, 0, "#000000", "dash", 1.1)
    return fig


@st.cache_data(show_spinner=False)
def fig_strata() -> go.Figure:
    s = R()["strata"].copy()
    s["model"] = s["config"].map({"Genre": "Genre", "Tag_N13": "Tag", "GenrePlusTag_N13": "Genre + Tag"})
    fig = go.Figure()
    for mdl in ("Genre", "Tag", "Genre + Tag"):
        t = s[s["model"] == mdl]
        fig.add_trace(go.Bar(x=[f"Q{q}" for q in t["stratum"]], y=t["user_macro_rmse"], name=mdl,
                             marker_color=MODEL_COLS[mdl], hovertemplate="%{x}: %{y:.4f}<extra>" + mdl + "</extra>"))
    y = s["user_macro_rmse"].to_numpy(float)
    gg(fig, 320, xlab="Activity stratum", ylab="User-macro RMSE", legend=True, legend_y=-0.24,
       barmode="group", bargap=0.1)
    fig.update_xaxes(categoryorder="category ascending")          # ggplot: factor levels Q1..Q5
    fig.update_yaxes(range=expand(y.min() - .05, y.max() + .01))
    return fig


def tab_final() -> None:
    d = R()
    html(h3("Frozen Test evaluation (1,000 users)"))
    c1, c2 = st.columns([3, 9], gap="medium")
    with c1:
        metric = st.radio("Metric", list(METRICS), format_func=METRICS.get, key="d1_metric")
    with c2:
        show(fig_final(metric), key="d1_final_plot")
    v = d1.final_values(d["summary"], metric)["value"].to_numpy(float)
    g = v[1]
    pct = lambda x: f"{(g - x) / g * 100:.2f}% lower"
    html(cards(card("Genre vs Baseline", f"{(v[0] - g) / v[0] * 100:.2f}%", "error reduction", cls="y"),
               card("Tag vs Genre", pct(v[2])), card("Genre + Tag vs Genre", pct(v[3]), cls="b"),
               card("Test rows", "46,371", "1,000 users", cls="g")),
         h4("How each user changed"))
    c1, c2 = st.columns([4, 8], gap="medium")
    with c1:
        cmp = st.selectbox("Comparison", list(dict.fromkeys(d["paired"]["comparison"])), key="d1_cmp")
    with c2:
        show(fig_paired(cmp), key="d1_paired_plot")
    p = d1.paired_rows(d["paired"], cmp)["rmse_difference"].to_numpy(float)
    n, w = len(p), int((p < 0).sum())
    html(f'<div class="d1-box">{d1_fmt(w)} of {d1_fmt(n)} users ({w / n * 100:.1f}%) improved. '
         f"Mean difference {p.mean():.4f}.</div>",
         h4("Bootstrap 95% intervals"))
    show(fig_boot(), key="d1_boot_plot")
    html(foot("Paired bootstrap, 2,000 resamples within five activity strata. Exploratory; no multiplicity "
              "adjustment."), h4("By user activity"))
    show(fig_strata(), key="d1_strata_plot")
    html(foot("Q1 = least active users, Q5 = most active."))


# ================================================================ tab 07
@st.cache_data(show_spinner=False)
def fig_concl_red() -> go.Figure:
    s = R()["summary"].set_index("config")
    b = R()["summary"]["baseline_user_macro_rmse"].iloc[0]
    models = ["Genre", "Tag", "Genre + Tag"]
    red = (b - s.loc[["Genre", "Tag_N13", "GenrePlusTag_N13"], "user_macro_rmse"].to_numpy(float)) / b
    fig = go.Figure(go.Bar(x=models, y=red, width=.6, marker_color=[MODEL_COLS[m] for m in models],
                           text=[f"{100 * r:.1f}%" for r in red], texttemplate="<b>%{text}</b>",
                           textposition="outside", textfont=dict(size=12, color="#1A1A1A"),
                           hovertemplate="%{x}: %{y:.2%}<extra></extra>"))
    bar_text(fig)
    gg(fig, 280, ylab="Error reduction vs baseline")
    fig.update_yaxes(tickformat=".0%", range=[0, red.max() * 1.15])
    return fig


@st.cache_data(show_spinner=False)
def fig_concl_strata() -> go.Figure:
    v = d1.strata_reduction(R()["strata"])
    fig = go.Figure(go.Bar(x=v["q"], y=v["red"], width=.6, marker_color=COL["red"],
                           text=[f"{100 * r:.1f}%" for r in v["red"]], texttemplate="<b>%{text}</b>",
                           textposition="outside", textfont=dict(size=12, color="#1A1A1A"),
                           hovertemplate="%{x}: %{y:.2%}<extra></extra>"))
    bar_text(fig)
    gg(fig, 280, xlab="Activity stratum", ylab="Tag vs Genre error reduction")
    fig.update_xaxes(categoryorder="category ascending")
    fig.update_yaxes(tickformat=".0%", range=[0, v["red"].max() * 1.15])
    return fig


def tab_conclusion() -> None:
    s = R()["summary"].set_index("config")["user_macro_rmse"]
    g, t, c2 = s["Genre"], s["Tag_N13"], s["GenrePlusTag_N13"]
    rq = pd.DataFrame({
        "Question": ["RQ1 Genre and ratings", "RQ2 Tags within a genre", "RQ3 Tags and ratings", "RQ4 Prediction"],
        "Answer": ["Genre differences exist, but users vary: about 73% of users rated their own favorite genre "
                   "higher in Test (Finding A).",
                   "Movies of the same genre are described by very different tags, so tags add detail genres "
                   "miss (Finding B).",
                   "Movies with a given tag tend to differ in average rating from those without it, even after "
                   "accounting for popularity (Finding C).",
                   "Tag features beat Genre by 5.9% in user-macro RMSE; Genre + Tag adds only 0.34% over Tag."]})
    html(h3("What we learned"),
         lead("Short answer: yes. What viewers say about a movie in tags predicts an individual's ratings better "
              "than the platform's genre labels do."),
         cards(card("Tag vs Genre", f"-{(g - t) / g * 100:.1f}%", "user-macro RMSE"),
               card("Users improved", "78.1%", "781 of 1,000", cls="g"),
               card("Tag + Genre vs Tag", f"-{(t - c2) / t * 100:.2f}%", "small extra gain", cls="y"),
               card("Most active users", "-7.7%", "Tag vs Genre, Q5", cls="b")),
         h4("Answers to the research questions"),
         cp.html_table(rq, cls="", base="d1-tbl"),
         h4("The result in one picture"))
    c1, c2_ = st.columns(2, gap="medium")
    with c1:
        show(fig_concl_red(), key="d1_concl_red")
    with c2_:
        show(fig_concl_strata(), key="d1_concl_strata")
    html(foot("Left: error reduction vs the user-mean baseline. Right: how much Tag beats Genre, by user activity "
              "(Q1 least active, Q5 most active)."),
         h4("Three takeaways"),
         '<div class="d1-take"><b>1. Tags beat genres. </b>78% of users got better predictions with tags than '
         "with genres, and the paired 95% interval stays below zero.</div>",
         '<div class="d1-take"><b>2. Tags carry most of the signal. </b>Tag-only reaches roughly 95% of the gain '
         "that Genre + Tag achieves over Genre.</div>",
         '<div class="d1-take"><b>3. Heavy users gain most. </b>More ratings let a user\'s model learn more from '
         "tags: the Tag-vs-Genre gain grows from about 5% to 7.7%.</div>",
         h4("Why it matters"),
         ul("Recommenders and catalog pages could use audience tags as richer descriptors than a few fixed genres.",
            "Filtering rare and single-author tags is enough to keep a compact, useful feature set (4,185 tags).",
            "A simple, interpretable per-user model is already enough to show the effect."),
         h4("Limitations"),
         ul("Only movies with both genre and tag records, and users with enough ratings, are compared; cold-start "
            "cases are not covered.",
            "Tags are user-written and noisy; the filter choice (N13) shapes the result.",
            "1,000 sampled users; bootstrap intervals are exploratory with no multiplicity adjustment.",
            "Prediction accuracy here is not causal evidence that tags change how people rate."),
         h4("Future work"),
         ul("Handle new users and untagged movies.", "Try non-linear models and tag embeddings.",
            "Combine with subtitle/dialogue signals from the Data2 tab."))


# ===================================================== tab 02 - Finding A
@st.cache_resource(show_spinner=False)
def a_boxes(mn: int) -> dict:
    a = F().a_ratings
    a = a[a["rating_count"] >= mn]
    return {g: d1.gg_box(s.to_numpy()) for g, s in a.groupby("genre", sort=False)["rating_mean"]}


@st.cache_data(show_spinner=False)
def fig_a_box(mn: int, stat: str, genre: str) -> go.Figure:
    st_ = a_stats(mn)
    order = d1.order_by(st_, stat)
    bx = a_boxes(mn)
    fig = go.Figure()
    for sel in (False, True):
        gs = [g for g in order if (g == genre) == sel]
        if not gs:
            continue
        fig.add_trace(go.Box(
            y=gs, q1=[bx[g]["lower"] for g in gs], median=[bx[g]["middle"] for g in gs],
            q3=[bx[g]["upper"] for g in gs], lowerfence=[bx[g]["ymin"] for g in gs],
            upperfence=[bx[g]["ymax"] for g in gs], orientation="h", boxpoints=False, width=.75,
            fillcolor=FD_HI if sel else FD_GREY, line=dict(color="#333333", width=1), hoverinfo="skip"))
    ox = np.concatenate([bx[g]["outliers"] for g in order])
    oy = np.concatenate([[g] * len(bx[g]["outliers"]) for g in order])
    fig.add_trace(go.Scatter(x=ox, y=oy, mode="markers", marker=dict(size=3, color="rgba(0,0,0,0.3)"),
                             hoverinfo="skip"))
    hov = [f"<b>{g}</b><br>n = {fd_n(bx[g]['n'])}<br>median {bx[g]['middle']:.3f}<br>"
           f"Q1 {bx[g]['lower']:.3f} · Q3 {bx[g]['upper']:.3f}" for g in order]
    fig.add_trace(go.Scatter(x=[bx[g]["middle"] for g in order], y=order, mode="markers", hovertext=hov,
                             hoverinfo="text", marker=dict(size=14, opacity=0)))
    gg(fig, 540, title="A-1. Movie average ratings by genre",
       subtitle=f"Genres ordered by: {STAT_LABEL[stat]} | selected genre highlighted",
       xlab="Movie average rating", boxmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=order, tickmode="array", tickvals=order, showgrid=True, tickfont=dict(size=10))
    allx = np.r_[[bx[g]["ymin"] for g in order], [bx[g]["ymax"] for g in order], ox]
    fig.update_xaxes(range=expand(allx.min(), allx.max()))
    return fig


@st.cache_data(show_spinner=False)
def fig_a_bar(mn: int, stat: str, genre: str) -> go.Figure:
    st_ = a_stats(mn)
    lab = STAT_LABEL[stat]
    v = st_[stat].to_numpy(float)
    label = ([fd_n(x) for x in v] if stat == "movie_count"
             else [f"{x:.3f}  (n={fd_n(n)})" for x, n in zip(v, st_["movie_count"])])
    order = d1.order_by(st_.assign(value=v), "value")
    fig = go.Figure(go.Bar(
        y=st_["genre"], x=v, orientation="h", text=label, textposition="outside",
        textfont=dict(size=10), marker_color=[FD_HI if g == genre else FD_GREY for g in st_["genre"]],
        hovertemplate="%{y}: %{text}<extra></extra>"))
    bar_text(fig)
    gg(fig, 540, title=f"A-2. {lab} by genre", subtitle="Sorted; n = number of movies", xlab=lab, bargap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=order, tickmode="array", tickvals=order, showgrid=False, tickfont=dict(size=10))
    fig.update_xaxes(range=expand(min(0, v.min()), max(0, v.max()), 0, .4))
    return fig


def finding_a_movies() -> None:
    f, gl = F(), genre_lists()
    a_note = ("One movie = one value (its average rating). All MovieLens movies with at least one rating are "
              "included before the minimum is applied." if f.a_base <= 1 else
              f"One movie = one value (its average rating). The saved data only has tagged movies with "
              f"{fd_n(f.a_base)}+ ratings, so the minimum cannot go lower.")
    side, main = st.columns([3, 9], gap="medium")
    with side, well("a"):
        genre = st.selectbox("Genre (highlighted)", gl["a"], key="d1_a_genre")
        mn = st.selectbox("Minimum ratings per movie", f.a_choices, key="d1_a_min")
        stat = st.selectbox("Statistic to compare", list(STAT_LABEL), format_func=STAT_LABEL.get, key="d1_a_stat")
        html(foot(a_note, "fd-foot"))
    with main:
        st_ = a_stats(mn)
        row = st_[st_["genre"] == genre]
        if len(row) == 0:
            vmsg("No movies in this genre at the selected minimum rating count.")
        else:
            r = row.iloc[0]
            html(fcards(fcard("Movies", fd_n(r["movie_count"]), f"{esc(genre)}, {mn}+ ratings each"),
                        fcard("Mean of movie ratings", fd_f(r["mean_rating"])),
                        fcard("Median", fd_f(r["median_rating"])),
                        fcard("IQR (middle 50% spread)", fd_f(r["IQR"]))))
        c1, c2 = st.columns(2, gap="small")
        if len(st_) == 0:
            for c in (c1, c2):
                with c:
                    vmsg("No movies at this minimum rating count.")
            return
        with c1:
            show(fig_a_box(mn, stat, genre), key="d1_a_box")
        with c2:
            show(fig_a_bar(mn, stat, genre), key="d1_a_bar")
        if len(st_) > 1:
            lab = STAT_LABEL[stat]
            fmt = (lambda x: fd_n(x)) if stat == "movie_count" else (lambda x: f"{x:.3f}")
            vals = st_[stat].to_numpy(float)
            hi, lo = st_.iloc[int(np.argmax(vals))], st_.iloc[int(np.argmin(vals))]
            med_iqr = float(np.median(st_["IQR"]))
            msg1 = (f"Among movies with at least {fd_n(mn)} ratings, the genre with the highest {lab.lower()} is "
                    f"{hi['genre']} ({fmt(hi[stat])}) and the lowest is {lo['genre']} ({fmt(lo[stat])}).")
            msg2 = (f"The gap between the top and bottom genre is {hi[stat] - lo[stat]:.3f} rating points, while the "
                    f"typical within-genre IQR is {med_iqr:.2f}. Movies inside one genre are rated about as "
                    "differently from each other as genres differ on average." if stat != "movie_count" else
                    f"Genres differ a lot in size; the typical within-genre IQR of movie ratings is {med_iqr:.2f} "
                    "rating points.")
            msg3 = (f"Selected genre ({esc(genre)}): {fd_n(row.iloc[0]['movie_count'])} movies, median "
                    f"{row.iloc[0]['median_rating']:.3f}, IQR {row.iloc[0]['IQR']:.3f}." if len(row) else None)
            html(note(esc(msg1), esc(msg2), msg3))


@st.cache_data(show_spinner=False)
def fig_u_hist(k: int, tg: str) -> go.Figure:
    x = d1.u_subset(F(), k, tg)
    s = d1.u_summary(x)
    b = d1.gg_bins(x["difference"].to_numpy(float), binwidth=0.1, boundary=0)
    fig = go.Figure(go.Bar(x=(b["xmin"] + b["xmax"]) / 2, y=b["count"], width=b["xmax"] - b["xmin"],
                           marker=dict(color=FD_WITH, line=dict(color="white", width=0.5)),
                           customdata=np.c_[b["xmin"], b["xmax"]],
                           hovertemplate="(%{customdata[0]:.1f}, %{customdata[1]:.1f}]: %{y:,} users<extra></extra>"))
    gg(fig, 400, title="Top Genre minus Other Genres (test ratings, per user)",
       subtitle=f"Red = mean ({s['mean']:+.3f}), orange = median ({s['median']:+.3f}), dashed = 0 | "
                f"Q1 {s['q1']:+.3f}, Q3 {s['q3']:+.3f}",
       xlab="Mean rating of Top Genre movies - mean rating of Other movies", ylab="Number of users", bargap=0)
    vline(fig, 0, "#4D4D4D", "dash", 1.1)
    vline(fig, s["mean"], FD_HI, "solid", 1.7)
    vline(fig, s["median"], "#F9C63D", "dashdot", 1.7)
    return fig


@st.cache_data(show_spinner=False)
def fig_u_rates(k: int, tg: str) -> go.Figure:
    s = d1.u_summary(d1.u_subset(F(), k, tg))
    grp = ["Top Genre higher", "Other Genres higher", "Equal"]
    rate = np.array([s["pos"], s["neg"], s["zero"]])
    fig = go.Figure(go.Bar(x=grp, y=rate, width=.65, marker_color=[FD_WITH, FD_HI, FD_GREY],
                           text=[fd_pct(r) for r in rate], textposition="outside", textfont=dict(size=11.5),
                           hovertemplate="%{x}: %{text}<extra></extra>"))
    bar_text(fig)
    gg(fig, 400, title="Share of users by direction of difference", ylab="Share of users")
    ticks = np.arange(0, rate.max() * 1.15 + 1e-9, .2)
    fig.update_yaxes(range=[0, rate.max() * 1.15], tickvals=ticks, ticktext=[f"{round(100 * t)}%" for t in ticks])
    fig.update_xaxes(tickfont=dict(size=10))
    return fig


@st.cache_data(show_spinner=False)
def fig_u_tg_n(tg: str) -> go.Figure:
    tu = F().top_genre_users.sort_values("user_count", kind="stable")
    v = tu["user_count"].to_numpy(float)
    fig = go.Figure(go.Bar(
        y=tu["top_genre"], x=v, orientation="h",
        text=[f"{fd_n(n)}  ({fd_pct(sh, 1)})" for n, sh in zip(v, tu["share"])], textposition="outside",
        textfont=dict(size=10), marker_color=[FD_HI if g == tg else FD_WITH for g in tu["top_genre"]],
        hovertemplate="%{y}: %{text}<extra></extra>"))
    bar_text(fig)
    gg(fig, 480, title="B-1. Users by Top Genre",
       subtitle="Top Genre selected in the training ratings (all users with 50+ ratings)",
       xlab="Number of users", bargap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=tu["top_genre"].tolist(), tickmode="array", tickvals=tu["top_genre"].tolist(), showgrid=False,
                     tickfont=dict(size=10))
    fig.update_xaxes(range=expand(0, v.max(), 0, .35))
    return fig


@st.cache_data(show_spinner=False)
def fig_u_tg_metric(k: int, tg: str, met: str) -> go.Figure | None:
    df = d1.u_by_top_genre(F(), k)
    if len(df) == 0:
        return None
    df["value"] = df["pos_rate"] if met == "pos" else df["mean_diff"]
    df = df.sort_values("value", kind="stable")
    v = df["value"].to_numpy(float)
    lab = [(fd_pct(x) if met == "pos" else fd_sgn(x)) + f"  (n={fd_n(n)})" for x, n in zip(v, df["users"])]
    fig = go.Figure(go.Bar(y=df["top_genre"], x=v, orientation="h", text=lab, textposition="outside",
                           textfont=dict(size=10),
                           marker_color=[FD_HI if g == tg else FD_WITH for g in df["top_genre"]],
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    bar_text(fig)
    gg(fig, 480,
       title=("B-2. Share of users who rated Top Genre higher (test)" if met == "pos"
              else "B-2. Mean difference, Top - Other (test)"),
       subtitle=f"By the user's Top Genre | users with {k}+ test movies in each group",
       xlab="Share of users" if met == "pos" else "Mean rating difference", bargap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=df["top_genre"].tolist(), tickmode="array", tickvals=df["top_genre"].tolist(), showgrid=False,
                     tickfont=dict(size=10))
    lo, hi = min(0, v.min()), max(0, v.max())
    if met == "pos":
        rng = expand(lo, hi, 0, .35)
        ticks = np.arange(0, rng[1] + 1e-9, .25)
        fig.update_xaxes(range=rng, tickvals=ticks, ticktext=[f"{round(100 * t)}%" for t in ticks])
    else:
        fig.update_xaxes(range=expand(lo, hi, .1, .35))
    return fig


def finding_a_users() -> None:
    f, gl = F(), genre_lists()
    side, main = st.columns([3, 9], gap="medium")
    with side, well("u"):
        k = st.slider("Minimum test movies per group (Top Genre and Other Genres, each)", min_value=1,
                      max_value=20, step=1, key="d1_u_min")
        tg = st.selectbox("Top Genre filter (users whose Top Genre is ...)", gl["tg"], key="d1_u_tg")
        met = st.radio("Metric for the Top Genre chart (B-2)", list(U_METRICS), format_func=U_METRICS.get,
                       key="d1_u_tg_metric")
        html(foot("Fixed analysis settings: users with 50+ ratings; 70:30 train/test split per user; Top Genre = "
                  "highest mean-centered rating among genres with 10+ train movies; compared on the held-out "
                  "test ratings.", "fd-foot"))
    with main:
        x = d1.u_subset(f, k, tg)
        empty = len(x) == 0
        if empty:
            vmsg("No users meet this condition.")
        else:
            s = d1.u_summary(x)
            html(fcards(fcard("Comparable users", fd_n(s["n"]), f"min {k} test movie(s) per group"),
                        fcard("Mean difference (Top - Other)", fd_sgn(s["mean"]), "rating points per user"),
                        fcard("Median difference", fd_sgn(s["median"])),
                        fcard("Users rating Top Genre higher", fd_pct(s["pos"]))))
        c1, c2 = st.columns([7, 5], gap="small")
        with c1:
            vmsg("No users meet this condition.") if empty else show(fig_u_hist(k, tg), key="d1_u_hist")
        with c2:
            vmsg("No users meet this condition.") if empty else show(fig_u_rates(k, tg), key="d1_u_rates")
        c1, c2 = st.columns(2, gap="small")
        with c1:
            show(fig_u_tg_n(tg), key="d1_u_tg_n")
        with c2:
            fm = fig_u_tg_metric(k, tg, met)
            vmsg("No users meet this condition.") if fm is None else show(fm, key="d1_u_tg_metric_plot")
        html(h4("Sensitivity to the minimum test movies per group"))
        rows = d1.u_sensitivity(f, k, tg)
        if rows:
            table(pd.DataFrame({"Min test movies per group": [str(r["k"]) for r in rows],
                                "Users": [fd_n(r["users"]) for r in rows],
                                "Mean difference": [fd_sgn(r["mean"], 4) for r in rows],
                                "Top Genre higher": [fd_pct(r["pos"]) for r in rows]}))
        if not empty:
            html(note(f"Among {fd_n(s['n'])} comparable users, the genre each user rated relatively highest in the "
                      f"training ratings was rated {s['mean']:.3f} points higher on average in their held-out test "
                      f"ratings than their other genres, and {fd_pct(s['pos'])} of users rated their Top Genre "
                      "higher.",
                      f"The pattern is similar when stricter minimum counts are required (see the table), but "
                      f"users differ a lot: {fd_pct(s['neg'])} of users show the opposite direction. This is a "
                      "descriptive comparison of observed ratings, not a causal effect or a prediction-model "
                      "result."))


def finding_a() -> None:
    html(h3("Finding A. Genre vs. Viewer Preference", "find"),
         story("Does knowing a viewer's preferred genre sufficiently explain their movie preferences?",
               "Genres shift overall ratings, but movies inside the same genre are still rated very differently, "
               "and a user's favourite genre does not guarantee they like every movie in it.",
               "Explore what genre labels cannot capture about a movie -&gt; Finding B (audience tags)."))
    labels = ["Movie-level", "User-level"]
    for tab, fn in zip(lazy_tabs(labels, key="d1_fa"), (finding_a_movies, finding_a_users)):
        if tab.open:
            with tab:
                fn()


# ===================================================== tab 02 - Finding B
@st.cache_data(show_spinner=False)
def fig_b1(genre: str, metric: str, n: int) -> go.Figure | None:
    _, top = d1.b1_top(F(), genre, metric, n)
    if len(top) == 0:
        return None
    lev = top["tag"].tolist()[::-1]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=("Tag applications (times used)", "Movies with the tag"))
    for i, (col, colr) in enumerate((("tag_count", FD_WITH), ("movie_count", FD_HI)), start=1):
        v = top[col].to_numpy(float)
        fig.add_trace(go.Bar(y=top["tag"], x=v, orientation="h", marker_color=colr, text=[fd_n(a) for a in v],
                             textposition="outside", textfont=dict(size=10),
                             hovertemplate="%{y}: %{text}<extra></extra>"), row=1, col=i)
        fig.update_xaxes(range=expand(0, v.max(), 0, .25), row=1, col=i)
    bar_text(fig)
    gg(fig, 560, title=f"B-1. Top {len(top)} tags in {genre}",
       subtitle="Ordered by: " + ("tag applications" if metric == "tag_count" else "number of movies"),
       bargap=0.1, title_pad=30)
    fig.update_yaxes(categoryorder="array", categoryarray=lev, tickmode="array", tickvals=lev, showgrid=False, tickfont=dict(size=10))
    fig.update_annotations(font=dict(size=10.5, color="#1A1A1A"))
    return fig


def finding_b1() -> None:
    gl = genre_lists()
    side, main = st.columns([3, 9], gap="medium")
    with side, well("b1"):
        genre = st.selectbox("Genre", gl["b"], key="d1_b1_genre")
        n = st.slider("Top N tags", min_value=5, max_value=30, step=1, key="d1_b1_n")
        met = st.radio("Rank tags by", list(B1_METRICS), format_func=B1_METRICS.get, key="d1_b1_metric")
    with main:
        x, top = d1.b1_top(F(), genre, met, n)
        fig = fig_b1(genre, met, n)
        if fig is None:
            vmsg("No tag data for this genre.")
            return
        show(fig, key="d1_b1_plot")
        t1 = x.iloc[int(np.argmax(x["tag_count"].to_numpy()))]
        t2 = x.iloc[int(np.argmax(x["movie_count"].to_numpy()))]
        ov = d1.b1_overlap(x, n)
        html(note(esc(f'Most used tag in {genre}: "{t1["tag"]}" ({fd_n(t1["tag_count"])} applications in '
                      f'{fd_n(t1["movie_count"])} movies). Tag appearing in the most movies: "{t2["tag"]}" '
                      f'({fd_n(t2["movie_count"])} movies, {fd_n(t2["tag_count"])} applications).'),
                  f"Only {ov} of the top {n} tags by applications are also in the top {n} by number of movies: "
                  "a tag that is used a lot is not necessarily spread across many movies."))
        table(pd.DataFrame({"Rank": range(1, len(top) + 1), "Tag": top["tag"].tolist(),
                            "Tag applications": [fd_n(a) for a in top["tag_count"]],
                            "Movies with the tag": [fd_n(a) for a in top["movie_count"]],
                            "Applications per tagged movie": [f"{a:.2f}" for a in top["applications_per_movie"]]}),
              num_cols=("Rank",))


def _b2_defaults(genre: str) -> tuple:
    """Shiny's selection for a genre: 296 / 79132, or the two most rated movies."""
    ids, _ = movie_list(genre)
    a = 296 if 296 in ids else (ids[0] if ids else None)
    b = 79132 if 79132 in ids else (ids[1] if len(ids) >= 2 else a)
    return a, b


def _b2_reset() -> None:
    """observeEvent(input$b2_genre): new movie lists, 296 / 79132 (or the two most rated) selected."""
    st.session_state["d1_b2_a"], st.session_state["d1_b2_b"] = _b2_defaults(st.session_state["d1_b2_genre"])


@st.cache_data(show_spinner=False)
def fig_b2(mid: int, genre: str, n: int, color: str) -> go.Figure | None:
    info = movie_info(mid, genre)
    tt = info["tags"].head(n)
    if len(tt) == 0:
        return None
    v = tt["tag_count"].to_numpy(float)
    fig = go.Figure(go.Bar(y=tt["tag"], x=v, orientation="h", marker_color=color, text=[fd_n(a) for a in v],
                           textposition="outside", textfont=dict(size=10.5),
                           hovertemplate="%{y}: %{text} applications<extra></extra>"))
    bar_text(fig)
    gg(fig, 430, title=ptxt(info["title"]), subtitle=f"Top {len(tt)} tags", xlab="Tag applications", bargap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=tt["tag"].tolist()[::-1], tickmode="array", tickvals=tt["tag"].tolist()[::-1], showgrid=False,
                     tickfont=dict(size=10))
    fig.update_xaxes(range=expand(0, v.max(), 0, .2))
    return fig


def finding_b2() -> None:
    gl = genre_lists()
    side, main = st.columns([3, 9], gap="medium")
    with side, well("b2"):
        genre = st.selectbox("Genre", gl["r"], key="d1_b2_genre", on_change=_b2_reset)
        ids, labels = movie_list(genre)
        da, db = _b2_defaults(genre)
        for k in ("d1_b2_a", "d1_b2_b"):          # a stale id falls back to the genre's selection like Shiny
            for kk in (k, f"_sticky_{k}"):
                if kk in st.session_state and st.session_state[kk] not in labels:
                    del st.session_state[kk]
        # constant default per genre -> identical widget message on every run (browser message cache)
        ma = sticky_selectbox("Movie A", ids, da, key="d1_b2_a", format_func=labels.get)
        mb = sticky_selectbox("Movie B", ids, db, key="d1_b2_b", format_func=labels.get)
        n = st.slider("Top N tags (max 10 stored)", min_value=1, max_value=10, step=1, key="d1_b2_n")
        html(foot("Movies are listed by number of ratings (most rated first); type to search by title.", "fd-foot"))
    with main:
        a, b = movie_info(ma, genre), movie_info(mb, genre)

        def mk(info: dict, lab: str) -> str:
            tot = info["total_tags"]
            topn = info["tags"]["tag_count"].head(n).sum()
            sub = (f"{fd_n(info['unique_tags']) if info['unique_tags'] is not None else '-'} unique tags | "
                   f"{fd_n(info['rating_count']) if info['rating_count'] is not None else '-'} ratings, mean rating "
                   f"{fd_f(info['rating_mean'], 2)} | top-{min(n, len(info['tags']))} tags = "
                   f"{'-' if isna(tot) else fd_pct(topn / tot, 1)} of all applications")
            return fcard(f"{lab}: {esc(info['title'])}", f"{'-' if isna(tot) else fd_n(tot)} tag applications", sub)

        html(fcards(mk(a, "A"), mk(b, "B")))
        c1, c2 = st.columns(2, gap="small")
        for c, info, mid, colr, key in ((c1, a, ma, FD_WITH, "d1_b2_plot_a"), (c2, b, mb, FD_HI, "d1_b2_plot_b")):
            with c:
                fig = fig_b2(mid, genre, n, colr)
                vmsg("No tag data for this movie.") if fig is None else show(fig, key=key)
        ta, tb = a["tags"]["tag"].head(n).tolist(), b["tags"]["tag"].head(n).tolist()
        shared = [t for t in dict.fromkeys(ta) if t in set(tb)]          # intersect() keeps A's order
        if a["mid"] == b["mid"]:
            msg = "Movie A and Movie B are the same movie. Pick two different movies to compare."
        elif not shared:
            msg = f"The two movies share none of their top {n} tags, although both are {genre} movies."
        else:
            msg = (f"Shared top-{n} tags: {', '.join(shared)}. All other top tags differ, although both are "
                   f"{genre} movies.")
        html(note(esc(msg), "Unique tags counts different tag spellings (e.g. \"tarantino\" and \"quentin "
                            "tarantino\" count separately), so a larger number does not mean proportionally more "
                            "distinct characteristics. Two movies are only an illustration, not a statement about "
                            "the whole genre."))


def _b3_reset() -> None:
    """observeEvent(input$b3_genre): new tag list, "twist ending" (or the most used tag) selected."""
    x = b3_sorted(st.session_state["d1_b3_genre"])
    st.session_state["d1_b3_q"] = ""
    st.session_state["d1_b3_tag"] = "twist ending" if (x["tag"] == "twist ending").any() else x["tag"].iloc[0]


@st.cache_data(show_spinner=False)
def fig_b3(genre: str, tag: str) -> go.Figure:
    x = gts_g(genre)
    top = b3_sorted(genre).head(150)
    sel = x[x["tag"] == tag]
    top = top[top["tag"] != tag]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=top["movie_count"], y=top["tag_count"], mode="markers", text=top["tag"],
                             marker=dict(size=7, color=FD_GREY, opacity=.8),
                             hovertemplate="<b>%{text}</b><br>%{x:,} movies · %{y:,} applications<extra></extra>"))
    fig.add_trace(go.Scatter(x=sel["movie_count"], y=sel["tag_count"], mode="markers+text", text=sel["tag"],
                             textposition="top center", textfont=dict(size=12.5, color=FD_HI, family=FONT),
                             texttemplate="<b>%{text}</b>", marker=dict(size=13, color=FD_HI),
                             hovertemplate="<b>%{text}</b><br>%{x:,} movies · %{y:,} applications<extra></extra>"))
    xs = np.r_[top["movie_count"], sel["movie_count"]].astype(float)
    ys = np.r_[top["tag_count"], sel["tag_count"]].astype(float)
    xr, yr = expand(np.log10(xs.min()), np.log10(xs.max())), expand(np.log10(ys.min()), np.log10(ys.max()))
    lo, hi = 10 ** min(xr[0], yr[0]), 10 ** max(xr[1], yr[1])
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", hoverinfo="skip",
                             line=dict(color="#7F7F7F", dash="dash", width=1)))
    gg(fig, 480, title=f"B-3. Tag applications vs. number of movies ({ptxt(genre)})",
       subtitle="Grey = 150 most used tags | dashed line = 1 application per movie | log scales",
       xlab="Number of movies with the tag", ylab="Tag applications")
    fig.update_xaxes(type="log", range=xr, tickformat=",")
    fig.update_yaxes(type="log", range=yr, tickformat=",")
    return fig


def finding_b3() -> None:
    gl = genre_lists()
    side, main = st.columns([3, 9], gap="medium")
    with side, well("b3"):
        genre = st.selectbox("Genre", gl["b"], key="d1_b3_genre", on_change=_b3_reset)
        x = b3_sorted(genre)
        q = st.text_input("Tag (type to search)", key="d1_b3_q",
                          placeholder=f"search all {fd_n(len(x))} tags")
        opts, n_match = b3_options(genre, q)
        labels = b3_labels(genre)
        if not opts:
            vmsg(f'No tag in {genre} contains "{q.strip()}".')
        else:
            if st.session_state.get("d1_b3_tag") not in opts:
                st.session_state["d1_b3_tag"] = opts[0]
            st.selectbox("Tag", opts, format_func=labels.get, key="d1_b3_tag", label_visibility="collapsed")
            if n_match > len(opts):
                html(foot(f"Showing the {fd_n(len(opts))} most used of {fd_n(n_match)} "
                          f"{'matching ' if q.strip() else ''}tags; type above to search all of them.", "fd-foot"))
        html(foot("Tag applications = how many times the tag was used. Movies = how many different movies it "
                  "appears in. Tags also include actor, director and source names.", "fd-foot"))
    with main:
        tag = st.session_state.get("d1_b3_tag")
        c = d1.b3_card(gts_g(genre), tag) if tag is not None else None
        if c is None:
            return
        r = c["row"]
        html(fcards(fcard("Tag applications", fd_n(r["tag_count"]),
                          f"rank #{fd_n(c['rank_a'])} of {fd_n(c['n_tags'])} tags in {esc(genre)}"),
                    fcard("Movies with the tag", fd_n(r["movie_count"]), f"rank #{fd_n(c['rank_m'])}"),
                    fcard("Applications per tagged movie", f"{r['applications_per_movie']:.2f}",
                          "tag applications / movies")))
        show(fig_b3(genre, tag), key="d1_b3_plot")
        html(note(esc(f'In {genre}, "{r["tag"]}" was applied {fd_n(r["tag_count"])} times across '
                      f'{fd_n(r["movie_count"])} movies, i.e. {r["applications_per_movie"]:.2f} applications per '
                      f'tagged movie (median over all {fd_n(c["n_tags"])} tags of this genre: {c["med_apm"]:.2f}).'),
                  "A high value means the tag is repeated many times on the movies that carry it (often a few "
                  "heavily tagged films), not that it describes most movies of the genre."))


def finding_b() -> None:
    t = d1.FD_TAG_AVAIL
    html(h3("Finding B. Beyond Genres: Audience Tags", "find"),
         story("How do audience-generated tags describe different characteristics of movies within the same genre?",
               "Genres are broad categories. Tags capture mood, narrative, themes and viewer reactions, so movies of "
               "one genre can look very different through tags.",
               "Check whether these tag differences also relate to movie ratings -&gt; Finding C (tags and ratings)."),
         fcards(fcard("Movies in MovieLens 32M", fd_n(t["total"])),
                fcard("Movies with tag records", fd_n(t["tagged"]), fd_pct(t["tagged"] / t["total"])),
                fcard("Movies without tag records", fd_n(t["untagged"]), fd_pct(t["untagged"] / t["total"]))))
    labels = ["B-1. Top tags of a genre", "B-2. Compare two movies", "B-3. Tag usage vs. coverage"]
    for tab, fn in zip(lazy_tabs(labels, key="d1_fb"), (finding_b1, finding_b2, finding_b3)):
        if tab.open:
            with tab:
                fn()


# ===================================================== tab 02 - Finding C
def _c_reset() -> None:
    """observeEvent(input$c_genre): "thought-provoking" (or the most common tag) selected."""
    tags, _ = c_options(st.session_state["d1_c_genre"])
    st.session_state["d1_c_tag"] = "thought-provoking" if "thought-provoking" in tags else tags[0]


@st.cache_data(show_spinner=False)
def fig_c_box(genre: str, tag: str, mn: int) -> go.Figure:
    r = c_res(genre, tag, mn)
    df = r["df"]
    lab_w = f"Tag recorded<br>(n = {fd_n(r['w']['n'])})"
    lab_wo = f"Tag not recorded<br>(n = {fd_n(r['wo']['n'])})"
    fig = go.Figure()
    present = []
    for flag, lab, colr in ((True, lab_w, FD_WITH), (False, lab_wo, FD_GREY)):
        y = df.loc[df["has_tag"] == flag, "rating_mean"].to_numpy(float)
        if len(y) == 0:
            continue
        present.append(lab)
        b = d1.gg_box(y)
        fig.add_trace(go.Box(x=[lab], q1=[b["lower"]], median=[b["middle"]], q3=[b["upper"]],
                             lowerfence=[b["ymin"]], upperfence=[b["ymax"]], width=.55, boxpoints=False,
                             fillcolor=colr, line=dict(color="#333333", width=1), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[lab] * len(b["outliers"]), y=b["outliers"], mode="markers",
                                 marker=dict(size=3.5, color="rgba(0,0,0,0.3)"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[lab], y=[b["mean"]], mode="markers", marker=dict(symbol="diamond", size=11, color="white",
                                                               line=dict(color="black", width=1)),
            hovertemplate=(f"n = {fd_n(b['n'])}<br>mean {b['mean']:.3f}<br>median {b['middle']:.3f}<br>"
                           f"Q1 {b['lower']:.3f} · Q3 {b['upper']:.3f}<extra></extra>")))
    gg(fig, 420, title=ptxt(f'C-1. Movie average ratings: "{tag}" in {genre}'),
       subtitle=f"Movies with {fd_n(mn)}+ ratings | white diamond = group mean", ylab="Movie average rating",
       boxmode="overlay")
    fig.update_xaxes(categoryorder="array", categoryarray=present, tickfont=dict(size=10.5))
    return fig


@st.cache_data(show_spinner=False)
def fig_c_strat(genre: str, tag: str, mn: int) -> go.Figure | None:
    s = c_res(genre, tag, mn)["strat"]
    s = s[s["gap"].notna()]
    if len(s) == 0:
        return None
    small = np.where(s["n_with"] < 10, "Fewer than 10 tagged movies", "10+ tagged movies")
    fig = go.Figure()
    for lev, colr in (("10+ tagged movies", FD_WITH), ("Fewer than 10 tagged movies", FD_GREY)):
        m = small == lev
        if not m.any():
            continue
        t = s[m]
        lab = [f"{g:+.3f}<br>({fd_n(a)} tagged / {fd_n(b)} not)"
               for g, a, b in zip(t["gap"], t["n_with"], t["n_without"])]
        fig.add_trace(go.Bar(x=t["band"], y=t["gap"], name=lev, width=.6, marker_color=colr, text=lab,
                             textposition="outside", textfont=dict(size=9),
                             hovertemplate="%{x}: %{y:+.3f}<extra></extra>"))
    bar_text(fig)
    v = s["gap"].to_numpy(float)
    gg(fig, 420, title="C-2. Difference within rating-count bands",
       subtitle="Mean rating (tag recorded) - mean rating (tag not recorded)", xlab="Ratings per movie",
       ylab="Difference in mean movie rating", legend=True, legend_y=-0.2)
    fig.update_xaxes(categoryorder="array", categoryarray=[b for b in d1.C_BANDS if b in set(s["band"])])
    fig.update_yaxes(range=expand(min(0, v.min()), max(0, v.max()), .2, .25))
    fig.add_hline(y=0, line=dict(color="#4D4D4D", width=1))
    return fig


def finding_c() -> None:
    f, gl = F(), genre_lists()
    c_note = ("Compared groups: movies where the tag was recorded vs. movies that have other tags but not this one "
              "(movies with no tags at all are excluded). One movie = one value (its average rating)."
              + (f" The saved data starts at {fd_n(f.c_base)} ratings per movie." if f.c_base > 20 else ""))
    html(h3("Finding C. Tags and Ratings", "find"),
         story("Within the same genre, how do movie rating distributions differ between movies with and without a "
               "selected audience tag?",
               "If tagged movies are rated differently inside the same genre, tags may carry information beyond the "
               "genre label. But tagged movies also have far more ratings, so the raw gap can be misleading.",
               "Check whether the tag-rating relationship survives after accounting for popularity and user rating "
               "habits; ultimately compare genre-based and tag-based explanatory power."))
    side, main = st.columns([3, 9], gap="medium")
    with side, well("c"):
        genre = st.selectbox("Genre", gl["c"], key="d1_c_genre", on_change=_c_reset)
        tags, labels = c_options(genre)
        if st.session_state.get("d1_c_tag") not in labels:
            _c_reset()
        tag = st.selectbox("Tag (recorded on 30+ movies in this genre)", tags, format_func=labels.get,
                           key="d1_c_tag")
        mn = st.selectbox("Minimum ratings per movie", f.c_choices, key="d1_c_min")
        html(foot(c_note, "fd-foot"))
    with main:
        r = c_res(genre, tag, mn)
        html(fcards(fcard("Movies with the tag", fd_n(r["w"]["n"]), esc(f'"{tag}" recorded')),
                    fcard("Movies without the tag", fd_n(r["wo"]["n"]), "other tags recorded, this one not"),
                    fcard("Mean difference (with - without)", fd_sgn(r["mean_diff"]), "simple comparison"),
                    fcard("Weighted difference by rating-count band", fd_sgn(r["wdiff"]), "similar rating volume")))
        c1, c2 = st.columns(2, gap="small")
        with c1:
            if len(r["df"]) == 0:
                vmsg("No movies for this genre and minimum rating count.")
            else:
                show(fig_c_box(genre, tag, mn), key="d1_c_box")
        with c2:
            fs = fig_c_strat(genre, tag, mn)
            if fs is None:
                vmsg("Both groups are needed in at least one rating-count band.")
            else:
                show(fs, key="d1_c_strat")
        html(h4("Group summary"))
        w, wo = r["w"], r["wo"]
        if w["n"] + wo["n"] == 0:
            vmsg("No movies for this genre and minimum rating count.")
        else:
            cnt = lambda c: "-" if isna(c) else fd_n(round(c))
            table(pd.DataFrame({
                "Statistic": ["Number of movies", "Mean rating", "Median rating", "Q1", "Q3", "IQR",
                              "Median ratings per movie"],
                "Tag recorded": [fd_n(w["n"]), fd_f(w["mean"]), fd_f(w["median"]), fd_f(w["q1"]), fd_f(w["q3"]),
                                 fd_f(w["iqr"]), cnt(w["cnt"])],
                "Tag not recorded": [fd_n(wo["n"]), fd_f(wo["mean"]), fd_f(wo["median"]), fd_f(wo["q1"]),
                                     fd_f(wo["q3"]), fd_f(wo["iqr"]), cnt(wo["cnt"])],
                "Difference (with - without)": ["", fd_sgn(r["mean_diff"]), fd_sgn(r["median_diff"]), "", "", "", ""]}))
        html(h4("Comparison within rating-count bands"))
        s = r["strat"]
        if len(s):
            table(pd.DataFrame({"Ratings per movie": s["band"].tolist(),
                                "Movies (tag recorded)": [fd_n(a) for a in s["n_with"]],
                                "Movies (not recorded)": [fd_n(a) for a in s["n_without"]],
                                "Mean (recorded)": [fd_f(a) for a in s["mean_with"]],
                                "Mean (not recorded)": [fd_f(a) for a in s["mean_without"]],
                                "Difference": [fd_sgn(a) for a in s["gap"]]}))
        if not (w["n"] > 0 and wo["n"] > 0):
            vmsg("At least one movie is needed in each group (try a lower minimum rating count or another tag).")
        else:
            md = r["mean_diff"]
            dir_ = "higher" if md > 0 else ("lower" if md < 0 else "the same")
            html(note(esc(f'Among {genre} movies with {fd_n(mn)}+ ratings, movies with the tag "{tag}" '
                          f"(n = {fd_n(w['n'])}) have a {dir_} average rating than movies without it "
                          f"(n = {fd_n(wo['n'])}): mean difference {fd_sgn(md)}, median difference "
                          f"{fd_sgn(r['median_diff'])}."),
                      "Comparing only movies with similar numbers of ratings (bands weighted by band size), the "
                      f"difference is {fd_sgn(r['wdiff'])}.",
                      "<b>Caution: </b>very few movies carry this tag, so the numbers are unstable." if w["n"] < 10
                      else "",
                      "This is a descriptive association, not a causal effect. \"Not recorded\" means nobody "
                      "recorded the tag, not that the movie lacks that feature. Tagged movies tend to have many more "
                      "ratings, so the raw gap shrinks when rating volume is taken into account."))


def tab_findings() -> None:
    labels = ["Finding A", "Finding B", "Finding C"]
    for tab, fn in zip(lazy_tabs(labels, key="d1_find"), (finding_a, finding_b, finding_c)):
        if tab.open:
            with tab:
                fn()


# ===================================================================== render
def render() -> None:
    inject_css(D1_CSS)
    keep_state(DEFAULTS)
    fns = (tab_overview, tab_findings, tab_features, tab_experiment, tab_selection, tab_final, tab_conclusion)
    for tab, fn in zip(lazy_tabs(TABS, key="data1_tab"), fns):
        if tab.open:
            with tab:
                fn()
