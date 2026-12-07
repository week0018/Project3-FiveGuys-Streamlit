"""Data2 tab - port of data2_module.R (Project3-Shiny-App), incl. the title-similarity
robustness check that the updated module adds inside "What the dialogue says".

Everything shown comes from the precomputed result files in data/data2. Only the
movie explorer computes live (cosine similarity of one 100-d dialogue vector with
all 34,290 movies). The robustness check is not recomputed: its K = 5 / 10 results
were produced by the Shiny module's own server code (tools/export_rds.R "d2_seq")
and appear when the button is pressed, exactly like Shiny's eventReactive().
Layout follows the Shiny grid (sidebarLayout = grey well width 3 + main width 9,
fluidRow column(6) pairs); plot heights are the Shiny plotOutput heights.
"""
from __future__ import annotations

import html as _html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import components as cp
from core.charts import gg, gg_axis, gg_breaks, ptxt, show
from core.theme import inject_css
from core.ui import keep_state, lazy_tabs, sticky_selectbox
from logic import data1_calc as d1
from logic import data2_calc as d2
from logic.data2_calc import SRC_COLOR, SRC_LABEL, SRC_ORDER, d2_n, d2_pct

COL = {"with": "#48945C", "hi": "#CC2027", "grey": "#D1D5DB", "nb": "#F9C63D"}          # d2_col
GENRE_PAL = ["#CC2027", "#F9C63D", "#48945C", "#70483C", "#E8865A", "#8FBF9F"]           # d2_genre_pal
SEQ_COL = {"After title filtering": "#CC2027", "Before title filtering": "#48945C",
           "Random baseline": "#D1D5DB"}

TABS = ["Coverage: who has subtitles?", "What the dialogue says", "Genre vs tags vs dialogue", "Movie explorer"]
SCOPES = {"all": "All movies", "within_genre": "Only movies sharing a genre"}
MEASURES = {"overlap": "Overlap with the reference list", "colike_sim": "Average similarity of the picked movies"}

# Shiny defaults (selected = ... / value = ...)
DEFAULTS = {"d2_g_genre": "Drama", "d2_g_n": 15, "d2_seq_k": 5,
            "d2_cmp_scope": "all", "d2_cmp_k": 10, "d2_cmp_metric": "overlap",
            "d2_k": 5}                     # d2_movie (default 296): sticky_selectbox()

D2_CSS = """
.d2-foot { font-size: 12px; color: #888888; margin-top: 8px; line-height: 1.5; }
.d2-cards { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
.d2-card { flex: 1; min-width: 150px; background: #F7F8FA; border: 1px solid #E5E7EB; border-radius: 10px;
  padding: 12px 16px; }
.d2-card-label { font-size: 12px; color: #777777; letter-spacing: .3px; }
.d2-card-value { font-size: 26px; font-weight: 800; color: #48945C; line-height: 1.25; }
.d2-card-sub { font-size: 12px; color: #888888; }
.d2-note { background: #F3F8F4; border-left: 4px solid #48945C; padding: 12px 16px; border-radius: 6px;
  margin-top: 12px; font-size: 14px; line-height: 1.6; color: #202124; }
.d2-note p { margin: 0 0 6px 0; }
.d2-h4 { font-size: 17px; font-weight: 700; margin: 26px 0 12px 0; color: #202124; }
.d2-p { font-size: 14px; color: #202124; margin: 0 0 10px; line-height: 1.45; }
.d2-hr { border: 0; border-top: 1px solid #EEEEEE; margin: 20px 0; }
.d2-head h4 { font-size: 17px; font-weight: 700; margin: 0 0 10px; color: #202124; }
.d2-val { color: #888; font-size: 14px; margin: 8px 0; }
table.d2-tbl { width: auto; border-collapse: collapse; font-size: 13px; color: #202124; margin: 4px 0 10px; }
table.d2-tbl.full { width: 100%; }
table.d2-tbl th { background: #F7F8FA; color: #4B5563; font-weight: 700; text-align: left; padding: 6px 12px;
  border-bottom: 1px solid #E5E7EB; }
table.d2-tbl td { padding: 6px 12px; border-top: 1px solid #EEF0F3; vertical-align: top; }
table.d2-tbl td.num, table.d2-tbl th.num { text-align: right; }

/* Shiny sidebarPanel (.well restyled by d2_css) */
[class*="st-key-d2well"] { background: #F7F8FA; border: 1px solid #E5E7EB; border-radius: 10px; padding: 19px;
  gap: 0.9rem; --rail: #DDE4EA; }
/* Bootstrap labels are bold */
.st-key-analysis_card [data-testid="stWidgetLabel"] p { font-weight: 700; font-size: 14px; color: #333; }
/* inner tabs: grey labels, the active one in ink with the green underline */
.st-key-analysis_card [data-testid="stTab"] { color: #777777; }
.st-key-analysis_card [data-testid="stTab"][aria-selected="true"] { color: #202124; }
.st-key-analysis_card [data-testid="stTab"]:hover { color: #48945C; }
/* radio buttons and the action button in the Data2 green */
.st-key-analysis_card [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
  background-color: #48945C !important; border-color: #48945C !important; }
.st-key-d2_seq_run button { background: #48945C; border-color: #48945C; color: #fff; border-radius: 8px; }
.st-key-d2_seq_run button:hover { background: #3b7a4c; border-color: #3b7a4c; color: #fff; }
.st-key-d2_seq_run button:focus:not(:active) { border-color: #3b7a4c; color: #fff; }
"""


# ===================================================================== helpers
def esc(x) -> str:
    return _html.escape(str(x))


def html(*parts: str) -> None:
    st.html("".join(parts))


def card(label: str, value: str, sub: str | None = None) -> str:
    s = f'<div class="d2-card-sub">{esc(sub)}</div>' if sub is not None else ""
    return (f'<div class="d2-card"><div class="d2-card-label">{esc(label)}</div>'
            f'<div class="d2-card-value">{esc(value)}</div>{s}</div>')


def cards(*cs: str | None) -> str:
    return '<div class="d2-cards">' + "".join(c for c in cs if c) + "</div>"


def note(*paras: str | None) -> str:                   # d2_note(): one <p> per non-NULL argument
    return '<div class="d2-note">' + "".join(f"<p>{esc(p)}</p>" for p in paras if p) + "</div>"


def h4(t: str) -> str:
    return f'<div class="d2-h4">{esc(t)}</div>'


def foot(t: str) -> str:
    return f'<div class="d2-foot">{esc(t)}</div>'


def table(df: pd.DataFrame, num_cols=(), full: bool = False) -> None:   # renderTable(): numbers right-aligned
    cp.table(df, cls="full" if full else "", num_cols=num_cols, base="d2-tbl")


def vmsg(text: str) -> None:
    if text:
        st.html(f'<div class="d2-val">{esc(text)}</div>')


def well(key: str):
    return st.container(key=f"d2well_{key}")


def expand(lo: float, hi: float, lo_mult: float = .05, hi_mult: float = .05) -> list[float]:
    span = hi - lo
    return [lo - lo_mult * span, hi + hi_mult * span]


def d2g(fig: go.Figure, height: int, title: str, subtitle: str = "", xlab: str = "", ylab: str = "",
        legend: bool = False, **layout) -> go.Figure:
    """d2_theme(): theme_minimal(13), grid #EEF0F3, bold 13px title, grey 10px subtitle, legend at the bottom."""
    gg(fig, height, title=title, xlab=xlab, ylab=ylab, legend=legend, title_size=13, **layout)
    t = f"<b>{ptxt(title)}</b>"
    if subtitle:
        t += f"<br><span style='font-size:10px;color:#777777'>{ptxt(subtitle)}</span>"
    fig.update_layout(title_text=t, title_font_color="#202124")
    ax = dict(gridcolor="#EEF0F3", tickfont=dict(color="#4B5563", size=10.5),
              title_font=dict(color="#4B5563", size=13))
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    return fig


def cat_axis(fig: go.Figure, levels: list, axis: str = "y") -> None:
    """Discrete axis in ggplot level order (first level at the bottom / left), all labels shown."""
    kw = dict(type="category", categoryorder="array", categoryarray=levels, tickmode="array", tickvals=levels)
    (fig.update_yaxes if axis == "y" else fig.update_xaxes)(**kw)


def bar_text(fig: go.Figure, size: float = 9.6) -> None:
    fig.update_traces(cliponaxis=False, textangle=0, constraintext="none", textfont=dict(size=size, color="#1A1A1A"),
                      selector=dict(type="bar"))


def vline(fig: go.Figure, x: float, color: str, dash: str = "dash", width: float = 1.1) -> None:
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="y domain", xref="x",
                  line=dict(color=color, dash=dash, width=width), layer="above")


# ======================================================================= data
@st.cache_resource(show_spinner=False)
def TB() -> dict:
    """Small result tables: top cards, Coverage and the comparison tab need nothing else."""
    return d2.load_tables()


@st.cache_resource(show_spinner="Loading the dialogue vectors…")
def T() -> d2.Data2:
    """Embedding + movie metadata (only the dialogue tab and the movie explorer)."""
    return d2.load(TB())


@st.cache_resource(show_spinner=False)
def SEQ() -> dict:
    return d2.load_title_check()


@st.cache_resource(show_spinner=False)
def ov_map() -> dict:
    return d2.overlap_map(TB())


@st.cache_resource(show_spinner=False)
def genres() -> list[str]:
    return sorted(TB()["genre_terms"]["genre"].unique())


@st.cache_resource(show_spinner=False)
def movie_options() -> tuple[list[int], dict]:
    t = T()
    ids = [int(t.ids[i]) for i in t.ord]                        # Shiny: choices in order(tolower(title))
    return ids, dict(zip(ids, t.meta["title"].to_numpy()[t.ord]))


@st.cache_resource(show_spinner=False)
def example_options() -> tuple[list[int], dict]:
    x = d2.example_choices(TB_as_obj())
    ids = x["query_movieId"].astype(int).tolist()
    return ids, dict(zip(ids, x["query_title"]))


class _Tables:                                                  # attribute view of TB() for logic helpers
    def __init__(self, tb: dict, example_order):
        self.cmp, self.eda, self.example_order = tb["cmp"], tb["eda"], example_order


@st.cache_resource(show_spinner=False)
def TB_as_obj() -> _Tables:
    # R's collation order of the example titles is stored with the embedding; read only that array
    e = np.load(d2.D2_DIR / "subs_embed.npz")
    return _Tables(TB(), e["example_order"])


@st.cache_data(show_spinner=False, max_entries=64)
def neighbours(mid: int, k: int) -> dict:
    t = T()
    return d2.neighbours(t, t.row_of[mid], k)


# ======================================================================= top
def top_cards() -> None:
    sm = TB()["summary"]
    hd = bool(sm["high_dimensional"]) if "high_dimensional" in sm else sm["n_terms"] > sm["n_movies"]
    html(foot("Data: English movie subtitles (OpenSubtitles, OPUS v2018), linked to MovieLens through the IMDb id. "
              "Each movie's dialogue is turned into a TF-IDF word vector and reduced with SVD."),
         '<div style="height:20px"></div>',
         cards(card("Movies analysed", d2_n(sm["n_movies"])),
               card("Variables (words)", d2_n(sm["n_terms"]),
                    f"more than the {d2_n(sm['n_movies'])} movies: p > n" if hd else "fewer than the movies: p < n"),
               card("SVD components", str(sm["svd_components"]), f"{100 * sm['svd_explained_variance']:.1f}% of variance"),
               card("Genre overlap of text neighbours", f"{sm['genre_jaccard_text_neighbors']:.2f}",
                    f"random pairs: {sm['genre_jaccard_random_pairs']:.2f}")
               if "genre_jaccard_text_neighbors" in sm else None))


# ================================================================== Coverage
@st.cache_data(show_spinner=False)
def fig_funnel() -> go.Figure:
    f = TB()["eda"]["funnel"]
    steps = f["step"].tolist()
    fig = go.Figure(go.Bar(y=steps, x=f["n"], orientation="h", marker_color=COL["with"], width=.9,
                           text=[d2_n(v) for v in f["n"]], textposition="outside",
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    bar_text(fig)
    d2g(fig, 400, "From the zip file to the analysed movies", "Each step keeps only part of the data", xlab="Number")
    cat_axis(fig, steps[::-1])
    mx = float(f["n"].max())
    tv, _ = gg_breaks([0, mx * 1.25])                           # labelled like R: 0e+00, 1e+05, ...
    fig.update_xaxes(range=[0, mx * 1.25], tickmode="array", tickvals=tv, ticktext=[f"{v:.0e}" for v in tv])
    return fig


@st.cache_data(show_spinner=False)
def fig_pop() -> go.Figure:
    p = TB()["eda"]["pop"]
    lv = p["pop"].astype(str).tolist()
    fig = go.Figure(go.Bar(x=lv, y=p["share"] * 100, marker_color=COL["with"], width=.9,
                           text=[f"{s * 100:.0f}%<br>n={d2_n(n)}" for s, n in zip(p["share"], p["n_movies"])],
                           textposition="outside",
                           hovertemplate="%{x} ratings: %{y:.1f}% with subtitles<extra></extra>"))
    bar_text(fig, 9.4)
    d2g(fig, 400, "Coverage by popularity", "More-rated movies are more likely to have subtitles",
        xlab="Number of ratings of the movie", ylab="% of movies with subtitles")
    cat_axis(fig, lv, "x")
    gg_axis(fig, "y", expand(0, 115))
    return fig


@st.cache_data(show_spinner=False)
def fig_year() -> go.Figure:
    yr = TB()["eda"]["year"]
    yr = yr[yr["n_movies"] >= 20]
    mx = float(yr["n_movies"].max())
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yr["year"], y=yr["n_movies"], marker_color=COL["grey"], width=.9,
                         hovertemplate="%{x}: %{y:,} movies<extra></extra>"))
    fig.add_trace(go.Scatter(x=yr["year"], y=yr["share"] * mx, mode="lines+markers",
                             line=dict(color=COL["hi"], width=1.9), marker=dict(color=COL["hi"], size=4.5),
                             customdata=yr["share"] * 100,
                             hovertemplate="%{x}: %{customdata:.1f}% with subtitles<extra></extra>"))
    d2g(fig, 400, "Coverage by release year", "Release year from the movie title; years with 20+ movies",
        xlab="Release year", ylab="Movies per release year", bargap=0.1, margin=dict(l=10, r=10, t=12, b=10))
    rng = expand(0, mx)
    x0, x1 = float(yr["year"].min()) - .45, float(yr["year"].max()) + .45
    gg_axis(fig, "x", expand(x0, x1))
    gg_axis(fig, "y", rng)
    tv2, tt2 = gg_breaks([v / mx * 100 for v in rng])
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[v / mx * 100 for v in rng], showgrid=False,
                                  tickmode="array", tickvals=tv2, ticktext=tt2, zeroline=False, showline=False,
                                  automargin=True, ticks="",
                                  tickfont=dict(color="#4B5563", size=10.5),
                                  title=dict(text="% with subtitles (red line)", font=dict(color="#4B5563", size=13))))
    fig.add_trace(go.Scatter(x=[None], y=[None], yaxis="y2", showlegend=False, hoverinfo="skip"))
    return fig


@st.cache_data(show_spinner=False)
def fig_cov_genre() -> go.Figure:
    g = TB()["eda"]["genre"].sort_values("share", kind="stable")
    ov = ov_map()
    fig = go.Figure(go.Bar(y=g["genre"], x=g["share"] * 100, orientation="h", marker_color=COL["with"], width=.9,
                           text=[f"{s * 100:.0f}%  (n={d2_n(n)})" for s, n in zip(g["share"], g["n_movies"])],
                           textposition="outside",
                           hovertemplate="%{y}: %{x:.1f}% with subtitles<extra></extra>"))
    bar_text(fig, 9.1)
    d2g(fig, 560, "Coverage by genre", "Dashed line = all movies; a movie counts in each of its genres",
        xlab="% of the genre's movies with subtitles")
    cat_axis(fig, g["genre"].tolist())
    gg_axis(fig, "x", expand(0, 125))
    vline(fig, 100 * ov["With subtitles"] / ov["All MovieLens movies"], "#4D4D4D")
    return fig


def tab_coverage() -> None:
    eda, ov = TB()["eda"], ov_map()
    total, ws = ov["All MovieLens movies"], ov["With subtitles"]
    html(cards(card("MovieLens movies", d2_n(total)),
               card("With subtitles (analysed)", d2_n(ws), f"{d2_pct(ws / total)} of all"),
               card("Tagged movies that have subtitles", d2_n(ov["Tag + subtitles"]),
                    f"{d2_pct(ov['Tag + subtitles'] / ov['With tags'])} of tagged")
               if "Tag + subtitles" in ov and "With tags" in ov else None,
               card("Genre + tag + subtitles", d2_n(ov["Genre + tag + subtitles"]), "movies in the comparison")
               if "Genre + tag + subtitles" in ov else None))
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show(fig_funnel())
    with c2:
        show(fig_pop())
    show(fig_year())
    show(fig_cov_genre())
    html(h4("Which movies can be compared?"))
    o = eda["overlap"]
    table(pd.DataFrame({"Group": o["group"], "Movies": [d2_n(v) for v in o["n"]],
                        "Share of all MovieLens movies": [d2_pct(v / total) for v in o["n"]]}))
    nt = d2.cov_notes(eda, total, ws)
    html(note("What the numbers say. " + nt[0], " ".join(nt[1:]) if len(nt) > 1 else None))


# ================================================== What the dialogue says
@st.cache_data(show_spinner=False)
def fig_len_hist() -> go.Figure:
    w = T().meta["n_words"].to_numpy(float)
    med = float(np.median(w))
    lx = np.log10(w)
    b = d1.gg_bins(lx, bins=40)                                   # stat_bin on the log10-transformed scale
    fig = go.Figure(go.Bar(x=(b["xmin"] + b["xmax"]) / 2, y=b["count"], width=b["xmax"] - b["xmin"],
                           marker=dict(color=COL["with"], line=dict(color="white", width=0.6)),
                           customdata=np.c_[10 ** b["xmin"], 10 ** b["xmax"]],
                           hovertemplate="%{customdata[0]:,.0f} - %{customdata[1]:,.0f} words: "
                                         "%{y:,} movies<extra></extra>"))
    d2g(fig, 420, "How long is a movie's dialogue?",
        f"Median {d2_n(med)} words (dashed line); shortest movies were removed (500+ words)",
        xlab="Words of dialogue per movie (log scale)", ylab="Number of movies", bargap=0)
    lo, hi = float(b["xmin"].min()), float(b["xmax"].max())
    rng = expand(lo, hi)
    tv = [k for k in range(int(np.floor(rng[0])), int(np.ceil(rng[1])) + 1) if rng[0] <= k <= rng[1]]
    fig.update_xaxes(range=rng, tickmode="array", tickvals=tv, ticktext=[f"{10 ** k:,}" for k in tv])
    gg_axis(fig, "y", expand(0, float(b["count"].max())))
    vline(fig, np.log10(med), COL["hi"])
    return fig


@st.cache_data(show_spinner=False)
def fig_genre_map() -> go.Figure:
    t = T()
    df = d2.genre_map_df(t)
    lv = t.top_genres + ["Other"]
    pal = dict(zip(t.top_genres, (GENRE_PAL * 2)[:len(t.top_genres)])) | {"Other": COL["grey"]}
    fig = go.Figure()
    for i, c in enumerate(lv):
        m = (df["cat"] == c).to_numpy()
        fig.add_trace(go.Scatter(x=df["x"].to_numpy(np.float32)[m], y=df["y"].to_numpy(np.float32)[m], mode="markers",
                                 name=c, legendrank=i, marker=dict(color=pal[c], size=3, opacity=.6),
                                 hovertemplate=f"{ptxt(c)}<extra></extra>"))
    d2g(fig, 420, "Do genres separate in dialogue space?", "First two SVD components; colour = first listed genre",
        xlab="Component 1", ylab="Component 2", legend=True, legend_y=-0.2)
    fig.update_layout(legend=dict(itemsizing="constant", traceorder="normal"))
    gg_axis(fig, "x", expand(float(df["x"].min()), float(df["x"].max())))
    gg_axis(fig, "y", expand(float(df["y"].min()), float(df["y"].max())))
    return fig


@st.cache_data(show_spinner=False)
def fig_genre_nb() -> go.Figure:
    nb = TB()["eda"]["neighbors"].sort_values("lift", kind="stable")
    lv = nb["genre"].tolist()
    fig = go.Figure()
    # dodge: levels "5 most similar..." (lower bar) then "Any random movie"
    fig.add_trace(go.Bar(y=lv, x=nb["same_genre_rate"] * 100, orientation="h", marker_color=COL["with"],
                         name="5 most similar movies by dialogue", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(y=lv, x=nb["baseline"] * 100, orientation="h", marker_color=COL["grey"],
                         name="Any random movie", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    mx = float(max((nb["same_genre_rate"] * 100).max(), (nb["baseline"] * 100).max()))
    d2g(fig, 560, "Does dialogue recover a movie's genre?",
        "For movies of a genre: share of their dialogue neighbours with the same genre",
        xlab="% that also have the genre", legend=True, legend_y=-0.15, barmode="group", bargap=.2,
        bargroupgap=.0625)
    cat_axis(fig, lv)
    gg_axis(fig, "x", expand(0, mx))
    return fig


@st.cache_data(show_spinner=False)
def g_terms(genre: str, n: int) -> pd.DataFrame:
    gt = TB()["genre_terms"]
    return gt[gt["genre"] == genre].sort_values("rank", kind="stable").head(n)


@st.cache_data(show_spinner=False)
def fig_g(genre: str, n: int) -> go.Figure:
    x = g_terms(genre, n)
    terms = x["term"].tolist()
    fig = go.Figure(go.Bar(y=terms, x=x["diff_vs_all"], orientation="h", marker_color=COL["hi"], width=.9,
                           text=[f"{v:.3f}" for v in x["diff_vs_all"]], textposition="outside",
                           hovertemplate="%{y}: %{x:.5f}<extra></extra>"))
    bar_text(fig, 9.4)
    d2g(fig, 430, f"Words that stand out in {genre}", f"Based on {d2_n(x['n_movies'].iloc[0])} movies",
        xlab="Higher than the all-movie average")
    cat_axis(fig, terms[::-1])
    gg_axis(fig, "x", [0, float(x["diff_vs_all"].max()) * 1.2])
    return fig


@st.cache_data(show_spinner=False)
def fig_seq(k: int) -> go.Figure:
    res = SEQ()[str(k)]
    df = res["summary"]
    lv = df["genre"].tolist()[::-1]                             # factor(levels = rev(genre)): first row on top
    fig = go.Figure()
    for m, col in (("After title filtering", "after"), ("Before title filtering", "before"),
                   ("Random baseline", "random")):                # alphabetical fill levels = dodge order
        fig.add_trace(go.Bar(y=df["genre"], x=df[col] * 100, orientation="h", name=m, marker_color=SEQ_COL[m],
                             hovertemplate=f"%{{y}}: %{{x:.1f}}% ({m.lower()})<extra></extra>"))
    mx = float((df[["before", "after", "random"]] * 100).max().max())
    d2g(fig, 480, "Genre agreement before and after title filtering",
        f"Up to {res['n_queries']} sampled query movies; K = {res['k']}; title check limited to top 100 candidates",
        xlab="Neighbours sharing the query genre (%)", legend=True, legend_y=-0.18, barmode="group",
        bargap=.18, bargroupgap=.1)
    cat_axis(fig, lv)
    gg_axis(fig, "x", expand(0, mx))
    return fig


def _seq_run() -> None:
    """actionButton: the K selected at the moment of the click decides the result (eventReactive)."""
    st.session_state["d2_seq_runs"] = st.session_state.get("d2_seq_runs", 0) + 1
    st.session_state["d2_seq_res_k"] = st.session_state["d2_seq_k"]


def robustness_check() -> None:
    html('<hr class="d2-hr">', h4("Robustness check: Does title similarity drive genre agreement?"),
         '<p class="d2-p">Checks whether dialogue-neighbour genre agreement remains after excluding movies with '
         'similar titles.</p>',
         '<p class="d2-foot">Title similarity is a heuristic, not verified sequel/franchise metadata. Uses a '
         'reproducible sample of up to 30 query movies.</p>')
    seq = SEQ()
    c1, c2 = st.columns([4, 8], gap="medium")
    with c1:
        st.radio("Number of neighbours (K)", [5, 10], horizontal=True, key="d2_seq_k")
        st.button("Run robustness check", key="d2_seq_run", on_click=_seq_run)
        html(foot("The calculation starts only when you press the button."))
    runs = st.session_state.get("d2_seq_runs", 0)
    with c2:
        status = seq["5"]["status_after"] if runs else seq["5"]["status_before"]     # Shiny's <p> texts
        html(status.replace("<p>", '<p class="d2-p" style="margin-top:4px">'))
    if not runs:
        return
    k = st.session_state["d2_seq_res_k"]
    res = seq[str(k)]
    show(fig_seq(k))
    table(d2.title_check_table(res), num_cols=("Query-genre pairs",))
    html(note(*d2.title_check_note(res)))


def tab_dialogue() -> None:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show(fig_len_hist())
    with c2:
        show(fig_genre_map())
    show(fig_genre_nb())
    nb = TB()["eda"]["neighbors"].sort_values("lift", kind="stable")
    best, worst = nb.iloc[-1], nb.iloc[0]
    html(note(f"Dialogue neighbours share the genre {best['lift']:.1f} times as often as random movies for "
              f"{best['genre']} (the clearest genre), but only {worst['lift']:.1f} times for {worst['genre']}. "
              "This shows what dialogue tells about genre; it does not show what viewers like."))

    html(h4("Words that stand out in each genre"))
    c1, c2 = st.columns([3, 9], gap="medium")
    with c1, well("g"):
        st.selectbox("Genre", genres(), key="d2_g_genre")
        st.slider("Number of words", min_value=5, max_value=20, step=1, key="d2_g_n")
        html(foot("Score = average TF-IDF in this genre minus the average over all movies, so words common to "
                  "every movie are not shown."))
    with c2:
        genre, n = st.session_state["d2_g_genre"], st.session_state["d2_g_n"]
        x = g_terms(genre, n)
        if len(x) == 0:
            vmsg("No words for this genre.")
        else:
            show(fig_g(genre, n))
            table(pd.DataFrame({"Rank": x["rank"].astype(int), "Word": x["term"],
                                "Average TF-IDF in genre": [f"{v:.3f}" for v in x["mean_tfidf"]],
                                "Difference vs all movies": [f"{v:+.3f}" for v in x["diff_vs_all"]]}),
                  num_cols=("Rank",))
        html(foot("Character names and other movie-specific words can show up here. They are a known limit of "
                  "word-count methods."))
    robustness_check()


# ============================================ Genre vs tags vs dialogue
@st.cache_data(show_spinner=False)
def fig_cmp_main(scope: str, metric: str, k: int) -> go.Figure | None:
    sm = d2.cmp_sel(TB_as_obj(), scope, metric, k)
    if len(sm) == 0:
        return None
    lab = [SRC_LABEL[s] for s in sm["source"]]
    fig = go.Figure(go.Bar(
        x=lab, y=sm["mean"], marker_color=[SRC_COLOR[s] for s in sm["source"]], width=.9,
        error_y=dict(type="data", symmetric=False, array=sm["ci_high"] - sm["mean"],
                     arrayminus=sm["mean"] - sm["ci_low"], color="#1A1A1A", thickness=1.1, width=14),
        customdata=np.c_[sm["ci_low"], sm["ci_high"]],
        hovertemplate="%{x}: %{y:.4f}<br>95% interval %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=lab, y=sm["ci_high"], mode="text", text=[f"{v:.3f}" for v in sm["mean"]],
                             textposition="top center", textfont=dict(size=9.6, color="#1A1A1A"),
                             hoverinfo="skip", cliponaxis=False))
    d2g(fig, 440, "Which information is closest to what viewers like together?",
        f"K = {k}; bars = average over {d2_n(sm['n_query'].iloc[0])} query movies, lines = 95% interval",
        ylab=MEASURES[metric])
    cat_axis(fig, lab, "x")
    lo = min(0.0, float(sm["ci_low"].min()))
    hi = float(sm["ci_high"].max())
    gg_axis(fig, "y", [lo, hi + .15 * (hi - lo)])
    return fig


@st.cache_data(show_spinner=False)
def fig_cmp_diff(scope: str, metric: str, k: int) -> go.Figure | None:
    df = d2.cmp_diff(TB_as_obj(), scope, metric, k)
    if len(df) == 0:
        return None
    comp = df["comparison"].tolist()
    fig = go.Figure(go.Scatter(
        x=df["mean_diff"], y=comp, mode="markers", marker=dict(color=COL["with"], size=9),
        error_x=dict(type="data", symmetric=False, array=df["ci_high"] - df["mean_diff"],
                     arrayminus=df["mean_diff"] - df["ci_low"], color=COL["with"], thickness=2, width=0),
        customdata=np.c_[df["ci_low"], df["ci_high"]],
        hovertemplate="%{y}: %{x:+.4f}<br>interval %{customdata[0]:+.4f} to %{customdata[1]:+.4f}<extra></extra>"))
    d2g(fig, 300, "Differences between the kinds of information",
        "Same query movies compared pair by pair; if the line crosses 0 the difference is not clear",
        xlab="Difference (first minus second)")
    cat_axis(fig, comp[::-1])
    lo, hi = min(0.0, float(df["ci_low"].min())), max(0.0, float(df["ci_high"].max()))
    gg_axis(fig, "x", expand(lo, hi))
    fig.update_yaxes(range=expand(0, len(comp) - 1, .6 / max(len(comp) - 1, 1), .6 / max(len(comp) - 1, 1)))
    vline(fig, 0, "#4D4D4D")
    return fig


@st.cache_data(show_spinner=False)
def fig_cmp_pop() -> go.Figure | None:
    bp = TB()["cmp"]["by_pop"]
    if len(bp) == 0:
        return None
    bands = [b for b in ("<500", "500-1,999", "2,000+") if b in set(bp["pop_band"])]
    fig = go.Figure()
    for s in SRC_ORDER:
        x = bp[bp["source"] == s].set_index("pop_band").reindex(bands)
        if x["mean"].isna().all():
            continue
        fig.add_trace(go.Bar(
            x=bands, y=x["mean"], name=SRC_LABEL[s], marker_color=SRC_COLOR[s],
            error_y=dict(type="data", symmetric=False, array=x["ci_high"] - x["mean"],
                         arrayminus=x["mean"] - x["ci_low"], color="#1A1A1A", thickness=1.1, width=5),
            hovertemplate=f"{SRC_LABEL[s]}, %{{x}}: %{{y:.4f}}<extra></extra>"))
    d2g(fig, 420, "Overlap by popularity of the query movie", "All candidate movies",
        xlab="Number of ratings of the query movie",
        ylab=f"Overlap with the reference list (K = {int(bp['K'].iloc[0])})", legend=True, legend_y=-0.17,
        barmode="group", bargap=.15, bargroupgap=.06)
    cat_axis(fig, bands, "x")
    gg_axis(fig, "y", expand(min(0.0, float(bp["ci_low"].min())), float(bp["ci_high"].max())))
    return fig


def cmp_head() -> None:
    info = TB()["cmp"]["info"]
    like_txt = "the top 25% of that user's own ratings" if info["like"] == "top25" else "rated 4.0 or higher"
    html('<p class="d2-p"><b>Question. </b>Viewers who like a movie also like certain other movies. Which kind of '
         'information finds those movies better: the genre, the tags viewers wrote, or the dialogue?</p>',
         foot(f"Method: for each of {d2_n(info['n_query_selected'])} query movies, the reference list is the movies "
              f"that the same viewers liked (a movie is 'liked' if it is in {like_txt}; movie-to-movie cosine "
              "similarity of likes, users who like many movies count less). Each kind of information then picks its "
              "own K most similar movies. We measure how many of them are in the reference list."),
         '<div style="height:20px"></div>',
         cards(card("Movies compared", d2_n(info["n_population"]), "genre + tags + dialogue + ratings"),
               card("Query movies", d2_n(info["n_valid_all"]), f"of {d2_n(info['n_query_selected'])} selected"),
               card("Viewers", d2_n(info["n_users"]), f"{info['min_user_ratings']}+ ratings each"),
               card("Dimensions", f"tags {info['tag_dims']}, dialogue {info['subtitle_dims']}", "genre: about 20 yes/no")))


def tab_compare() -> None:
    cmp_head()
    c1, c2 = st.columns([3, 9], gap="medium")
    with c1, well("cmp"):
        st.radio("Which candidate movies?", list(SCOPES), format_func=SCOPES.get, key="d2_cmp_scope")
        st.radio("K (movies picked per query)", [5, 10, 20], horizontal=True, key="d2_cmp_k")
        st.radio("Measure", list(MEASURES), format_func=MEASURES.get, key="d2_cmp_metric")
        html(foot("Overlap = share of the K picked movies that are also in the K-movie reference list. 'Only movies "
                  "sharing a genre' asks which information separates movies within the same genre."))
    with c2:
        scope, k, metric = (st.session_state["d2_cmp_scope"], st.session_state["d2_cmp_k"],
                            st.session_state["d2_cmp_metric"])
        f = fig_cmp_main(scope, metric, k)
        if f is None:
            vmsg("Not enough query movies for this choice.")
        else:
            show(f)
        f = fig_cmp_diff(scope, metric, k)
        if f is not None:
            show(f)
            lines = d2.cmp_note_lines(d2.cmp_diff(TB_as_obj(), scope, metric, k))
            html(note("What the numbers say. " + lines[0], " ".join(lines[1:]) if len(lines) > 1 else None,
                      "This compares how well each kind of information matches what viewers like together; it is a "
                      "description, not a prediction model, and not a causal effect."))
    html(h4("Does it depend on how popular the movie is?"))
    f = fig_cmp_pop()
    if f is not None:
        show(f)
    html(h4("Do the settings change the answer?"))
    table(d2.sens_table(TB_as_obj()))
    html(foot("'main' = top 25% of each user's ratings and users who like many movies count less. Other rows change "
              "one setting at a time. If the order of the columns stays the same, the answer does not depend on the "
              "setting."))
    html(h4("Look at some examples"))
    ids, labels = example_options()
    if "d2_cmp_ex" not in st.session_state or st.session_state["d2_cmp_ex"] not in labels:
        st.session_state["d2_cmp_ex"] = ids[0]                  # selectInput: first choice
    c1, _ = st.columns([4, 8])
    with c1:
        st.selectbox("Query movie", ids, format_func=labels.get, key="d2_cmp_ex")
    table(d2.example_table(TB_as_obj(), int(st.session_state["d2_cmp_ex"])), num_cols=("Rank",), full=True)
    html(foot("A check mark means the movie is also in the reference list."),
         note("Limits. Only movies that have subtitles, tags, a genre and enough ratings are compared (mostly popular, "
              "older movies). Tags were written by the same group of viewers who rated, so tags and likes may agree "
              "partly for that reason. Dialogue neighbours can include sequels because character names repeat."))


# ============================================================ Movie explorer
@st.cache_data(show_spinner=False, max_entries=256)
def fig_terms(mid: int) -> go.Figure | None:
    t = T()
    tt = d2.parse_terms(t.meta["top_terms"].iat[t.row_of[mid]])
    if len(tt) == 0:
        return None
    terms = tt["term"].tolist()
    fig = go.Figure(go.Bar(y=terms, x=tt["score"], orientation="h", marker_color=COL["with"], width=.9,
                           text=[f"{v:.3f}" for v in tt["score"]], textposition="outside",
                           hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    bar_text(fig, 9.4)
    d2g(fig, 430, "Most characteristic words", "Highest TF-IDF in this movie's dialogue", xlab="TF-IDF")
    cat_axis(fig, terms[::-1])
    gg_axis(fig, "x", [0, float(tt["score"].max()) * 1.2])
    return fig


@st.cache_resource(show_spinner=False)
def map_background() -> tuple[np.ndarray, np.ndarray, list[float], list[float]]:
    t = T()
    bx, by = t.Z[t.bg_idx, 0].astype(np.float32), t.Z[t.bg_idx, 1].astype(np.float32)
    return bx, by, [float(bx.min()), float(bx.max())], [float(by.min()), float(by.max())]


@st.cache_data(show_spinner=False, max_entries=256)
def fig_map(mid: int, k: int) -> go.Figure:
    t = T()
    s = neighbours(mid, k)
    bx, by, xr, yr = map_background()
    top, r = s["top"], s["row"]
    titles = t.meta["title"].to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", marker=dict(color=COL["grey"], size=3.2, opacity=.5),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.Z[top, 0], y=t.Z[top, 1], mode="markers", marker=dict(color=COL["nb"], size=8),
                             text=[ptxt(x) for x in titles[top]], hovertemplate="%{text}<extra>neighbour</extra>"))
    fig.add_trace(go.Scatter(x=[t.Z[r, 0]], y=[t.Z[r, 1]], mode="markers",
                             marker=dict(color=COL["hi"], symbol="asterisk-open", size=16,
                                         line=dict(color=COL["hi"], width=1.8)),
                             text=[ptxt(titles[r])], hovertemplate="%{text}<extra>selected</extra>"))
    d2g(fig, 430, "Where the movie sits", "Red star = selected, yellow = neighbours; first two SVD components",
        xlab="Component 1", ylab="Component 2")
    allx = np.r_[xr, t.Z[top, 0], t.Z[r, 0]]
    ally = np.r_[yr, t.Z[top, 1], t.Z[r, 1]]
    gg_axis(fig, "x", expand(float(allx.min()), float(allx.max())))
    gg_axis(fig, "y", expand(float(ally.min()), float(ally.max())))
    return fig


def tab_explorer() -> None:
    t = T()
    ids, labels = movie_options()
    c1, c2 = st.columns([3, 9], gap="medium")
    with c1, well("mov"):
        sticky_selectbox("Movie (type to search)", ids, 296 if 296 in labels else ids[0], key="d2_movie",
                         format_func=labels.get)
        st.slider("Number of neighbours", min_value=3, max_value=15, step=1, key="d2_k")
        html(foot("Neighbours = movies whose dialogue vectors point in the most similar direction (cosine similarity)."))
    mid, k = int(st.session_state["d2_movie"]), int(st.session_state["d2_k"])
    s = neighbours(mid, k)
    r = s["row"]
    meta = t.meta
    with c2:
        html(f'<div class="d2-head"><h4>{esc(meta["title"].iat[r])}</h4>'
             f'<p class="d2-p">Genres: {esc(meta["genres"].iat[r].replace("|", ", "))}  |  '
             f'{d2_n(meta["n_words"].iat[r])} words of dialogue analysed</p></div>')
        a, b = st.columns(2, gap="medium")
        with a:
            f = fig_terms(mid)
            if f is None:
                vmsg("No characteristic words stored for this movie.")
            else:
                show(f)
        with b:
            show(fig_map(mid, k))
        html(h4("Movies with the most similar dialogue"))
        top = s["top"]
        table(pd.DataFrame({"Movie": meta["title"].to_numpy()[top],
                            "Genres": [g.replace("|", ", ") for g in meta["genres"].to_numpy()[top]],
                            "Similarity": [f"{v:.3f}" for v in s["sims"]],
                            "Shares a genre": ["yes" if x else "no" for x in s["shared"]]}))
        html(note(f'{sum(s["shared"])} of the {len(top)} nearest movies share at least one genre with '
                  f'"{meta["title"].iat[r]}". This only describes similarity of words; it is not a statement about '
                  "what viewers like."))


# ===================================================================== render
def render() -> None:
    inject_css(D2_CSS)
    keep_state(DEFAULTS)
    for k in ("d2_cmp_ex", "d2_seq_runs", "d2_seq_res_k"):        # keep non-default state too
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    top_cards()
    fns = (tab_coverage, tab_dialogue, tab_compare, tab_explorer)
    for tab, fn in zip(lazy_tabs(TABS, key="data2_tab"), fns):
        if tab.open:
            with tab:
                fn()
