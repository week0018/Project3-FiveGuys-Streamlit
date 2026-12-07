"""Data2 tab: loaders and live calculations (mirrors data2_module.R).

Only the movie explorer computes something live: cosine similarity of one
movie's 100-d dialogue vector with all 34,290 movies (a single mat-vec).
The title-similarity robustness check is NOT computed live: its K = 5 / 10 results
were produced by the Shiny module's own code (tools/export_rds.R "d2_seq") and are
read from data/data2/title_check.json. title_check_recompute() re-implements it
only so tools/verify.py can cross-check those numbers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import DATA_DIR

D2_DIR = DATA_DIR / "data2"

SRC_ORDER = ["random", "popularity", "genre", "tag", "tag_raw", "subtitle"]
SRC_LABEL = {"random": "Random movies", "popularity": "Most-liked movies", "genre": "Genre",
             "tag": "Tags (reduced)", "tag_raw": "Tags (full)", "subtitle": "Dialogue"}
SRC_COLOR = {"random": "#D1D5DB", "popularity": "#9CA3AF", "genre": "#CC2027",
             "tag": "#F9C63D", "tag_raw": "#70483C", "subtitle": "#48945C"}


@dataclass
class Data2:
    ids: np.ndarray
    Z: np.ndarray            # float32, 34,290 x 100
    Zn: np.ndarray           # rows scaled to length 1 (cosine)
    meta: pd.DataFrame       # same row order as Z
    gsets: list
    ord: np.ndarray          # row order by lower-case title (R's order(tolower()))
    genre_map_idx: np.ndarray
    bg_idx: np.ndarray
    top_genres: list
    example_order: np.ndarray
    genre_terms: pd.DataFrame
    eda: dict
    cmp: dict
    summary: dict
    row_of: dict             # movieId -> row


def load_tables() -> dict:
    """The small result files (enough for the top cards, Coverage and the comparison tab)."""
    rd = lambda f: pd.read_csv(D2_DIR / f, keep_default_na=False, na_values=[""])
    eda = {k: rd(f) for k, f in {"funnel": "eda_funnel.csv", "year": "eda_coverage_year.csv",
                                  "pop": "eda_coverage_pop.csv", "genre": "eda_coverage_genre.csv",
                                  "overlap": "eda_overlap.csv",
                                  "neighbors": "eda_genre_neighbors.csv"}.items()}
    cmp = {k: rd(f) for k, f in {"summary": "cmp_summary.csv", "diff": "cmp_diff.csv",
                                  "by_pop": "cmp_by_pop.csv", "sens": "cmp_sensitivity.csv",
                                  "examples": "cmp_examples.csv"}.items()}
    cmp["info"] = json.loads((D2_DIR / "cmp_info.json").read_text())
    return {"eda": eda, "cmp": cmp, "genre_terms": rd("subs_genre_terms.csv"),
            "summary": json.loads((D2_DIR / "subs_summary.json").read_text())}


def load(tables: dict | None = None) -> Data2:
    tb = tables or load_tables()
    e = np.load(D2_DIR / "subs_embed.npz")
    ids = e["movieId"]
    Z = e["Z"]
    Z64 = Z.astype(np.float64)
    Zn = Z64 / np.maximum(np.sqrt((Z64 ** 2).sum(axis=1)), 1e-9)[:, None]
    meta = pd.read_parquet(D2_DIR / "subs_meta.parquet")
    gsets = [set(g.split("|")) - {"", "(no genres listed)"} for g in meta["genres"]]
    return Data2(ids=ids, Z=Z, Zn=Zn, meta=meta, gsets=gsets, ord=e["title_order"] - 1,
                 genre_map_idx=e["genre_map_idx"] - 1, bg_idx=e["bg_idx"] - 1,
                 top_genres=[str(x) for x in e["top_genres"]],
                 example_order=e["example_order"],
                 genre_terms=tb["genre_terms"], eda=tb["eda"], cmp=tb["cmp"], summary=tb["summary"],
                 row_of={int(m): i for i, m in enumerate(ids)})


def neighbours(d: Data2, row: int, k: int) -> dict:
    """sel() reactive: k most cosine-similar movies to `row` (excluding itself)."""
    k = min(k, len(d.ids) - 1)
    sims = d.Zn @ d.Zn[row]
    sims[row] = -np.inf
    top = np.argsort(-sims, kind="stable")[:k]
    shared = [len(d.gsets[row] & d.gsets[i]) > 0 for i in top]
    return {"row": row, "top": top, "sims": sims[top], "shared": shared}


def parse_terms(s) -> pd.DataFrame:
    if not isinstance(s, str) or not s:
        return pd.DataFrame({"term": [], "score": []})
    parts = [p.split("|") for p in s.split(";")]
    parts = [p for p in parts if len(p) == 2]
    return pd.DataFrame({"term": [p[0] for p in parts], "score": [float(p[1]) for p in parts]})


def genre_map_df(d: Data2) -> pd.DataFrame:
    main = d.meta["genres"].str.split("|", regex=False).str[0].to_numpy()
    smp = d.genre_map_idx
    cat = np.where(np.isin(main[smp], d.top_genres), main[smp], "Other")
    return pd.DataFrame({"x": d.Z[smp, 0], "y": d.Z[smp, 1], "cat": cat})


def overlap_map(d) -> dict:
    ov = (d["eda"] if isinstance(d, dict) else d.eda)["overlap"]
    return dict(zip(ov["group"], ov["n"]))


def d2_n(x) -> str:                       # format(round(x), big.mark = ",")
    return f"{int(round(float(x))):,}"


def d2_pct(x, k: int = 1) -> str:
    return "-" if x is None or pd.isna(x) else f"{100 * x:.{k}f}%"


def cov_notes(eda: dict, total: int, with_subs: int) -> list[str]:
    """d2_cov_notes(): the sentences under the coverage charts."""
    notes = [f"Subtitles were found for {d2_n(with_subs)} of {d2_n(total)} MovieLens movies "
             f"({d2_pct(with_subs / total)})."]
    yr = eda["year"]
    pre, post = yr[yr["year"] <= 2018], yr[yr["year"] > 2018]
    if len(pre) and len(post) and post["n_movies"].sum() > 0:
        notes.append(f"Movies released up to 2018: {d2_pct(pre['n_subs'].sum() / pre['n_movies'].sum())} have "
                     f"subtitles; released after 2018: {d2_pct(post['n_subs'].sum() / post['n_movies'].sum())} "
                     "(the subtitle collection is the 2018 version).")
    p = eda.get("pop")
    if p is not None and len(p) > 1:
        hi, lo = p.loc[p["share"].idxmax()], p.loc[p["share"].idxmin()]     # which.max: first maximum
        notes.append(f"Coverage is highest for movies with {hi['pop']} ratings ({100 * hi['share']:.0f}%) and "
                     f"lowest for {lo['pop']} ratings ({100 * lo['share']:.0f}%), so the analysed movies lean "
                     "towards popular titles.")
    g = eda.get("genre")
    if g is not None:
        g = g[g["n_movies"] >= 100]
        if len(g) > 1:
            hi, lo = g.loc[g["share"].idxmax()], g.loc[g["share"].idxmin()]
            notes.append(f"By genre, coverage ranges from {100 * lo['share']:.0f}% ({lo['genre']}) to "
                         f"{100 * hi['share']:.0f}% ({hi['genre']}).")
    ov = dict(zip(eda["overlap"]["group"], eda["overlap"]["n"]))
    if "Genre + tag + subtitles" in ov:
        notes.append(f"{d2_n(ov['Genre + tag + subtitles'])} movies have a genre label, tags and subtitles, so "
                     "these are the movies on which genre, tag and dialogue information can be compared fairly.")
    return notes


def cmp_note_lines(df: pd.DataFrame) -> list[str]:
    """cmp_text: one sentence per pairwise comparison."""
    out = []
    for _, r in df.iterrows():
        iv = f"(interval {r['ci_low']:+.3f} to {r['ci_high']:+.3f})"
        if r["ci_low"] > 0:
            out.append(f"{r['comparison']}: {r['mean_diff']:+.3f}; the first is closer to the reference list {iv}.")
        elif r["ci_high"] < 0:
            out.append(f"{r['comparison']}: {r['mean_diff']:+.3f}; the second is closer to the reference list {iv}.")
        else:
            out.append(f"{r['comparison']}: {r['mean_diff']:+.3f}; no clear difference {iv}.")
    return out


# ------------------------------------------- title-similarity robustness check
def load_title_check() -> dict:
    """Precomputed results of the Shiny robustness check (keys "5" and "10")."""
    raw = json.loads((D2_DIR / "title_check.json").read_text(encoding="utf-8"))
    out = {}
    for k in ("5", "10"):
        r = raw[f"K{k}"]
        out[k] = {"summary": pd.DataFrame(r["summary"]), "n_queries": int(r["n_queries"]), "k": int(r["k"]),
                  "title_share": float(r["title_share"]), "status_before": r["status_before"],
                  "status_after": r["status_after"]}
    out["query_movieIds"] = [int(x) for x in raw["query_movieIds"]]
    return out


def title_check_table(res: dict) -> pd.DataFrame:
    """output$seq_table."""
    x = res["summary"]
    pct = lambda v: [f"{100 * a:.1f}%" for a in v]
    return pd.DataFrame({"Genre": x["genre"], "Before filtering": pct(x["before"]), "After filtering": pct(x["after"]),
                         "Random baseline": pct(x["random"]), "Title-similar share": pct(x["title_share"]),
                         "Query-genre pairs": x["query_genre_pairs"].astype(int)})


def title_check_note(res: dict) -> list[str]:
    """output$seq_note (two paragraphs)."""
    return [f"The analysis sampled {res['n_queries']} query movies. On average, {100 * res['title_share']:.1f}% of the "
            "original top-K neighbours were title-similar. Compare the before/after values to assess sensitivity.",
            "Important: title similarity is not proof that two movies are sequels. The sample and top-100 candidate "
            "limit make this a faster robustness diagnostic, not an exact reproduction of the original full-data "
            "estimate."]


_STOP = {"the", "a", "an", "of", "and", "in", "on", "to", "for", "with", "from", "at", "by"}


def title_tokens(x: str) -> list[str]:
    """d2_seq_title_tokens()."""
    x = str(x).lower()
    x = re.sub(r"\([0-9]{4}\)", " ", x)
    x = re.sub(r"\b(episode|part|chapter|volume|vol)\s+[0-9ivx]+\b", " ", x, flags=re.ASCII)
    x = re.sub(r"\b[0-9]+\b", " ", x, flags=re.ASCII)
    x = re.sub(r"[^a-z0-9]+", " ", x)
    z = list(dict.fromkeys(x.strip().split())) if x.strip() else []
    return [t for t in z if t not in _STOP]


def title_similar(a: list[str], b: list[str]) -> bool:
    if not a or not b:
        return False
    sa, sb = set(a), set(b)
    common = len(sa & sb)
    return common >= 2 and (sa == sb or common / len(sa | sb) >= 0.5)


def title_check_recompute(d: Data2, query_ids: list[int], k: int) -> dict:
    """Python version of the seq_result() eventReactive (used by verify.py only)."""
    n = len(d.ids)
    k = min(k, n - 1)
    toks = {}
    tok = lambda i: toks.setdefault(i, title_tokens(d.meta["title"].iat[i]))
    counts: dict[str, int] = {}
    for g in d.gsets:
        for x in g:
            counts[x] = counts.get(x, 0) + 1
    cand_n = min(n - 1, 100)
    rows = []
    for mid in query_ids:
        r = d.row_of[mid]
        sims = d.Zn @ d.Zn[r]
        sims[r] = -np.inf
        ranked = np.argsort(-sims, kind="stable")
        cands, before = ranked[:cand_n], ranked[:k]
        flag = np.array([title_similar(tok(r), tok(j)) for j in cands])
        after = cands[~flag][:k]
        tshare = float(flag[:k].mean())
        for g in sorted(d.gsets[r]):
            rows.append({"genre": g,
                         "before": float(np.mean([g in d.gsets[j] for j in before])),
                         "after": float(np.mean([g in d.gsets[j] for j in after])) if len(after) else np.nan,
                         "random": max(0.0, (counts.get(g, 0) - 1) / (n - 1)), "title_share": tshare})
    raw = pd.DataFrame(rows)
    agg = raw.groupby("genre").agg(before=("before", "mean"), after=("after", "mean"), random=("random", "mean"),
                                   title_share=("title_share", "mean"), query_genre_pairs=("before", "size"))
    return {"summary": agg.reset_index(), "n_queries": len(query_ids), "k": k,
            "title_share": float(raw["title_share"].mean())}


def cmp_sel(d: Data2, scope: str, metric: str, K: int) -> pd.DataFrame:
    sm = d.cmp["summary"]
    sm = sm[(sm["scope"] == scope) & (sm["metric"] == metric) & (sm["K"] == K)]
    order = [s for s in SRC_ORDER if s in set(sm["source"])]
    return sm.set_index("source").loc[order].reset_index()


def cmp_diff(d: Data2, scope: str, metric: str, K: int) -> pd.DataFrame:
    df = d.cmp["diff"]
    return df[(df["scope"] == scope) & (df["metric"] == metric) & (df["K"] == K)].reset_index(drop=True)


def sens_table(d: Data2) -> pd.DataFrame:
    t = d.cmp["sens"]
    t = t[(t["scope"] == "all") & (t["K"] == 10)]
    settings = list(dict.fromkeys(t["setting"]))
    srcs = [s for s in SRC_ORDER if s in set(t["source"])]
    tab = {"Setting (overlap, K = 10)": settings}
    for s in srcs:
        col = []
        for setting in settings:
            v = t.loc[(t["setting"] == setting) & (t["source"] == s), "mean"]
            col.append(f"{v.iloc[0]:.3f}" if len(v) else "-")
        tab[SRC_LABEL[s]] = col
    return pd.DataFrame(tab)


def example_choices(d: Data2) -> pd.DataFrame:
    """Unique query movies in R's title order (collation exported from R)."""
    u = d.cmp["examples"].drop_duplicates("query_movieId").set_index("query_movieId")
    return u.loc[d.example_order, ["query_title"]].reset_index()


def example_table(d: Data2, qid: int) -> pd.DataFrame:
    e = d.cmp["examples"]
    e = e[e["query_movieId"] == qid]
    ranks = sorted(e["rank"].unique())

    def col_for(src: str) -> list:
        x = e[e["source"] == src].set_index("rank").reindex(ranks)
        out = []
        for _, r in x.iterrows():
            t = "" if pd.isna(r["title"]) else str(r["title"])
            if src != "reference" and str(r["in_reference"]).lower() == "true":
                t += " ✔"
            out.append(t)
        return out

    return pd.DataFrame({"Rank": ranks, "Liked by the same viewers": col_for("reference"),
                         "Genre": col_for("genre"), "Tags": col_for("tag"),
                         "Dialogue": col_for("subtitle")})
