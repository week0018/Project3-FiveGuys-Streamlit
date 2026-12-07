"""Data1 tab: loaders and live calculations.

Mirrors data1_module.R (tabs 01, 03-07; CSV results of the precomputed Ridge
experiment) and data1_findings_module.R (tab 02; Findings A, B, C, which are
descriptive group summaries computed live from small precomputed tables).
R semantics kept: quantile type 7 (= numpy 'linear'), group order = first
appearance (data.table `by=`), stable sorts (R order()), cut(right = FALSE).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import DATA_DIR

D1_DIR = DATA_DIR / "data1"
FD_DIR = D1_DIR / "findings"

FD_STAT_CHOICES = {            # label -> column (fd_stat_choices)
    "Mean": "mean_rating", "Median": "median_rating", "Q1 (25th pct)": "Q1",
    "Q3 (75th pct)": "Q3", "IQR": "IQR", "Movie count": "movie_count"}
FD_TAG_AVAIL = {"total": 87585, "tagged": 51323, "untagged": 36262}
C_BANDS = ["20-99", "100-499", "500-1,999", "2,000+"]


# =============================================================== tabs 01, 03-07
def load_results() -> dict:
    rd = lambda f: pd.read_csv(D1_DIR / f)
    return {"summary": rd("step11_model_summary.csv"), "boot": rd("step11_bootstrap_intervals.csv"),
            "strata": rd("step11_strata_summary.csv"), "paired": rd("step11_paired_differences.csv"),
            "cfg10": rd("step10_config_summary.csv"), "lam": rd("step10_lambda_boundary_frequency.csv"),
            "val91": rd("step91_candidate_validation_summary.csv"), "pareto": rd("pareto_results.csv"),
            "conc": rd("concentration_summary.csv"), "feat": rd("final_feature_summary.csv"),
            "split": rd("step78_split_summary.csv")}


def final_values(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """long_sum(): Baseline / Genre / Tag / Genre + Tag for one metric."""
    s = summary.set_index("config")
    return pd.DataFrame({
        "model": ["Baseline", "Genre", "Tag", "Genre + Tag"],
        "value": [summary[f"baseline_{metric}"].iloc[0], s.loc["Genre", metric],
                  s.loc["Tag_N13", metric], s.loc["GenrePlusTag_N13", metric]]})


def pareto_candidate(pareto: pd.DataFrame, min_movies: int, min_users: float) -> pd.Series:
    p = pareto[(pareto["min_movies"] == min_movies) & (pareto["min_users"] == float(min_users))]
    return p.iloc[0]


def paired_rows(paired: pd.DataFrame, comparison: str) -> pd.DataFrame:
    return paired[paired["comparison"] == comparison]


def strata_reduction(strata: pd.DataFrame) -> pd.DataFrame:
    """concl_strata: (Genre - Tag) / Genre user-macro RMSE per activity stratum."""
    g = strata[strata["config"] == "Genre"]
    t = strata[strata["config"] == "Tag_N13"].set_index("stratum")["user_macro_rmse"]
    return pd.DataFrame({"q": [f"Q{s}" for s in g["stratum"]],
                         "red": ((g["user_macro_rmse"] - t.reindex(g["stratum"]).to_numpy())
                                 / g["user_macro_rmse"]).to_numpy()})


# ================================================= ggplot2 statistics (charts)
def gg_bins(x: np.ndarray, binwidth: float | None = None, bins: int | None = None,
            boundary: float | None = None) -> pd.DataFrame:
    """ggplot2 stat_bin(): breaks from bin_breaks_width/bin_breaks_bins, intervals
    closed on the right with the 1e-8 fuzz, include.lowest. Returns xmin/xmax/count."""
    x = np.asarray(x, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    if binwidth is None:                       # bin_breaks_bins()
        width = (hi - lo) / (bins - 1) if hi > lo else 0.1
        boundary = lo - width / 2
    else:
        width = float(binwidth)
        boundary = width / 2 if boundary is None else boundary
    shift = np.floor((lo - boundary) / width)
    origin = boundary + shift * width
    max_x = hi + (1 - 1e-08) * width
    n = int(np.floor((max_x - origin) / width + 1e-10))          # R seq(from, to, by)
    br = origin + np.arange(n + 1) * width
    if len(br) == 1:
        br = np.array([br[0], br[0] + width])
    fuzz = 1e-08 * float(np.median(np.diff(br)))
    fuzzy = br + np.r_[-fuzz, np.full(len(br) - 1, fuzz)]
    idx = np.maximum(np.searchsorted(fuzzy, x, side="left"), 1) - 1   # (b0,b1] ... + lowest
    cnt = np.bincount(idx, minlength=len(br) - 1)[:len(br) - 1]
    return pd.DataFrame({"xmin": br[:-1], "xmax": br[1:], "count": cnt})


def gg_box(y: np.ndarray, coef: float = 1.5) -> dict:
    """ggplot2 stat_boxplot(): type-7 quartiles, whiskers to the most extreme points
    within coef * IQR, the rest are outliers."""
    y = np.asarray(y, dtype=float)
    q = r_quantile(y, [0, .25, .5, .75, 1])
    iqr = q[3] - q[1]
    out = (y < q[1] - coef * iqr) | (y > q[3] + coef * iqr)
    ymin, ymax = q[0], q[4]
    if out.any():
        keep = np.r_[q[1:4], y[~out]]
        ymin, ymax = keep.min(), keep.max()
    return {"ymin": ymin, "lower": q[1], "middle": q[2], "upper": q[3], "ymax": ymax,
            "outliers": y[out], "mean": y.mean(), "n": len(y)}


# ======================================================================= tab 02
@dataclass
class FindingsData:
    a_ratings: pd.DataFrame       # all rated movies x genre (Finding A, movie level)
    ratings: pd.DataFrame         # 100+ ratings, with title (Finding C, B-2)
    movie_unique: pd.DataFrame    # unique tags per movie x genre
    mtags: pd.DataFrame           # (genre, tag, movieId) for the selectable Finding C tags
    topt: pd.DataFrame            # Finding C tag options per genre
    gts: pd.DataFrame             # genre x tag stats (B-1, B-3)
    mtop: pd.DataFrame            # top tags per movie (B-2)
    mts: pd.DataFrame             # total tags per movie (B-2)
    uc: pd.DataFrame              # user comparison (Finding A, user level)
    top_genre_users: pd.DataFrame
    a_base: int
    a_choices: list
    a_default: int
    c_base: int
    c_choices: list
    c_default: int


def load_findings() -> FindingsData:
    rd = lambda f: pd.read_parquet(FD_DIR / f)
    a = rd("genre_ratings.parquet")
    r = rd("movie_ratings.parquet")
    a_base = int(a["rating_count"].min())
    c_base = int(r["rating_count"].min())
    a_choices = [x for x in [1, 5, 10, 20, 50, 100, 200, 500, 1000] if x >= a_base]
    c_choices = [x for x in [20, 50, 100, 200, 500, 1000, 2000] if x >= c_base]
    for df in (a, r):
        df["genre"] = df["genre"].astype(str)
    gts = rd("genre_tag_stats.parquet")
    gts["genre"] = gts["genre"].astype(str)
    mtags = rd("movie_tags_options.parquet")
    mtags["genre"] = mtags["genre"].astype(str)
    mtags["tag"] = mtags["tag"].astype(str)
    topt = rd("tag_options.parquet")
    topt["genre"] = topt["genre"].astype(str)
    mu = rd("movie_unique_tags.parquet")
    mu["genre"] = mu["genre"].astype(str)
    uc = rd("user_comparison.parquet")
    uc["top_genre"] = uc["top_genre"].astype(object)
    return FindingsData(
        a_ratings=a, ratings=r, movie_unique=mu, mtags=mtags, topt=topt, gts=gts,
        mtop=rd("movie_top_tags.parquet"), mts=rd("movie_tag_summary.parquet"), uc=uc,
        top_genre_users=rd("top_genre_users.parquet"),
        a_base=a_base, a_choices=a_choices, a_default=20 if 20 in a_choices else a_choices[0],
        c_base=c_base, c_choices=c_choices, c_default=100 if 100 in c_choices else c_choices[0])


def r_quantile(x, probs) -> np.ndarray:
    """stats::quantile(type = 7) with R's own arithmetic, (1 - h) * x[lo] + h * x[hi].
    numpy's 'linear' method interpolates differently and can differ in the last
    bit, which matters when values sit exactly on a box-plot fence."""
    x = np.sort(np.asarray(x, dtype=float))
    idx = (len(x) - 1) * np.atleast_1d(np.asarray(probs, dtype=float))
    lo = np.floor(idx).astype(int)
    hi = np.ceil(idx).astype(int)
    qs = x[lo].copy()
    h = idx - lo
    i = (idx > lo) & (x[hi] != qs)
    qs[i] = (1 - h[i]) * qs[i] + h[i] * x[hi[i]]
    return qs


def _q(x: np.ndarray, p: float) -> float:
    return float(r_quantile(x, p)[0]) if len(x) else np.nan      # R quantile type 7


# ---------------------------------------------------------- Finding A: movies
def a_stats(d: FindingsData, min_ratings: int) -> pd.DataFrame:
    x = d.a_ratings[d.a_ratings["rating_count"] >= min_ratings]
    rows = []
    for g, s in x.groupby("genre", sort=False)["rating_mean"]:
        v = s.to_numpy()
        q1, q3 = _q(v, .25), _q(v, .75)
        rows.append({"genre": g, "movie_count": len(v), "mean_rating": v.mean(),
                     "median_rating": float(np.median(v)), "Q1": q1, "Q3": q3, "IQR": q3 - q1})
    return pd.DataFrame(rows)


def order_by(df: pd.DataFrame, col: str) -> list:
    """Levels in increasing order of col; ties keep row order (R order())."""
    return df.sort_values(col, kind="stable")[["genre"]].iloc[:, 0].tolist()


# ----------------------------------------------------------- Finding A: users
def u_subset(d: FindingsData, k: int, top_genre: str | None = "All") -> pd.DataFrame:
    x = d.uc[(d.uc["top_count"] >= k) & (d.uc["other_count"] >= k)]
    if top_genre and top_genre != "All":
        x = x[x["top_genre"] == top_genre]
    return x


def u_summary(x: pd.DataFrame) -> dict:
    df = x["difference"].to_numpy()
    return {"n": len(df), "mean": df.mean(), "median": float(np.median(df)),
            "q1": _q(df, .25), "q3": _q(df, .75),
            "pos": np.mean(df > 0), "neg": np.mean(df < 0), "zero": np.mean(df == 0)}


def u_by_top_genre(d: FindingsData, k: int) -> pd.DataFrame:
    x = d.uc[(d.uc["top_count"] >= k) & (d.uc["other_count"] >= k) & d.uc["top_genre"].notna()]
    g = x.groupby("top_genre", sort=False)["difference"]
    return pd.DataFrame({"users": g.size(), "pos_rate": g.apply(lambda v: np.mean(v > 0)),
                         "mean_diff": g.mean()}).reset_index()


def u_sensitivity(d: FindingsData, k_sel: int, top_genre: str) -> list[dict]:
    rows = []
    for k in sorted({1, 3, 5, k_sel}):
        x = u_subset(d, k, top_genre)
        if len(x) == 0:
            continue
        diff = x["difference"].to_numpy()
        rows.append({"k": k, "users": len(x), "mean": diff.mean(), "pos": np.mean(diff > 0)})
    return rows


# -------------------------------------------------------------- Finding B
def gts_genre(d: FindingsData, genre: str) -> pd.DataFrame:
    x = d.gts[d.gts["genre"] == genre]
    return x[x["tag"].notna()]


def b1_top(d: FindingsData, genre: str, metric: str, n: int):
    x = gts_genre(d, genre)
    other = "movie_count" if metric == "tag_count" else "tag_count"
    x = x.sort_values([metric, other], ascending=False, kind="stable")
    return x, x.head(n)


def b1_overlap(x: pd.DataFrame, n: int) -> int:
    top_a = x.sort_values("tag_count", ascending=False, kind="stable")["tag"].head(n)
    top_m = x.sort_values("movie_count", ascending=False, kind="stable")["tag"].head(n)
    return len(set(top_a) & set(top_m))


def movie_choices(d: FindingsData, genre: str) -> pd.DataFrame:
    x = d.ratings[d.ratings["genre"] == genre]
    return x.sort_values("rating_count", ascending=False, kind="stable")


def movie_info(d: FindingsData, mid: int, genre: str) -> dict:
    tt = d.mtop[(d.mtop["movieId"] == mid) & d.mtop["tag"].notna()]
    tt = tt.sort_values("tag_count", ascending=False, kind="stable")
    r = d.ratings[(d.ratings["movieId"] == mid) & (d.ratings["genre"] == genre)]
    u = d.movie_unique
    uq = u.loc[(u["movieId"] == mid) & (u["genre"] == genre), "unique_tags"]
    j = d.mts.loc[d.mts["movieId"] == mid, "total_tags"]
    return {"mid": mid,
            "title": r["title"].iloc[0] if len(r) else f"movieId {mid}",
            "tags": tt,
            "total_tags": float(j.iloc[0]) if len(j) else np.nan,
            "unique_tags": int(uq.iloc[0]) if len(uq) else None,
            "rating_count": int(r["rating_count"].iloc[0]) if len(r) else None,
            "rating_mean": float(r["rating_mean"].iloc[0]) if len(r) else np.nan}


def b3_card(x: pd.DataFrame, tag: str) -> dict | None:
    row = x[x["tag"] == tag]
    if len(row) == 0:
        return None
    row = row.iloc[0]
    return {"row": row,
            "rank_a": int((x["tag_count"] > row["tag_count"]).sum()) + 1,
            "rank_m": int((x["movie_count"] > row["movie_count"]).sum()) + 1,
            "n_tags": len(x), "med_apm": float(np.median(x["applications_per_movie"]))}


# -------------------------------------------------------------- Finding C
def c_tag_options(d: FindingsData, genre: str) -> pd.DataFrame:
    o = d.topt[(d.topt["genre"] == genre) & d.topt["tag"].notna()]
    return o.sort_values("tagged_movie_count", ascending=False, kind="stable")


def c_res(d: FindingsData, genre: str, tag: str, min_ratings: int) -> dict:
    rt = d.ratings[(d.ratings["genre"] == genre) & (d.ratings["rating_count"] >= min_ratings)].copy()
    ids = d.mtags.loc[(d.mtags["genre"] == genre) & (d.mtags["tag"] == tag), "movieId"]
    rt["has_tag"] = rt["movieId"].isin(set(ids))
    rt["band"] = pd.cut(rt["rating_count"], bins=[20, 100, 500, 2000, np.inf],
                        labels=C_BANDS, right=False)

    def one(s: pd.DataFrame) -> dict:
        if len(s) == 0:
            return {k: np.nan for k in ("mean", "median", "q1", "q3", "iqr", "cnt")} | {"n": 0}
        v = s["rating_mean"].to_numpy()
        q1, q3 = _q(v, .25), _q(v, .75)
        return {"n": len(s), "mean": v.mean(), "median": float(np.median(v)), "q1": q1, "q3": q3,
                "iqr": q3 - q1, "cnt": float(np.median(s["rating_count"]))}

    w, wo = one(rt[rt["has_tag"]]), one(rt[~rt["has_tag"]])
    rows = []
    for b in C_BANDS:
        s = rt[rt["band"] == b]
        sw, so = s[s["has_tag"]], s[~s["has_tag"]]
        rows.append({"band": b, "n_with": len(sw), "n_without": len(so),
                     "mean_with": sw["rating_mean"].mean() if len(sw) else np.nan,
                     "mean_without": so["rating_mean"].mean() if len(so) else np.nan})
    strat = pd.DataFrame(rows)
    strat["gap"] = strat["mean_with"] - strat["mean_without"]
    strat["total"] = strat["n_with"] + strat["n_without"]
    strat = strat[strat["total"] > 0].reset_index(drop=True)
    ok = strat["gap"].notna()
    wdiff = (float(np.average(strat.loc[ok, "gap"], weights=strat.loc[ok, "total"]))
             if ok.any() else np.nan)
    return {"df": rt, "w": w, "wo": wo, "strat": strat, "wdiff": wdiff,
            "mean_diff": w["mean"] - wo["mean"], "median_diff": w["median"] - wo["median"],
            "genre": genre, "tag": tag, "min": min_ratings}
