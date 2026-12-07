"""Verify the converted data + logic/ functions against the Shiny reference.

    python tools/verify.py

Three kinds of checks:
  * R  : numbers computed in R (tools/r_reference.json, made by export_rds.R "ref")
  * RDS: values stored in the Shiny app's precomputed objects
  * TXT: numbers hard-coded in the Shiny UI text (captions, preview cards, cards)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from core import charts  # noqa: E402
from logic import data1_calc as d1, data2_calc as d2, pca_calc as pc  # noqa: E402

REF = json.loads((APP / "tools" / "r_reference.json").read_text())
SHINY = APP.parent / "Project3-Shiny-App"
results: list[tuple[str, bool, str]] = []


def check(name: str, got, want, tol: float = 1e-9, kind: str = "R") -> None:
    try:
        if isinstance(want, tuple):
            ok = tuple(got) == want
        elif isinstance(want, (list, np.ndarray)):
            g, w = np.asarray(got), np.asarray(want)
            if g.dtype.kind in "fc" or w.dtype.kind in "fc":
                ok = g.shape == w.shape and np.allclose(g.astype(float), w.astype(float), atol=tol, rtol=0)
            else:
                ok = g.shape == w.shape and bool(np.all(g == w))
        elif isinstance(want, float):
            ok = abs(float(got) - want) <= tol
        else:
            ok = got == want
    except Exception as e:  # noqa: BLE001
        ok, got = False, f"error: {e}"
    detail = f"got {got!r:.120} want {want!r:.120}" if not ok else ""
    results.append((f"[{kind}] {name}", bool(ok), detail))


# ====================================================================== PCA
P = pc.load()
S = P.s
# pixels: the Python-read photos reproduce the stored PCA scores of every photo
Zpy = (P.X.astype(np.float64) - P.x_bar) @ P.V
check("catalogue scores from Python-read pixels (max |diff| / max |Z|)",
      float(np.abs(Zpy - P.Z).max() / np.abs(P.Z).max()), 0.0, tol=1e-6, kind="RDS")
Xtr = P.X[S["train_id"] - 1].astype(np.float64)
Xte = P.X[S["test_id"] - 1].astype(np.float64)
Vs = S["V"].astype(np.float64)
check("study train scores from pixels (rel)", float(np.abs((Xtr - S["center"]) @ Vs - S["Ztr"]).max()
      / np.abs(S["Ztr"]).max()), 0.0, tol=1e-6, kind="RDS")
check("study test scores from pixels (rel)", float(np.abs((Xte - S["center"]) @ Vs - S["Zte"]).max()
      / np.abs(S["Zte"]).max()), 0.0, tol=1e-6, kind="RDS")
# V is stored as float32 (half the size): scores of magnitude ~2,000 agree to ~1e-5
check("project(): photo 1, K=20 vs stored Z (V stored float32)", pc.project(P.photo(1), P, 20), P.Z[0, :20],
      tol=1e-3, kind="RDS")
check("F_train recomputed from Ztr/ytr", pc.f_stat(S["Ztr"], S["ytr"]), S["F_train"], tol=1e-8, kind="RDS")
check("F (catalogue PC2) for the PC box plot", pc.f_stat(P.Z[:, [1]], P.category)[0], REF["pca_F_model_pc2"])
check("F (catalogue PC7)", pc.f_stat(P.Z[:, [6]], P.category)[0], REF["pca_F_model_pc7"])
lo, hi = pc.extremes(P, 2)
check("PC2 extremes, low 5 (1-based rows)", lo + 1, REF["pca_extremes_pc2_low"])
check("PC2 extremes, high 5", hi + 1, REF["pca_extremes_pc2_high"])
for pb in (2, 6):
    bs = [charts.boxplot_stats(P.Z[P.category == c, pb - 1]) for c in pc.CATS]
    check(f"box-plot hinges/whiskers like R boxplot() (catalogue PC{pb})",
          [b[k] for b in bs for k in ("lower", "q1", "median", "q3", "upper")], REF[f"pca_box_pc{pb}"])
check("cumulative variance K=20", float(P.var_explained[:20].sum()), REF["pca_cumvar20"])
check("cumulative variance K=50", float(P.var_explained[:50].sum()), REF["pca_cumvar50"])

R = P.results
yte = S["yte"]
eng = list(S["engines"])
check("engine names match results table", eng, R["engine"].tolist(), kind="RDS")
acc = np.array([np.mean(S["preds"][:, i] == yte) for i in range(5)])
check("test accuracy recomputed from stored predictions", acc, R["test_acc"].to_numpy(), kind="RDS")
se = np.sqrt(acc * (1 - acc) / len(yte))
check("95% interval low", acc - 1.96 * se, R["lo"].to_numpy(), kind="RDS")
right = S["preds"] == yte[:, None]
pv = [pc.mcnemar_p(right[:, 0], right[:, i]) for i in range(1, 5)]
check("McNemar p-values recomputed", pv, R["p_vs_original"].to_numpy()[1:], tol=1e-10, kind="RDS")
for e in eng[1:]:
    f = pc.flips(P, e)
    ok_fixed = all(i in set(f["fixed"]) for i in f["picks"]["fixed"])
    ok_broken = all(i in set(f["broken"]) for i in f["picks"]["broken"])
    check(f"flip examples are real fixed/broken photos ({e[:1]})", ok_fixed and ok_broken, True, kind="R")
check("score-plot draw order is a permutation of 1,600", sorted(S["score_order"].tolist()),
      list(range(1, 1601)), kind="R")

# hard-coded / caption numbers
check("preview: original test accuracy 74.0%", pc.pct(P.orig["test_acc"]), "74.0%", kind="TXT")
check("preview: best engine 79.0% (engine 5)", (pc.pct(P.best["test_acc"]), P.best["engine"][:1]),
      ("79.0%", "5"), kind="TXT")
check("caption: PC6 F = 62", round(S["F_train"][5]), 62, kind="TXT")
check("caption: PC15 F = 32", round(S["F_train"][14]), 32, kind="TXT")
check("caption: PC1 added at forward step 8", int(np.where(S["fwd_path"] == 1)[0][0]) + 1, 8, kind="TXT")
check("caption: best pair PC2-PC6, best triple PC2-PC3-PC6, 2nd PC1-PC2-PC4",
      (P.map_stats["map"][2], P.map_stats["map"][3], P.map_stats["map"][4]),
      ("PC2-PC6", "PC2-PC3-PC6", "PC1-PC2-PC4"), kind="TXT")
check("caption: from PC12 on each PC adds < 1%", bool(P.var_explained[10] >= .01 and P.var_explained[11] < .01),
      True, kind="TXT")
check("400 test photos", len(yte), 400, kind="TXT")

# ==================================================================== Data1
D = d1.load_results()
s = D["summary"]
fv = d1.final_values(s, "user_macro_rmse")["value"].to_numpy()
check("preview RMSE Baseline/Genre/Tag/G+T = .906/.893/.840/.837", [f"{x:.3f}" for x in fv],
      ["0.906", "0.893", "0.840", "0.837"], kind="TXT")
g, t, c2 = fv[1], fv[2], fv[3]
check("Tag vs Genre -5.9%", f"{(g - t) / g * 100:.1f}", "5.9", kind="TXT")
check("Genre + Tag vs Tag 0.34%", f"{(t - c2) / t * 100:.2f}", "0.34", kind="TXT")
p = D["paired"]
tv = p[p["comparison"] == "Tag_N13 vs Genre"]
check("78.1% of users improved (781 of 1,000)", (int((tv["rmse_difference"] < 0).sum()), len(tv)), (781, 1000), kind="TXT")
st = D["strata"].set_index(["config", "stratum"])["user_macro_rmse"]
q5 = (st[("Genre", 5)] - st[("Tag_N13", 5)]) / st[("Genre", 5)]
check("Most active users (Q5) -7.7%", f"{q5 * 100:.1f}", "7.7", kind="TXT")
q1 = (st[("Genre", 1)] - st[("Tag_N13", 1)]) / st[("Genre", 1)]
check("Tag-vs-Genre gain 'about 5%' in Q1", round(q1 * 100), 5, kind="TXT")
check("Test rows 46,371", int(s["test_rows"].iloc[0]), 46371, kind="TXT")
gain_g = (fv[0] - g) / fv[0]
check("Tag reaches ~95% of G+T gain over Genre", round((g - t) / (g - c2) * 100), 95, kind="TXT")
feat = D["feat"].set_index("candidate")
check("N13 has 4,185 tag features", int(feat.loc["N13", "n_tag_features"]), 4185, kind="TXT")
check("N13 combined 4,204 features", int(feat.loc["N13", "n_combined_features"]), 4204, kind="TXT")
par = D["pareto"]
dom = sorted(par.loc[~par["is_pareto"].astype(bool), "candidate"])
check("27 of 30 non-dominated; dominated = N02, N04, N08", (int(par["is_pareto"].astype(bool).sum()), dom),
      (27, ["N02", "N04", "N08"]), kind="TXT")
c13 = d1.pareto_candidate(par, 30, 5)
check("slider default (30 movies, 5 authors) = N13", c13["candidate"], "N13", kind="TXT")
check("all 11 result CSVs load", len(D), 11, kind="RDS")
check("genre vs baseline reduction is positive", bool(gain_g > 0), True, kind="TXT")

F = d1.load_findings()
check("Finding A movie table rows (no-genre rows dropped)", len(F.a_ratings), 142730 - 0, kind="RDS") \
    if False else None
check("a_base = 1 and a_choices", (F.a_base, F.a_choices), (1, [1, 5, 10, 20, 50, 100, 200, 500, 1000]))
check("c_base = 100 and c_choices", (F.c_base, F.c_choices), (100, [100, 200, 500, 1000, 2000]))
check("user_comparison rows", len(F.uc), 127747, kind="RDS")
check("genre_tag_stats rows", len(F.gts), 580848, kind="RDS")
check("movie_top_tags rows", len(F.mtop), 295411, kind="RDS")
check("movie_tag_summary rows", len(F.mts), 51323, kind="RDS")
check("tag options rows", len(F.topt), 9478, kind="RDS")

ra = pd.read_csv(APP / "tools" / "ref_fa_movie_min20.csv").set_index("genre").sort_index()
pa = d1.a_stats(F, 20).set_index("genre").sort_index()
for col in ["movie_count", "mean_rating", "median_rating", "Q1", "Q3", "IQR"]:
    check(f"Finding A movie-level (min 20): {col} for all genres", pa[col].to_numpy(), ra[col].to_numpy(), tol=1e-9)
names = ["n", "mean", "median", "q1", "q3", "pos", "neg", "zero"]
for k in (1, 3, 5):
    us = d1.u_summary(d1.u_subset(F, k, "All"))
    check(f"Finding A user-level summary k={k}", [us[n] for n in names], REF[f"fa_user_k{k}"], tol=1e-9)
ud = d1.u_summary(d1.u_subset(F, 1, "Drama"))
check("Finding A user-level, Top Genre = Drama", [ud["n"], ud["mean"], ud["pos"]], REF["fa_user_k1_drama"])
check("'about 73% rated their favourite genre higher'", round(d1.u_summary(d1.u_subset(F, 1))["pos"] * 100), 73, kind="TXT")
_, top10 = d1.b1_top(F, "Drama", "tag_count", 10)
check("B-1 Drama top 10 by applications", top10["tag"].tolist(), REF["fb_b1_drama_top10_tag_count"])
_, top10m = d1.b1_top(F, "Drama", "movie_count", 10)
check("B-1 Drama top 10 by movies", top10m["tag"].tolist(), REF["fb_b1_drama_top10_movie_count"])
b3 = d1.b3_card(d1.gts_genre(F, "Drama"), "twist ending")
check("B-3 'twist ending' (uses, movies, ranks, n tags, median)",
      [b3["row"]["tag_count"], b3["row"]["movie_count"], b3["rank_a"], b3["rank_m"], b3["n_tags"], b3["med_apm"]],
      REF["fb_b3_twist"])
mi = d1.movie_info(F, 296, "Drama")
check("B-2 Pulp Fiction total tag applications", mi["total_tags"], float(REF["fb_b2_296_total_tags"]))
check("B-2 Pulp Fiction unique tags (Drama)", mi["unique_tags"], REF["fb_b2_296_drama_unique_tags"])
check("B-2 Pulp Fiction top tags", mi["tags"]["tag"].tolist(), REF["fb_b2_296_top_tags"])
check("B-2 defaults 296 / 79132 are in the Drama list",
      bool({296, 79132} <= set(d1.movie_choices(F, "Drama")["movieId"])), True, kind="TXT")
cr = d1.c_res(F, "Drama", "thought-provoking", 100)
cn = ["n", "mean", "median", "q1", "q3", "iqr", "cnt"]
check("Finding C 'thought-provoking' in Drama: tagged group", [cr["w"][k] for k in cn], REF["fc_with"])
check("Finding C: untagged group", [cr["wo"][k] for k in cn], REF["fc_without"])
check("Finding C: weighted difference by band", cr["wdiff"], REF["fc_wdiff"])
rs = pd.read_csv(APP / "tools" / "ref_fc_strat.csv")
check("Finding C: band table", cr["strat"][["n_with", "n_without", "mean_with", "mean_without", "gap"]].to_numpy(),
      rs[["n_with", "n_without", "mean_with", "mean_without", "gap"]].to_numpy())
check("Finding C default tag present", "thought-provoking" in set(d1.c_tag_options(F, "Drama")["tag"]), True, kind="TXT")

# ---- Data1 charts: bins / boxes = ggplot2 layer_data() (tools/ref_d1_plots.json, export "d1_plots")
GP = json.loads((APP / "tools" / "ref_d1_plots.json").read_text())


def bins_check(name, b, ref):
    check(f"{name}: bin count", len(b), len(ref["count"]))
    if len(b) == len(ref["count"]):
        check(f"{name}: counts", b["count"].to_numpy(), ref["count"], tol=0)
        check(f"{name}: edges", np.r_[b["xmin"], b["xmax"]], np.r_[ref["xmin"], ref["xmax"]], tol=1e-9)


def boxes_check(name, boxes: dict, ref):
    lv = list(ref["level"])
    check(f"{name}: groups", sorted(boxes), sorted(lv))
    for k in ("ymin", "lower", "middle", "upper", "ymax"):
        check(f"{name}: {k}", [boxes[g][k] for g in lv], ref[k], tol=1e-9)
    check(f"{name}: outlier counts", [len(boxes[g]["outliers"]) for g in lv], ref["n_out"], tol=0)


for k, tg in ((1, "All"), (5, "Drama")):
    x = d1.u_subset(F, k, tg)["difference"].to_numpy(float)
    bins_check(f"Finding A user histogram k={k} {tg} (binwidth .1, boundary 0)",
               d1.gg_bins(x, binwidth=0.1, boundary=0), GP[f"u_hist_k{k}_{tg}"])
for cmp in ("Tag_N13 vs Genre", "GenrePlusTag_N13 vs Genre", "GenrePlusTag_N13 vs Tag_N13"):
    x = d1.paired_rows(D["paired"], cmp)["rmse_difference"].to_numpy(float)
    bins_check(f"06 paired histogram '{cmp}' (bins = 50)", d1.gg_bins(x, bins=50), GP[f"paired_{cmp}"])
for mn in (1, 20, 1000):
    a = F.a_ratings[F.a_ratings["rating_count"] >= mn]
    boxes_check(f"Finding A box plot min {mn}",
                {g: d1.gg_box(v.to_numpy()) for g, v in a.groupby("genre", observed=True)["rating_mean"]},
                GP[f"a_box_min{mn}"])
for g, tg, mn in (("Drama", "thought-provoking", 100), ("Comedy", "dark comedy", 500)):
    df = d1.c_res(F, g, tg, mn)["df"]
    boxes_check(f"Finding C box plot {g} / {tg} / {mn}+",
                {"with": d1.gg_box(df.loc[df["has_tag"], "rating_mean"].to_numpy()),
                 "without": d1.gg_box(df.loc[~df["has_tag"], "rating_mean"].to_numpy())},
                GP[f"c_box_{g}_{mn}"])

# ---- Data1 UI defaults and R quirks
na = [m for m in range(10, 101, 10)                      # slider 10..100 step 10, authors = 5
      if not ((par["min_movies"] == m) & (par["min_users"] == 5.0)).any()]
check("03: slider stops without a candidate at 5 authors (R shows NA cards)", na, [40, 60, 70, 80, 90], kind="TXT")
red = d1.strata_reduction(D["strata"])
check("06/07: Tag-vs-Genre reduction Q1..Q5 = 5.3/5.1/5.8/5.9/7.7%",
      [f"{v * 100:.1f}" for v in red.sort_values("q")["red"]], ["5.3", "5.1", "5.8", "5.9", "7.7"], kind="TXT")
check("Finding A default min ratings 20 in choices", 20 in F.a_choices, True, kind="TXT")
check("B-3 default tag 'twist ending' in Drama", "twist ending" in set(d1.gts_genre(F, "Drama")["tag"]), True, kind="TXT")

# ==================================================================== Data2
T = d2.load()
check("34,290 movies with dialogue vectors", len(T.ids), 34290, kind="TXT")
emb = pd.read_csv(SHINY / "data2" / "subs_embed.csv")
check("embedding = Shiny's CSV values (float32)", float(np.abs(T.Z - emb.iloc[:, 1:].to_numpy()).max()), 0.0,
      tol=1e-7, kind="RDS")
check("meta row order matches embedding", T.meta["movieId"].to_numpy(), T.ids, kind="RDS")
nb = d2.neighbours(T, T.row_of[296], 5)
check("Movie explorer: 5 neighbours of Pulp Fiction", T.ids[nb["top"]], REF["d2_nn296_ids"])
check("Movie explorer: their similarities", nb["sims"], REF["d2_nn296_sims"], tol=1e-6)
gm = d2.genre_map_df(T)
check("genre map: 8,000 sampled points", len(gm), 8000, kind="R")
main = T.meta["genres"].str.split("|", regex=False).str[0]
check("genre map top-6 genres = R's table() order", T.top_genres,
      main.value_counts(sort=True).index[:6].tolist(), kind="R")
ov = d2.overlap_map(T)
check("overlap: all MovieLens 87,585", ov["All MovieLens movies"], 87585, kind="TXT")
s10 = d2.cmp_sel(T, "all", "overlap", 10).set_index("source")["mean"]
check("preview overlap@10: random 0.1%, genre 1.9%, subtitle 6.2%, tag 8.2%",
      [f"{100 * s10[k]:.1f}%" for k in ["random", "genre", "subtitle", "tag"]],
      ["0.1%", "1.9%", "6.2%", "8.2%"], kind="TXT")
check("sensitivity table builds", d2.sens_table(T).shape[0] > 0, True, kind="RDS")
ex = d2.example_choices(T)
check("example queries: 1 row per query movie", len(ex), T.cmp["examples"]["query_movieId"].nunique(), kind="RDS")
check("parse_terms on Ray (2004)", d2.parse_terms(T.meta["top_terms"].iloc[0])["term"].iloc[0], "unchain", kind="RDS")

# ---- Data2 texts (strings shown in the Shiny app)
ovm = d2.overlap_map(T)
check("coverage note (d2_cov_notes) = Shiny text", d2.cov_notes(T.eda, ovm["All MovieLens movies"], ovm["With subtitles"]), [
    "Subtitles were found for 34,290 of 87,585 MovieLens movies (39.2%).",
    "Movies released up to 2018: 45.1% have subtitles; released after 2018: 0.0% (the subtitle collection is the 2018 version).",
    "Coverage is highest for movies with 2,000+ ratings (96%) and lowest for 0 ratings (11%), so the analysed movies lean towards popular titles.",
    "By genre, coverage ranges from 18% (Documentary) to 92% (IMAX).",
    "25,983 movies have a genre label, tags and subtitles, so these are the movies on which genre, tag and dialogue information can be compared fairly."],
    kind="TXT")
nbt = T.eda["neighbors"].sort_values("lift", kind="stable")
check("genre-neighbour note: 38.1 x Western, 1.3 x Drama",
      [f"{nbt['lift'].iloc[-1]:.1f}", nbt["genre"].iloc[-1], f"{nbt['lift'].iloc[0]:.1f}", nbt["genre"].iloc[0]],
      ["38.1", "Western", "1.3", "Drama"], kind="TXT")
check("dialogue length median 6,877 words", d2.d2_n(np.median(T.meta["n_words"])), "6,877", kind="TXT")
check("comparison note, default settings (all / overlap / K = 10)", d2.cmp_note_lines(d2.cmp_diff(T, "all", "overlap", 10)), [
    "tag - genre: +0.063; the first is closer to the reference list (interval +0.059 to +0.067).",
    "subtitle - genre: +0.043; the first is closer to the reference list (interval +0.039 to +0.047).",
    "subtitle - tag: -0.020; the second is closer to the reference list (interval -0.025 to -0.015)."], kind="TXT")
gtd = T.genre_terms[T.genre_terms["genre"] == "Drama"].sort_values("rank")
check("words in Drama: top 3 and 'Based on 16,778 movies'", (gtd["term"].head(3).tolist(), d2.d2_n(gtd["n_movies"].iloc[0])),
      (["letter", "mum", "forgive"], "16,778"), kind="TXT")

# ---- Data2 title-similarity robustness check (precomputed with the Shiny module's own server code)
TC = d2.load_title_check()
TCR = json.loads((APP / "data" / "data2" / "title_check.json").read_text(encoding="utf-8"))


def _cells(h: str) -> list[str]:
    import html as _h
    import re as _re
    return [_re.sub(r"\s+", " ", _h.unescape(_re.sub(r"<[^>]+>", "", c))).strip()
            for c in _re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", h, _re.S)]


def _ptext(h: str) -> list[str]:
    import html as _h
    import re as _re
    return [_re.sub(r"\s+", " ", _h.unescape(_re.sub(r"<[^>]+>", "", p))).strip() for p in _re.findall(r"<p>(.*?)</p>", h, _re.S)]


check("robustness: status before the button", _ptext(TC["5"]["status_before"]), ["No calculation has been run yet."], kind="TXT")
check("robustness: status after the button", _ptext(TC["5"]["status_after"]),
      ["Calculation requested. The progress indicator appears while it runs."], kind="TXT")
check("robustness: 30 sampled query movies (set.seed(2026))", len(TC["query_movieIds"]), 30, kind="R")
for k in ("5", "10"):
    res = TC[k]
    tb = d2.title_check_table(res)
    shown = list(tb.columns) + [str(v) for row in tb.itertuples(index=False) for v in row]
    check(f"robustness K = {k}: app table = Shiny renderTable output (every cell)", shown, _cells(TCR[f"K{k}"]["table_html"]))
    check(f"robustness K = {k}: app note = Shiny note", d2.title_check_note(res), _ptext(TCR[f"K{k}"]["note_html"]))
    check(f"robustness K = {k}: K and query count", (res["k"], res["n_queries"]), (int(k), 30))
    py = d2.title_check_recompute(T, TC["query_movieIds"], int(k))
    a = res["summary"].set_index("genre").sort_index()
    b = py["summary"].set_index("genre").sort_index()
    check(f"robustness K = {k}: independent Python recomputation, genres", a.index.tolist(), b.index.tolist())
    check(f"robustness K = {k}: recomputed before/after/random/title share",
          a[["before", "after", "random", "title_share"]].to_numpy(), b[["before", "after", "random", "title_share"]].to_numpy(),
          tol=1e-12)
    check(f"robustness K = {k}: recomputed query-genre pairs", a["query_genre_pairs"].to_numpy(),
          b["query_genre_pairs"].to_numpy(), tol=0)
    check(f"robustness K = {k}: recomputed overall title-similar share", py["title_share"], res["title_share"], tol=1e-12)
check("robustness: rows ordered by before - after (descending)",
      all(bool((np.diff((TC[k]["summary"]["before"] - TC[k]["summary"]["after"]).to_numpy()) <= 1e-12).all())
          for k in ("5", "10")), True)
check("robustness K = 5: 'Sci-Fi 70.0% -> 60.0%', 'Drama 71.8% -> 72.9%', title-similar 1.9%",
      (d2.title_check_table(TC["5"]).iloc[0, :3].tolist(), d2.title_check_table(TC["5"]).iloc[-1, :3].tolist(),
       f"{100 * TC['5']['title_share']:.1f}%"),
      (["Sci-Fi", "70.0%", "60.0%"], ["Drama", "71.8%", "72.9%"], "1.9%"), kind="TXT")
check("robustness K = 10: 'Sci-Fi 60.0% -> 55.0%', title-similar 1.9%",
      (d2.title_check_table(TC["10"]).iloc[0, :3].tolist(), f"{100 * TC['10']['title_share']:.1f}%"),
      (["Sci-Fi", "60.0%", "55.0%"], "1.9%"), kind="TXT")

# ==================================================================== AI tab
import re as _re  # noqa: E402

from content import ai_content as AIC  # noqa: E402

ai_r = (SHINY / "ai_module.R").read_text(encoding="utf-8")
_rvec = lambda name: _re.findall(r'"([^"]*)"', _re.search(name + r"\s*<-\s*c\((.*?)\)", ai_r, _re.S).group(1))
_stmt = _re.search(r"ai_statement <- paste\((.*?)\)\n", ai_r, _re.S).group(1)
check("AI: Ethics statement = Shiny ai_statement (character for character)", AIC.STATEMENT,
      " ".join(_re.findall(r'"([^"]*)"', _stmt)), kind="RDS")
check("AI: member names = Shiny ai_members (order and spelling)", AIC.MEMBERS, _rvec("ai_members"), kind="RDS")
check("AI: signatures = typed member names (Shiny ai_signature)", [AIC.SIGNATURE[m] for m in AIC.MEMBERS],
      _rvec("ai_members"), kind="RDS")
check("AI: 'What AI did / What we did' keys = the five members", sorted(AIC.USE), sorted(AIC.MEMBERS), kind="TXT")
check("AI: every member has 'What AI did' and 'What we did' (no empty box)",
      [m for m in AIC.MEMBERS if not (AIC.USE[m]["ai"].strip() and AIC.USE[m]["we"].strip())], [], kind="TXT")
check("AI: reflection / contribution keys = the five members",
      (sorted(AIC.REFLECTION), sorted(AIC.CONTRIBUTION)), (sorted(AIC.MEMBERS), sorted(AIC.MEMBERS)), kind="TXT")
check("AI: every member has a reflection and a contribution (no empty box)",
      [m for m in AIC.MEMBERS if not AIC.REFLECTION[m]] + [m for m in AIC.MEMBERS if not AIC.CONTRIBUTION[m]],
      [], kind="TXT")

# ---- ggplot2 axis breaks (labeling::extended on the expanded range), values from R 4.5.2
for rng, want in (((0, 0.1322), [0, .025, .05, .075, .1, .125]), ((0, 0.17), [0, .04, .08, .12, .16]),
                  ((-0.0254, 0.0671), [-.025, 0, .025, .05, .075]), ((0, 115), [0, 30, 60, 90, 120]),
                  ((1874, 2023), [1880, 1920, 1960, 2000, 2040]), ((0, 0.00146), [0, .0005, .001, .0015]),
                  ((0, 0.121), [0, .03, .06, .09, .12]), ((0, 0.13915), [0, .05, .1, .15])):
    check(f"labeling::extended{rng}", charts._extended(*rng), want, tol=1e-12)

# ==================================================================== report
w = max(len(n) for n, _, _ in results)
fails = 0
for n, ok, det in results:
    print(f"{'PASS' if ok else 'FAIL'}  {n:<{w}}  {det}")
    fails += not ok
print(f"\n{len(results) - fails} / {len(results)} checks passed")
sys.exit(1 if fails else 0)
