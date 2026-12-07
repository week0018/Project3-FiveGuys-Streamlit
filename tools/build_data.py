"""Build the Streamlit app's data folder from the Shiny reference app.

    python tools/build_data.py            # export from R (if needed) + pack
    python tools/build_data.py --export   # force a fresh R export first

Project3-Shiny-App/ (the reference) is only ever READ. Everything is written under streamlit_app/:
    tools/_export/   raw R export (intermediate, git-ignored)
    data/            compact files the app loads (npz / parquet / csv / json)
    static/          resized brand images served by Streamlit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

APP = Path(__file__).resolve().parents[1]          # streamlit_app/
SHINY = APP.parent / "Project3-Shiny-App"            # authoritative reference app (read-only)
EXP = APP / "tools" / "_export"
DATA = APP / "data"
STATIC = APP / "static"

R_PARTS = ["pca_model", "pca_study", "data1_a", "data1_b", "data1_small",
           "data1_mtags", "rng", "ref", "d1_plots", "d2_seq"]


# --------------------------------------------------------------------------- R
def find_rscript() -> str:
    if os.environ.get("RSCRIPT"):
        return os.environ["RSCRIPT"]
    found = shutil.which("Rscript")
    if found:
        return found
    cands = sorted(glob.glob(r"C:/Program Files/R/R-*/bin/Rscript.exe"))
    if cands:
        return cands[-1]
    sys.exit("Rscript not found: set the RSCRIPT environment variable.")


def run_r_export() -> None:
    rs = find_rscript()
    EXP.mkdir(parents=True, exist_ok=True)
    for part in R_PARTS:   # one process per part (several big RDS in one R session crashed)
        print(f"  R export: {part}")
        subprocess.run([rs, "--vanilla", str(APP / "tools" / "export_rds.R"), part,
                        str(SHINY), str(EXP)], check=True)


# ----------------------------------------------------------------- helpers
def rbin(name: str) -> np.ndarray:
    dims = [int(x) for x in (EXP / f"{name}.dim").read_text().split(",")]
    a = np.fromfile(EXP / f"{name}.bin", dtype="<f8")
    return a.reshape(dims, order="F") if len(dims) > 1 else a


def rcsv(name: str, **kw) -> pd.DataFrame:
    # R wrote NA as "" -> only "" is missing; literal strings like "NA" stay text.
    # Doubles are written with 17 digits; pandas 3 parses them back bit-exactly.
    return pd.read_csv(EXP / f"{name}.csv", keep_default_na=False, na_values=[""],
                       encoding="utf-8", **kw)


def rvec(name: str) -> np.ndarray:
    return rcsv(name)["value"].to_numpy()


def to_parquet(df: pd.DataFrame, path: Path, cat_cols=()) -> None:
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype("category")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd")


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def ustr(x) -> np.ndarray:
    """Fixed-width unicode array (loads without pickle)."""
    return np.asarray([str(v) for v in x], dtype=str)


# --------------------------------------------------------------------- PCA
def build_pca() -> None:
    out = DATA / "pca"
    meta = rcsv("pca_model_meta")
    save_npz(out / "model.npz",
             x_bar=rbin("pca_model_x_bar"),
             V=rbin("pca_model_V").astype(np.float32),
             Z=rbin("pca_model_Z"),
             var_explained=rbin("pca_model_var_explained"),
             id=meta["id"].to_numpy(np.int32),
             category=ustr(meta["category"]))

    preds = rcsv("pca_study_preds")
    flips = rcsv("rng_pca_flip_picks")
    save_npz(out / "study.npz",
             center=rbin("pca_study_center"),
             V=rbin("pca_study_V").astype(np.float32),
             sdev=rbin("pca_study_sdev"),
             Ztr=rbin("pca_study_Ztr"), Zte=rbin("pca_study_Zte"),
             var_explained=rbin("pca_study_var_explained"),
             F_train=rbin("pca_study_F_train"),
             cats=ustr(rvec("pca_study_cats")),
             train_id=rvec("pca_study_train_id").astype(np.int32),
             test_id=rvec("pca_study_test_id").astype(np.int32),
             ytr=ustr(rvec("pca_study_ytr")), yte=ustr(rvec("pca_study_yte")),
             best_pair=rvec("pca_study_best_pair").astype(np.int32),
             best_triple=rvec("pca_study_best_triple").astype(np.int32),
             second_triple=rvec("pca_study_second_triple").astype(np.int32),
             fwd_path=rvec("pca_study_fwd_path").astype(np.int32),
             preds=ustr(preds.to_numpy().ravel()).reshape(preds.shape),
             engines=ustr(preds.columns),
             score_order=rvec("rng_pca_score_order").astype(np.int32),     # 1-based (R)
             flip_engine=ustr(flips["engine"]), flip_kind=ustr(flips["kind"]),
             flip_slot=flips["slot"].to_numpy(np.int32),
             flip_test_row=flips["test_row"].to_numpy(np.int32))          # 1-based (R)
    for t in ["results", "map_stats", "fwd_curve"]:
        shutil.copyfile(EXP / f"pca_study_{t}.csv", out / f"study_{t}.csv")

    # 2,000 photos -> one uint8 matrix in catalogue-id order (same as read_shoe())
    ids = meta["id"].to_numpy()
    X = np.stack([np.asarray(Image.open(SHINY / "pca" / "shoes" / f"{i:04d}.png").convert("L"),
                             dtype=np.uint8).ravel() for i in ids])
    save_npz(out / "shoes.npz", X=X, id=ids.astype(np.int32))

    pal = {"gray256": list(rvec("pal_gray256")), "bluered101": list(rvec("pal_bluered101")),
           "seq100": list(rvec("pal_seq100"))}
    (out / "palettes.json").write_text(json.dumps(pal))


# ------------------------------------------------------------------- Data1
D1_CSV = ["step11_model_summary.csv", "step11_bootstrap_intervals.csv",
          "step11_strata_summary.csv", "step11_paired_differences.csv",
          "step10_config_summary.csv", "step10_lambda_boundary_frequency.csv",
          "step91_candidate_validation_summary.csv", "pareto_results.csv",
          "concentration_summary.csv", "final_feature_summary.csv",
          "step78_split_summary.csv"]


def build_data1() -> None:
    out = DATA / "data1"
    out.mkdir(parents=True, exist_ok=True)
    for f in D1_CSV:
        shutil.copyfile(SHINY / "data1" / f, out / f)

    fo = out / "findings"
    NG = "(no genres listed)"

    # Finding A, movie level (all rated movies)
    a = rcsv("genre_ratings")
    to_parquet(a[a["genre"] != NG], fo / "genre_ratings.parquet", ["genre"])

    # Finding C / B-2 movie table (100+ ratings) with titles merged as in fd_load_data()
    mtop = rcsv("fb_movie_top_tags")
    r = rcsv("movie_ratings")
    r = r[r["genre"] != NG]
    titles = mtop[["movieId", "title"]].drop_duplicates()
    r = r.merge(titles, on="movieId", how="left")
    r["title"] = r["title"].where(r["title"].notna(), "movieId " + r["movieId"].astype(str))
    to_parquet(r, fo / "movie_ratings.parquet", ["genre"])

    # shiny_movie_tags (1.9M rows) is only used for (a) unique tags per movie/genre
    # and (b) Finding C's "movies with this tag" lookup, which is restricted to the
    # selectable genre/tag options -> keep just those two derived tables.
    mt = rcsv("movie_tags")
    uniq = mt.groupby(["movieId", "genre"], sort=False).size().rename("unique_tags").reset_index()
    to_parquet(uniq, fo / "movie_unique_tags.parquet", ["genre"])
    topt = rcsv("tag_options")
    to_parquet(topt, fo / "tag_options.parquet", ["genre"])
    keep = mt.merge(topt[["genre", "tag"]], on=["genre", "tag"], how="inner")
    to_parquet(keep[["genre", "tag", "movieId"]], fo / "movie_tags_options.parquet", ["genre", "tag"])

    to_parquet(rcsv("fb_genre_tag_stats"), fo / "genre_tag_stats.parquet", ["genre"])
    to_parquet(mtop, fo / "movie_top_tags.parquet")
    to_parquet(rcsv("fb_movie_tag_summary"), fo / "movie_tag_summary.parquet")
    to_parquet(rcsv("fa_user_comparison"), fo / "user_comparison.parquet", ["top_genre"])
    to_parquet(rcsv("fa_top_genre_users"), fo / "top_genre_users.parquet")


# ------------------------------------------------------------------- Data2
D2_COPY = ["cmp_by_pop.csv", "cmp_diff.csv", "cmp_examples.csv", "cmp_info.json",
           "cmp_sensitivity.csv", "cmp_summary.csv", "eda_coverage_genre.csv",
           "eda_coverage_pop.csv", "eda_coverage_year.csv", "eda_funnel.csv",
           "eda_genre_neighbors.csv", "eda_overlap.csv", "subs_genre_terms.csv",
           "subs_summary.json"]


def build_data2() -> None:
    out = DATA / "data2"
    out.mkdir(parents=True, exist_ok=True)
    for f in D2_COPY:
        shutil.copyfile(SHINY / "data2" / f, out / f)

    # The Shiny app reads subs_embed.csv (34 MB); keep those exact values as float32.
    emb = pd.read_csv(SHINY / "data2" / "subs_embed.csv")
    ids = emb["movieId"].to_numpy(np.int64)
    Z = emb.drop(columns="movieId").to_numpy(np.float32)

    meta = pd.read_csv(SHINY / "data2" / "subs_meta.csv", keep_default_na=False,
                       na_values=[""], encoding="utf-8")
    meta = meta.set_index("movieId").reindex(ids).reset_index()       # same row order as Z
    meta["title"] = meta["title"].where(meta["title"].notna(), "movieId " + meta["movieId"].astype(str))
    meta["genres"] = meta["genres"].where(meta["genres"].notna(), "(no genres listed)")
    to_parquet(meta, out / "subs_meta.parquet")

    # Title-similarity robustness check: results of the Shiny module's own code for K = 5 / 10
    shutil.copyfile(EXP / "d2_seq.json", out / "title_check.json")

    save_npz(out / "subs_embed.npz", movieId=ids, Z=Z,
             title_order=rvec("rng_d2_title_order").astype(np.int32),     # 1-based (R)
             genre_map_idx=rvec("rng_d2_genre_map_idx").astype(np.int32),
             bg_idx=rvec("rng_d2_bg_idx").astype(np.int32),
             top_genres=ustr(rvec("rng_d2_top_genres")),
             example_order=rvec("rng_d2_example_order").astype(np.int64))


# ------------------------------------------------------------------ static
def build_static() -> None:
    (STATIC / "burger").mkdir(parents=True, exist_ok=True)
    src = SHINY / "www"
    shutil.copyfile(src / "five_guys_logo.png", STATIC / "five_guys_logo.png")
    for name in ["bun_top", "cheese", "tomato", "pickle", "patty", "bun_bottom"]:
        im = Image.open(src / "images_trimmed" / f"{name}.png").convert("RGBA")
        w = 560                                   # 2x the 280px landing burger
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        im.save(STATIC / "burger" / f"{name}.png", optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="force a fresh R export")
    args = ap.parse_args()
    if args.export or not all((EXP / f).exists() for f in ("r_reference.json", "ref_d1_plots.json", "d2_seq.json")):
        run_r_export()
    for step in (build_pca, build_data1, build_data2, build_static):
        print(f"  {step.__name__}")
        step()
    shutil.copyfile(EXP / "r_reference.json", APP / "tools" / "r_reference.json")
    for f in ["ref_fa_movie_min20.csv", "ref_fc_strat.csv", "ref_d1_plots.json"]:
        shutil.copyfile(EXP / f, APP / "tools" / f)
    print("done")


if __name__ == "__main__":
    main()
