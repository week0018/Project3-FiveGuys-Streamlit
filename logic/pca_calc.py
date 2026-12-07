"""PCA tab: data loading and the small calculations the Shiny server does live.

Mirrors pca_module.R. Everything expensive (PCA fits, cross-validation, kNN
predictions, McNemar p-values) is precomputed in pca_model.rds / pca_study.rds
and only read here.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import DATA_DIR

PCA_DIR = DATA_DIR / "pca"
CATS = ["Boots", "Sandals", "Shoes", "Slippers"]          # names(CAT_COL) order in R


@dataclass
class PcaData:
    # catalogue PCA (all 2,000 photos, 100 PCs)
    x_bar: np.ndarray
    V: np.ndarray
    Z: np.ndarray
    var_explained: np.ndarray
    id: np.ndarray
    category: np.ndarray
    # train-only study (1,600 train / 400 test, 50 PCs)
    s: dict
    results: pd.DataFrame
    map_stats: pd.DataFrame
    fwd_curve: pd.DataFrame
    # photos (2000 x 4096 uint8, catalogue-id order) and R palettes
    X: np.ndarray
    pal: dict

    # convenience values used by captions (S_ORIG, S_BEST, ... in R)
    @property
    def orig(self) -> pd.Series:
        return self.results.iloc[0]

    @property
    def best(self) -> pd.Series:
        return self.results.iloc[int(np.argmax(self.results["test_acc"].to_numpy()))]

    def photo(self, cat_id: int) -> np.ndarray:
        return self.X[cat_id - 1].astype(np.float64)


def load() -> PcaData:
    m = np.load(PCA_DIR / "model.npz")
    s = dict(np.load(PCA_DIR / "study.npz"))
    X = np.load(PCA_DIR / "shoes.npz")["X"]
    res = pd.read_csv(PCA_DIR / "study_results.csv")
    ms = pd.read_csv(PCA_DIR / "study_map_stats.csv")
    fc = pd.read_csv(PCA_DIR / "study_fwd_curve.csv")
    pal = json.loads((PCA_DIR / "palettes.json").read_text())
    return PcaData(x_bar=m["x_bar"], V=m["V"].astype(np.float64), Z=m["Z"],
                   var_explained=m["var_explained"], id=m["id"], category=m["category"],
                   s=s, results=res, map_stats=ms, fwd_curve=fc, X=X, pal=pal)


# ---------------------------------------------------------------- calculations
def project(x: np.ndarray, d: PcaData, K: int) -> np.ndarray:
    """Scores of photo x on the first K catalogue PCs (project() in R)."""
    return d.V[:, :K].T @ (x - d.x_bar)


def rebuild(z: np.ndarray, d: PcaData) -> np.ndarray:
    K = len(z)
    return d.x_bar + d.V[:, :K] @ z


def study_scores(x: np.ndarray, d: PcaData) -> np.ndarray:
    """Selected photo on the train-only PCA (study_mark() in R)."""
    return d.s["V"].astype(np.float64).T @ (x - d.s["center"])


def f_stat(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One-way ANOVA F per column (f_stat() in R)."""
    Z = np.atleast_2d(Z.T).T if Z.ndim == 1 else Z
    y = np.asarray(y)
    groups = np.unique(y)
    n_tot, g = len(y), len(groups)
    out = np.empty(Z.shape[1])
    for j in range(Z.shape[1]):
        z = Z[:, j]
        grand = z.mean()
        b = w = 0.0
        for c in groups:
            zc = z[y == c]
            mc = zc.mean()
            b += len(zc) * (mc - grand) ** 2
            w += ((zc - mc) ** 2).sum()
        out[j] = (b / (g - 1)) / (w / (n_tot - g))
    return out


def rank_desc(x: np.ndarray) -> np.ndarray:
    """R rank(-x) with ties.method = 'average'."""
    return pd.Series(-np.asarray(x)).rank(method="average").to_numpy()


def mcnemar_p(right_a: np.ndarray, right_b: np.ndarray) -> float:
    """stats::mcnemar.test with continuity correction (df = 1)."""
    b = int(np.sum(right_a & ~right_b))
    c = int(np.sum(~right_a & right_b))
    if b + c == 0:
        return 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return math.erfc(math.sqrt(stat / 2))


def extremes(d: PcaData, p: int, n: int = 5):
    """Row indices (0-based) of the n lowest and n highest scores on catalogue PC p."""
    o = np.argsort(d.Z[:, p - 1], kind="stable")
    return o[:n], o[-n:][::-1]


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    M = np.zeros((len(CATS), len(CATS)), dtype=int)
    idx = {c: i for i, c in enumerate(CATS)}
    for t, p_ in zip(y_true, y_pred):
        M[idx[t], idx[p_]] += 1
    return M


def flips(d: PcaData, engine: str) -> dict:
    """flips() reactive: compare the original engine with `engine` on the test photos."""
    eng = list(d.s["engines"])
    old = d.s["preds"][:, eng.index(d.orig["engine"])]
    new = d.s["preds"][:, eng.index(engine)]
    yte = d.s["yte"]
    ro, rn = old == yte, new == yte
    counts = {"Both right": int(np.sum(ro & rn)), "Fixed by new": int(np.sum(~ro & rn)),
              "Broken by new": int(np.sum(ro & ~rn)), "Both wrong": int(np.sum(~ro & ~rn))}
    # example photos: the same set.seed(1) picks as the Shiny app (exported from R)
    sel = d.s["flip_engine"] == engine
    picks = {}
    for kind in ("fixed", "broken"):
        k = sel & (d.s["flip_kind"] == kind)
        order = np.argsort(d.s["flip_slot"][k])
        picks[kind] = d.s["flip_test_row"][k][order] - 1          # 0-based test rows
    return {"old": old, "new": new, "counts": counts, "picks": picks,
            "fixed": np.where(~ro & rn)[0], "broken": np.where(ro & ~rn)[0]}


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"
