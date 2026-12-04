"""Decision-curve analysis of two public screening datasets under injected grader error.

Datasets: Diabetic Retinopathy Debrecen (1,151 cases) and UCI Heart Disease Cleveland (303 cases,
original UCI coding: num > 0 = disease). The recorded labels are treated as the truth Y; grader error
is injected (semi-synthetic) so the true decision curve is known exactly.

Part A  Would the decision-curve conclusions survive grader error?  For each noise setting and
        replicate, the naive and corrected decision curves are compared with the true-label curve,
        and we record whether two model comparisons are reproduced:
        (i) raw XGBoost vs treat-all at p_t = 0.20, (ii) logistic regression vs raw XGBoost at 0.20.
Part B  Noise-robust training does not fix evaluation: models trained with and
        without confident learning (cleanlab) on noisy labels, each evaluated against noisy and
        against clean test labels; the gap matches the closed-form bias.
"""
import json
import zlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from nb_core import (bias_closed_form, boot_weights, corrected_nb, estimate_alpha_beta,  # noqa: E402
                     imputed_nb, masses, nb_treat_all, net_benefit, pct_ci)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables"
T = np.round(np.arange(0.05, 0.601, 0.05), 2)
LEVELS = {"mild": (0.95, 0.95), "moderate": (0.85, 0.90), "severe": (0.70, 0.85)}
REPS = int(os.environ.get("REPS", 500)); GOLD_FRAC = 0.25; SIGMA_B = 0.15


def load(name):
    if name == "debrecen":
        d, _ = arff.loadarff(ROOT / "data/raw/deb/messidor_features.arff"); d = pd.DataFrame(d)
        y = d.iloc[:, -1].astype(str).str.strip("b'").astype(int).to_numpy()
        return d.iloc[:, :-1].to_numpy(float), y
    d = pd.read_csv(ROOT / "data/raw/cleve/hdc.tsv.gz", sep="\t")
    return d.drop(columns="target").to_numpy(float), d.target.to_numpy(int)


def models(seed):
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
    return {"LR": make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=5000)),
            "RF": make_pipeline(imp(), RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=1)),
            "XGB": make_pipeline(imp(), XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                                      random_state=seed, n_jobs=1, eval_metric="logloss"))}


def oof_scores(X, y, repeats=10):
    """Out-of-fold probabilities averaged over repeated stratified 5-fold CV."""
    S = {m: np.zeros(len(y)) for m in ("LR", "RF", "XGB")}
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            for m, est in models(r).items():
                S[m][te] += est.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / repeats
    return S


def inject(y, diff, level, kind, rng):
    al, be = LEVELS[level]
    if kind == "uniform":
        f = np.where(y == 1, 1 - al, 1 - be)
    else:  # borderline cases (by an independent difficulty proxy) are mislabelled more often
        g = np.exp(-(diff - 0.5) ** 2 / (2 * SIGMA_B ** 2)); f = np.zeros(len(y))
        for cls, target in ((1, 1 - al), (0, 1 - be)):
            gc = g[y == cls]; lo, hi = 0.0, 1e4
            for _ in range(80):
                mid = (lo + hi) / 2; lo, hi = (mid, hi) if np.minimum(mid * gc, 0.95).mean() < target else (lo, mid)
            f[y == cls] = np.minimum(lo * gc, 0.95)
    return np.where(rng.random(len(y)) < f, 1 - y, y)


def part_a(name, X, y, S):
    diff = np.mean([S[m] for m in S], axis=0)              # difficulty proxy: mean OOF probability
    truth = {m: net_benefit(y, S[m], T) for m in S}
    tall = nb_treat_all(y.mean(), T)
    j20 = int(np.where(T == 0.20)[0][0])
    concl_true = {"xgb_below_all": truth["XGB"][j20] < tall[j20], "lr_above_xgb": truth["LR"][j20] > truth["XGB"][j20]}
    rows = []
    for kind in ("uniform", "boundary"):
        for level in LEVELS:
            rng = np.random.default_rng(zlib.crc32(f'{name}-{kind}-{level}'.encode()))
            for r in range(REPS):
                yt = inject(y, diff, level, kind, rng)
                gold = np.zeros(len(y), bool); gold[rng.choice(len(y), int(round(GOLD_FRAC * len(y))), replace=False)] = True
                ah, bh = estimate_alpha_beta(y[gold], yt[gold])
                al_true = ((yt == 1) & (y == 1)).sum() / (y == 1).sum(); be_true = ((yt == 0) & (y == 0)).sum() / (y == 0).sum()
                est = {}
                for m, s in S.items():
                    est[(m, "naive")] = (net_benefit(yt, s, T), nb_treat_all(yt.mean(), T))
                    est[(m, "known_rates")] = corrected_nb(yt, s, T, al_true, be_true)[:2]
                    est[(m, "est_rates")] = corrected_nb(yt, s, T, ah, bh)[:2]
                    est[(m, "imputation")] = imputed_nb(s, yt, y, gold, T)
                    est[(m, "gold_only")] = (net_benefit(y[gold], s[gold], T), nb_treat_all(y[gold].mean(), T))
                for (m, e), (nb, nball) in est.items():
                    row = {"dataset": name, "noise": kind, "level": level, "rep": r, "model": m, "estimator": e,
                           "mae": float(np.mean(np.abs(nb - truth[m]))), "maxae": float(np.max(np.abs(nb - truth[m]))),
                           "nb20": nb[j20], "nball20": nball[j20], "true20": truth[m][j20], "trueall20": tall[j20]}
                    if m == "XGB":
                        row["concl_xgb_below_all"] = (nb[j20] < nball[j20]) == concl_true["xgb_below_all"]
                        row["concl_lr_above_xgb"] = ((est[("LR", e)][0][j20] > nb[j20]) == concl_true["lr_above_xgb"])
                    rows.append(row)
    return pd.DataFrame(rows), {k: bool(v) for k, v in concl_true.items()}, {m: truth[m].tolist() for m in S}, tall.tolist()


def part_b(name, X, y, reps=20):
    """Confident learning on noisy training labels; evaluate on noisy vs clean test labels."""
    from cleanlab.filter import find_label_issues
    from sklearn.model_selection import cross_val_predict
    rows = []
    al, be = LEVELS["moderate"]
    for r in range(reps):
        rng = np.random.default_rng(10_000 + r)
        yt = np.where(rng.random(len(y)) < np.where(y == 1, 1 - al, 1 - be), 1 - y, y)
        S = {"standard": np.zeros(len(y)), "cleanlab": np.zeros(len(y))}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, yt):
            base = models(r)["LR"]
            S["standard"][te] = base.fit(X[tr], yt[tr]).predict_proba(X[te])[:, 1]
            pp = cross_val_predict(models(r)["LR"], X[tr], yt[tr], cv=5, method="predict_proba")
            keep = ~find_label_issues(yt[tr], pp)
            S["cleanlab"][te] = models(r)["LR"].fit(X[tr][keep], yt[tr][keep]).predict_proba(X[te])[:, 1]
        for m, s in S.items():
            nb_noisy, nb_clean = net_benefit(yt, s, T), net_benefit(y, s, T)
            a, q, _ = masses(y, s, T)
            pred = bias_closed_form(a, q - a, al, be, T)
            for j, t in enumerate(T):
                rows.append({"dataset": name, "rep": r, "training": m, "t": t, "nb_noisy_test": nb_noisy[j],
                             "nb_clean_test": nb_clean[j], "gap": nb_noisy[j] - nb_clean[j], "gap_predicted": pred[j]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    meta = {}
    A, Bp = [], []
    for name in ("debrecen", "cleveland"):
        X, y = load(name)
        S = oof_scores(X, y)
        pd.DataFrame(S).assign(y=y).to_csv(OUT / f"case_{name}_oof.csv", index=False)
        a, concl, truth, tall = part_a(name, X, y, S)
        A.append(a); Bp.append(part_b(name, X, y))
        meta[name] = {"n": int(len(y)), "prevalence": float(y.mean()), "conclusions_true": concl,
                      "true_nb": truth, "true_treat_all": tall}
        print("done", name, concl, flush=True)
    pd.concat(A).to_parquet(OUT / "case_partA.parquet", index=False)
    pd.concat(Bp).to_csv(OUT / "case_partB.csv", index=False)
    json.dump({"T": T.tolist(), "levels": LEVELS, "reps": REPS, "gold_frac": GOLD_FRAC, **meta},
              open(OUT / "case_meta.json", "w"), indent=1)
