"""Real multi-reader benchmark on LIDC-IDRI (nodules read by all four radiologists).

Per random draw (reader roles re-assigned within each nodule):
  R0           -> predictor features (8 semantic characteristics + log size), never a label
  R1           -> the single "noisy" reader whose labels a typical study would have
  {R1,R2,R3}   -> consensus benchmark: majority vote, and Dawid-Skene latent truth
                  (exchangeable two-coin latent-class model fitted by EM)
Label rule: malignancy rating >= 4 (sensitivity analysis: >= 3).
A random 25% of PATIENTS forms the validation substudy where the consensus is known; it is
used only to estimate the single reader's (alpha, beta) (globally, or per score tercile).
The model is cross-fitted by patient (GroupKFold) and trained on R1's labels only.
Bootstrap: patient-cluster resampling (B draws).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from nb_core import DELTA, SMOOTH, imputed_nb, invert, nb_from_masses, nb_treat_all, pct_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables"
T = np.round(np.arange(0.05, 0.501, 0.05), 2)
FEAT = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation",
        "texture", "log_diameter", "log_volume", "log_sa"]
DRAWS = int(os.environ.get("DRAWS", 200)); B = int(os.environ.get("B", 300))
GOLD_FRAC = 0.25
RULE = int(os.environ.get("RULE", 4))


def load():
    d = pd.read_csv(ROOT / "data/lidc_annotations.csv")
    d = d[d.n_ann == 4].copy()
    d["log_diameter"] = np.log1p(d.diameter); d["log_volume"] = np.log1p(d.volume); d["log_sa"] = np.log1p(d.surface_area)
    return d.sort_values(["nodule", "ann_id"]).reset_index(drop=True)


def dawid_skene_exch(votes, m=3, iters=500):
    """Two-class latent-class model with m exchangeable raters; votes = #positive of m.
    Returns posterior P(Y=1 | votes), (pi, alpha, beta)."""
    pi, al, be = 0.3, 0.8, 0.8
    for _ in range(iters):
        l1 = pi * binom.pmf(votes, m, al); l0 = (1 - pi) * binom.pmf(votes, m, 1 - be)
        p = l1 / (l1 + l0)
        pi_n = p.mean(); al_n = (p * votes).sum() / (m * p.sum()); be_n = ((1 - p) * (m - votes)).sum() / (m * (1 - p).sum())
        if max(abs(pi_n - pi), abs(al_n - al), abs(be_n - be)) < 1e-10:
            pi, al, be = pi_n, al_n, be_n; break
        pi, al, be = pi_n, al_n, be_n
    return p, (pi, al, be)


def cluster_weights(groups, B, rng):
    """Patient-cluster bootstrap: (B, n) weights where every nodule inherits its patient's count."""
    ug, gi = np.unique(groups, return_inverse=True)
    C = np.zeros((B, len(ug)))
    idx = rng.integers(0, len(ug), size=(B, len(ug)))
    np.add.at(C, (np.repeat(np.arange(B), len(ug)), idx.ravel()), 1.0)
    return C[:, gi]


def wmass(W, s, y):
    """Weighted (a, q, pi) for soft or hard labels y."""
    n = W.sum(1, keepdims=True); D = (s[:, None] >= T[None, :]).astype(float)
    return (W @ (D * y[:, None])) / n, (W @ D) / n, (W @ y)[:, None] / n


def w_ab(W, ref, noisy, mask):
    """(alpha, beta) of the noisy reader against a (possibly soft) reference, weighted."""
    Wm = W[:, mask]; r = ref[mask]; z = noisy[mask]
    al = (Wm @ (r * z) + SMOOTH) / (Wm @ r + 2 * SMOOTH)
    be = (Wm @ ((1 - r) * (1 - z)) + SMOOTH) / (Wm @ (1 - r) + 2 * SMOOTH)
    return al[:, None], be[:, None]


def strat(W, s, noisy, ref, gold, edges):
    bins = np.digitize(s, edges); n = W.sum(1, keepdims=True); a_t = p_t = q_t = 0.0
    for k in range(len(edges) + 1):
        ind = bins == k
        al, be = w_ab(W, ref, noisy, gold & ind); J = np.maximum(al + be - 1, DELTA)
        D = (s[:, None] >= T[None, :]) & ind[:, None]
        atil = (W @ (D * noisy[:, None])) / n; q = (W @ D) / n
        pk = (W @ ind)[:, None] / n; pitil = (W @ (noisy * ind))[:, None] / n
        pik = np.clip((pitil - (1 - be) * pk) / J, 0, pk)
        ak = np.clip((atil - (1 - be) * q) / J, np.maximum(0, q - (pk - pik)), np.minimum(q, pik))
        a_t = a_t + ak; p_t = p_t + pik; q_t = q_t + q
    return nb_from_masses(a_t, q_t, T), nb_treat_all(p_t, T)


def one_draw(d, draw):
    rng = np.random.default_rng(1000 + draw)
    d = d.copy()
    d["role"] = d.groupby("nodule").ann_id.transform(lambda x: rng.permutation(len(x)))
    wide = d.pivot(index="nodule", columns="role")
    patients = wide[("patient_id", 0)].to_numpy()
    X = np.column_stack([wide[(f, 0)].to_numpy(float) for f in FEAT])
    L = np.column_stack([(wide[("malignancy", r)].to_numpy() >= RULE).astype(float) for r in (1, 2, 3)])
    y1 = L[:, 0]; votes = L.sum(1)
    maj = (votes >= 2).astype(float)
    ds_post, ds_par = dawid_skene_exch(votes)
    # cross-fitted scores, trained on the single reader's labels only
    scores = {"LR": np.zeros(len(y1)), "GBM": np.zeros(len(y1))}
    for tr, te in GroupKFold(n_splits=5).split(X, y1, patients):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y1[tr])
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                            random_state=draw).fit(X[tr], y1[tr])
        scores["LR"][te] = lr.predict_proba(X[te])[:, 1]; scores["GBM"][te] = gb.predict_proba(X[te])[:, 1]
    up = np.unique(patients)
    gold_p = rng.choice(up, int(round(GOLD_FRAC * len(up))), replace=False)
    gold = np.isin(patients, gold_p)
    W = np.vstack([np.ones((1, len(y1))), cluster_weights(patients, B, rng)])
    rows = []
    for bench_name, ref in (("majority", maj), ("dawid_skene", ds_post)):
        res = {}
        for mname, s in scores.items():
            edges = np.quantile(s, [1 / 3, 2 / 3])
            a, q, p = wmass(W, s, ref); res[(mname, "benchmark")] = (nb_from_masses(a, q, T), nb_treat_all(p, T))
            a, q, p = wmass(W, s, y1); res[(mname, "naive")] = (nb_from_masses(a, q, T), nb_treat_all(p, T))
            al, be = w_ab(W, ref, y1, gold)
            ac, pc, fl = invert(a, q, p, al, be); res[(mname, "corrected")] = (nb_from_masses(ac, q, T), nb_treat_all(pc, T))
            res[(mname, "stratified")] = strat(W, s, y1, ref, gold, edges)
            res[(mname, "imputation")] = imputed_nb(s, y1, ref, gold, T, weights=W)
            Wg = W[:, gold]; ag, qg, pg = wmass(Wg, s[gold], ref[gold])
            res[(mname, "gold_only")] = (nb_from_masses(ag, qg, T), nb_treat_all(pg, T))
            alpha_hat, beta_hat = float(al[0, 0]), float(be[0, 0])
        for (mname, est), (nb, nball) in res.items():
            bnb, bnball = res[(mname, "benchmark")]
            lo, hi = pct_ci(nb[1:]); dl, dh = pct_ci((nb - nball)[1:])
            other = "GBM" if mname == "LR" else "LR"
            dmod = nb - res[(other, est)][0]; bdmod = bnb - res[(other, "benchmark")][0]
            for j, t in enumerate(T):
                rows.append({"draw": draw, "benchmark": bench_name, "model": mname, "estimator": est, "t": t,
                             "nb": nb[0, j], "nb_all": nball[0, j], "nb_bench": bnb[0, j], "nball_bench": bnball[0, j],
                             "cover_bench": lo[j] <= bnb[0, j] <= hi[j], "width": hi[j] - lo[j],
                             "d_vs_all": nb[0, j] - nball[0, j], "d_vs_all_bench": bnb[0, j] - bnball[0, j],
                             "d_vs_other": dmod[0, j], "d_vs_other_bench": bdmod[0, j]})
    meta = {"draw": draw, "ds_pi": ds_par[0], "ds_alpha": ds_par[1], "ds_beta": ds_par[2],
            "prev_single": y1.mean(), "prev_majority": maj.mean(), "prev_ds": ds_post.mean(),
            "alpha_single_vs_maj_full": float((y1 * maj).sum() / maj.sum()),
            "beta_single_vs_maj_full": float(((1 - y1) * (1 - maj)).sum() / (1 - maj).sum()),
            "n_nodules": len(y1), "n_patients": len(up), "n_gold_nodules": int(gold.sum())}
    from sklearn.metrics import roc_auc_score
    for mname, s in scores.items():
        meta[f"auroc_{mname}_vs_single"] = roc_auc_score(y1, s); meta[f"auroc_{mname}_vs_majority"] = roc_auc_score(maj, s)
    return rows, meta


if __name__ == "__main__":
    from multiprocessing import Pool
    d = load()
    tag = f"rule{RULE}"
    with Pool(2) as pool:
        out = pool.starmap(one_draw, [(d, k) for k in range(DRAWS)])
    pd.DataFrame([r for rows, _ in out for r in rows]).to_parquet(OUT / f"lidc_{tag}.parquet", index=False)
    pd.DataFrame([m for _, m in out]).to_csv(OUT / f"lidc_{tag}_meta.csv", index=False)
    json.dump({"T": T.tolist(), "draws": DRAWS, "B": B, "gold_frac": GOLD_FRAC, "rule": RULE, "features": FEAT},
              open(OUT / f"lidc_{tag}_config.json", "w"), indent=1)
    print("done", tag)
