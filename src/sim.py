"""Simulation study: bias, ranking flips and bootstrap CI coverage of net-benefit estimators
under class-conditional (uniform) and instance-dependent (boundary) reference-standard error.

Estimators (all computed on the same sample of N cases, every case has a noisy label;
a random 25% "validation substudy" additionally has the true label):
  naive    NB from noisy labels
  oracle   inversion with the true marginal (alpha, beta)
  est      inversion with (alpha, beta) estimated in the validation substudy
  strat    score-stratified inversion, (alpha_k, beta_k) per score tercile from the substudy
  imp      two-phase imputation: P(Y=1 | Ytilde, score) learned on the substudy
  gold     NB from the substudy's true labels only (ignores the noisy majority)
95% percentile bootstrap CIs (cases resampled; substudy membership travels with the case,
so uncertainty in alpha/beta is propagated).
"""
import itertools
import zlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nb_core import (DELTA, SMOOTH, boot_weights, invert, masses, nb_from_masses,  # noqa: E402
                     nb_treat_all, pct_ci, imputed_nb)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables"; OUT.mkdir(parents=True, exist_ok=True)
T = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.40])
R = int(os.environ.get("R", 1000)); B = int(os.environ.get("B", 400))
GOLD_FRAC = 0.25; K_BINS = 3; SIGMA_B = 0.15
COEF = np.array([1.2, 0.8, 0.5, 0.3, 0.0])
LEVELS = {"mild": (0.95, 0.95), "moderate": (0.85, 0.90), "severe": (0.70, 0.85), "near-singular": (0.60, 0.55)}


def intercept_for(pi, rng):
    X = rng.normal(size=(400_000, 5)); lin = X @ COEF
    lo, hi = -10, 5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(mid + lin)))).mean() < pi else (lo, mid)
    return (lo + hi) / 2


def draw(n, c0, rng):
    X = rng.normal(size=(n, 5)); eta = 1 / (1 + np.exp(-(c0 + X @ COEF)))
    return eta, (rng.random(n) < eta).astype(int)


def flip_probs(eta, y, noise, alpha, beta, scale=None):
    """Per-case flip probability. 'uniform': 1-alpha / 1-beta. 'boundary': proportional to a
    Gaussian bump in eta around 0.5, scaled per class to match the target marginals (capped at 0.95)."""
    if noise == "uniform":
        return np.where(y == 1, 1 - alpha, 1 - beta)
    g = np.exp(-(eta - 0.5) ** 2 / (2 * SIGMA_B ** 2))
    c1, c0 = scale
    return np.minimum(np.where(y == 1, c1 * g, c0 * g), 0.95)


def boundary_scale(eta, y, alpha, beta):
    g = np.exp(-(eta - 0.5) ** 2 / (2 * SIGMA_B ** 2))
    out = []
    for cls, target in ((1, 1 - alpha), (0, 1 - beta)):
        gc = g[y == cls]; lo, hi = 0.0, 1e4
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.minimum(mid * gc, 0.95).mean() < target else (lo, mid)
        out.append((lo + hi) / 2)
    return tuple(out)


def w_alpha_beta(W, y, yt, mask):
    """Weighted (alpha, beta) from the substudy; W (B, n) -> arrays (B, 1)."""
    Wg = W[:, mask]; yg, ytg = y[mask], yt[mask]
    al = (Wg @ ((yg == 1) & (ytg == 1)) + SMOOTH) / (Wg @ (yg == 1) + 2 * SMOOTH)
    be = (Wg @ ((yg == 0) & (ytg == 0)) + SMOOTH) / (Wg @ (yg == 0) + 2 * SMOOTH)
    return al[:, None], be[:, None]


def strat_nb(W, s, yt, y, gold, edges):
    """Score-stratified corrected NB, vectorised over bootstrap rows."""
    bins = np.digitize(s, edges); a_tot = pi_tot = q_tot = 0.0
    n = W.sum(1, keepdims=True)
    for k in range(len(edges) + 1):
        ind = (bins == k)
        al, be = w_alpha_beta(W, y, yt, gold & ind)
        J = np.maximum(al + be - 1, DELTA)
        D = (s[:, None] >= T[None, :]) & ind[:, None]
        atil = (W @ (D * yt[:, None])) / n; q = (W @ D) / n
        pk = (W @ ind)[:, None] / n; pitil = (W @ (yt * ind))[:, None] / n
        pik = np.clip((pitil - (1 - be) * pk) / J, 0, pk)
        ak = np.clip((atil - (1 - be) * q) / J, np.maximum(0, q - (pk - pik)), np.minimum(q, pik))
        a_tot = a_tot + ak; pi_tot = pi_tot + pik; q_tot = q_tot + q
    return nb_from_masses(a_tot, q_tot, T), nb_treat_all(pi_tot, T)


def run_scenario(args):
    noise, level, pi, N = args
    alpha, beta = LEVELS[level]
    rng = np.random.default_rng(zlib.crc32(str((noise, level, pi, N)).encode()))
    c0 = intercept_for(pi, np.random.default_rng(1))
    # population truth (large Monte Carlo sample)
    etaP, yP = draw(2_000_000, c0, np.random.default_rng(2))
    scale = boundary_scale(etaP, yP, alpha, beta) if noise == "boundary" else None
    fP = flip_probs(etaP, yP, noise, alpha, beta, scale)
    ytP = np.where(np.random.default_rng(3).random(len(yP)) < fP, 1 - yP, yP)
    al_m = ((yP == 1) & (ytP == 1)).sum() / (yP == 1).sum()      # realised marginal alpha
    be_m = ((yP == 0) & (ytP == 0)).sum() / (yP == 0).sum()
    aP, qP, piP = masses(yP, etaP, T)
    nb_true = nb_from_masses(aP, qP, T); d_true = nb_true - nb_treat_all(piP, T)
    atP, _, _ = masses(ytP, etaP, T)
    nb_noisy_pop = nb_from_masses(atP, qP, T)
    del etaP, yP, ytP, fP
    rows = []
    for r in range(R):
        eta, y = draw(N, c0, rng); s = eta
        yt = np.where(rng.random(N) < flip_probs(eta, y, noise, alpha, beta, scale), 1 - y, y)
        gold = np.zeros(N, bool); gold[rng.choice(N, int(round(GOLD_FRAC * N)), replace=False)] = True
        edges = np.quantile(s, [1 / 3, 2 / 3])
        W = np.vstack([np.ones((1, N)), boot_weights(N, B, rng)])      # row 0 = point estimate
        n = W.sum(1, keepdims=True)
        D = (s[:, None] >= T[None, :]).astype(float)
        q = (W @ D) / n
        atil = (W @ (D * yt[:, None])) / n; pitil = (W @ yt)[:, None] / n
        est = {}
        est["naive"] = (nb_from_masses(atil, q, T), nb_treat_all(pitil, T))
        a, p, _ = invert(atil, q, pitil, al_m, be_m); est["oracle"] = (nb_from_masses(a, q, T), nb_treat_all(p, T))
        al, be = w_alpha_beta(W, y, yt, gold)
        a, p, fl = invert(atil, q, pitil, al, be); clipped = invert.last_clipped
        est["est"] = (nb_from_masses(a, q, T), nb_treat_all(p, T))
        est["strat"] = strat_nb(W, s, yt, y, gold, edges)
        est["imp"] = imputed_nb(s, yt, y, gold, T, weights=W)
        Wg = W[:, gold]; ng = Wg.sum(1, keepdims=True); Dg = D[gold]
        ag = (Wg @ (Dg * y[gold][:, None])) / ng; qg = (Wg @ Dg) / ng; pg = (Wg @ y[gold])[:, None] / ng
        est["gold"] = (nb_from_masses(ag, qg, T), nb_treat_all(pg, T))
        for name, (nb, nball) in est.items():
            d = nb - nball
            lo, hi = pct_ci(nb[1:]); dlo, dhi = pct_ci(d[1:])
            for j, t in enumerate(T):
                rows.append({"noise": noise, "level": level, "pi": pi, "N": N, "rep": r, "estimator": name,
                             "t": t, "nb_hat": nb[0, j], "nb_true": nb_true[j], "nb_noisy_pop": nb_noisy_pop[j],
                             "d_hat": d[0, j], "d_true": d_true[j],
                             "cover": lo[j] <= nb_true[j] <= hi[j], "width": hi[j] - lo[j],
                             "d_cover": dlo[j] <= d_true[j] <= dhi[j],
                             "J_flag": bool(fl[0, 0]) if name == "est" else False,
                             "J_flag_boot": float(fl[1:].mean()) if name == "est" else 0.0,
                             "clip_boot": float(np.mean(clipped[1:])) if name == "est" else 0.0,
                             "alpha_m": al_m, "beta_m": be_m})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"sim_{noise}_{level}_{pi}_{N}.parquet", index=False)
    print(f"done {noise:8s} {level:13s} pi={pi} N={N:4d} alpha_m={al_m:.3f} beta_m={be_m:.3f}", flush=True)
    return str(args)


def grid():
    g = []
    for noise in ("uniform", "boundary"):
        for level in LEVELS:
            if noise == "boundary" and level == "near-singular":
                continue
            for pi, N in itertools.product((0.1, 0.3), (200, 500, 2000)):
                g.append((noise, level, pi, N))
    return g


if __name__ == "__main__":
    todo = [a for a in grid() if not (OUT / f"sim_{a[0]}_{a[1]}_{a[2]}_{a[3]}.parquet").exists()]
    if os.environ.get("ONLY"):
        todo = todo[:int(os.environ["ONLY"])]
    with Pool(int(os.environ.get("PROCS", 2))) as p:
        list(p.imap_unordered(run_scenario, todo))
    json.dump({"T": T.tolist(), "R": R, "B": B, "gold_frac": GOLD_FRAC, "K_bins": K_BINS,
               "sigma_boundary": SIGMA_B, "levels": LEVELS, "delta": DELTA, "smooth": SMOOTH},
              open(OUT / "sim_config.json", "w"), indent=1)
