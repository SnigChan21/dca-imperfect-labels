"""All figures, produced from result files only (plus one analytic illustration)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from nb_core import bias_closed_form, masses, nb_from_masses, nb_treat_all  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T_, F = ROOT / "results/tables", ROOT / "results/figures"
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
# Okabe-Ito palette
C = {"naive": "#999999", "oracle": "#000000", "known_rates": "#000000", "est": "#E69F00", "est_rates": "#E69F00",
     "corrected": "#E69F00", "strat": "#56B4E9", "stratified": "#56B4E9", "imp": "#009E73", "imputation": "#009E73",
     "gold": "#CC79A7", "gold_only": "#CC79A7", "benchmark": "#0072B2"}
LAB = {"naive": "naive (noisy labels)", "oracle": "inversion, true rates", "known_rates": "inversion, known rates",
       "est": "inversion, estimated rates", "est_rates": "inversion, estimated rates", "corrected": "inversion, estimated rates",
       "strat": "score-stratified inversion", "stratified": "score-stratified inversion", "imp": "two-phase imputation",
       "imputation": "two-phase imputation", "gold": "validation subsample only", "gold_only": "validation subsample only",
       "benchmark": "consensus benchmark"}


def fig_illustration():
    """Analytic illustration of Proposition 1: true vs noisy decision curves (large Monte Carlo sample)."""
    rng = np.random.default_rng(0); n = 1_000_000
    X = rng.normal(size=(n, 5)); coef = np.array([1.2, 0.8, 0.5, 0.3, 0.0])
    eta = 1 / (1 + np.exp(-(-1.6 + X @ coef))); y = (rng.random(n) < eta).astype(int)
    t = np.linspace(0.02, 0.6, 59)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, (al, be, title) in zip(axes, [(0.85, 0.90, r"$\alpha=0.85,\ \beta=0.90$"), (0.95, 0.80, r"$\alpha=0.95,\ \beta=0.80$")]):
        yt = np.where(rng.random(n) < np.where(y == 1, 1 - al, 1 - be), 1 - y, y)
        a, q, pi = masses(y, eta, t); at, _, pit = masses(yt, eta, t)
        nb, nbt = nb_from_masses(a, q, t), nb_from_masses(at, q, t)
        cf = nb + bias_closed_form(a, q - a, al, be, t)
        ax.plot(t, nb, color="#0072B2", lw=1.6, label="model, true labels")
        ax.plot(t, nbt, color="#D55E00", lw=1.6, label="model, noisy labels")
        ax.plot(t[::4], cf[::4], "o", ms=2.6, color="#D55E00", label="Eq. (2) prediction")
        ax.plot(t, nb_treat_all(pi, t), color="#0072B2", lw=1, ls="--", label="treat all, true")
        ax.plot(t, nb_treat_all(pit, t), color="#D55E00", lw=1, ls="--", label="treat all, noisy")
        ax.axhline(0, color="k", lw=0.5); ax.set_ylim(-0.08, max(nb.max(), nbt.max()) + 0.03)
        ax.set_xlabel("threshold probability $p_t$"); ax.set_title(title, fontsize=8.5)
    axes[0].set_ylabel("net benefit"); axes[1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig(F / "fig_illustration.png", dpi=220); plt.close(fig)


def fig_sim():
    s = pd.read_csv(T_ / "sim_summary.csv")
    ests = ["naive", "oracle", "est", "strat", "imp", "gold"]
    for metric, fname, ylab in (("rmse", "fig_sim_rmse.png", "RMSE of net benefit"),
                                ("cover", "fig_sim_coverage.png", "95% CI coverage")):
        fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=(metric == "cover"))
        for i, noise in enumerate(["uniform", "boundary"]):
            for j, (level, pi) in enumerate([("moderate", 0.1), ("moderate", 0.3), ("severe", 0.1), ("severe", 0.3)]):
                ax = axes[i, j]
                g = s[(s.noise == noise) & (s.level == level) & (s.pi == pi)]
                for e in ests:
                    h = g[g.estimator == e].sort_values("N")
                    ax.plot(h.N, h[metric], marker="o", ms=2.5, lw=1.1, color=C[e], label=LAB[e],
                            ls=":" if e == "oracle" else "-")
                ax.set_xscale("log"); ax.set_xticks([200, 500, 2000]); ax.set_xticklabels(["200", "500", "2000"])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                if metric == "cover":
                    ax.axhline(0.95, color="k", lw=0.6, ls="--"); ax.set_ylim(0, 1.02)
                ax.set_title(f"{noise}, {level}, $\\pi$={pi}", fontsize=7.5)
                if i == 1: ax.set_xlabel("N")
            axes[i, 0].set_ylabel(ylab)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8)
        fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(F / fname, dpi=220); plt.close(fig)


def fig_lidc(tag="rule4"):
    d = pd.read_parquet(T_ / "lidc_rule4.parquet")
    d = d[(d.benchmark == "majority") & (d.model == "LR")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axes[0]
    for e in ["benchmark", "naive", "corrected", "imputation"]:
        g = d[d.estimator == e].groupby("t").nb
        m, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
        ax.plot(m.index, m.values, color=C[e], lw=1.6 if e == "benchmark" else 1.2, label=LAB[e])
        if e != "benchmark":
            ax.fill_between(m.index, lo.values, hi.values, color=C[e], alpha=0.15, lw=0)
    ga = d[d.estimator == "benchmark"].groupby("t").nb_all.mean()
    ax.plot(ga.index, ga.values, color=C["benchmark"], ls="--", lw=0.9, label="treat all (benchmark)")
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("threshold probability $p_t$"); ax.set_ylabel("net benefit")
    ax.set_ylim(-0.15, 0.35); ax.set_title("(a) LR, rating $\\geq$4: decision curves", fontsize=7.5)
    ax.legend(fontsize=5.8, loc="lower left")
    for ax, rule, ttl in ((axes[1], "rule4", "(b) bias, rating $\\geq$4"), (axes[2], "rule3", "(c) bias, rating $\\geq$3")):
        pt = pd.read_csv(T_ / f"lidc_{rule}_per_threshold.csv")
        sub = pt[pt.benchmark == "majority"]
        for e in ["naive", "corrected", "stratified", "imputation", "gold_only"]:
            g = sub[sub.estimator == e].groupby("t").bias.mean()
            ax.plot(g.index, g.values, color=C[e], marker="o", ms=2.2, lw=1.1, label=LAB[e])
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("threshold probability $p_t$"); ax.set_title(ttl, fontsize=7.5)
    axes[1].set_ylabel("mean error vs consensus")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(F / "fig_lidc.png", dpi=220); plt.close(fig)


def fig_cases():
    s = pd.read_csv(T_ / "case_summary.csv")
    ests = ["naive", "known_rates", "est_rates", "imputation", "gold_only"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for ax, (ds, noise) in zip(axes, [("debrecen", "uniform"), ("debrecen", "boundary"), ("cleveland", "uniform"), ("cleveland", "boundary")]):
        g = s[(s.dataset == ds) & (s.noise == noise)]
        x = np.arange(3); w = 0.16
        for k, e in enumerate(ests):
            v = [g[(g.level == lv) & (g.estimator == e)].mae.iloc[0] for lv in ["mild", "moderate", "severe"]]
            ax.bar(x + (k - 2) * w, v, w, color=C[e], label=LAB[e])
        ax.set_xticks(x); ax.set_xticklabels(["mild", "moderate", "severe"], fontsize=7)
        ax.set_title(f"{ds.capitalize()}, {noise} error", fontsize=7.5)
    axes[0].set_ylabel("mean |error| of decision curve")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(F / "fig_cases.png", dpi=220); plt.close(fig)
    b = pd.read_csv(T_ / "case_partB_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, ds in zip(axes, ["debrecen", "cleveland"]):
        for tr, col in (("standard", "#999999"), ("cleanlab", "#009E73")):
            g = b[(b.dataset == ds) & (b.training == tr)]
            ax.plot(g.t, g.gap, color=col, lw=1.4, label=f"{tr} training: observed")
            ax.plot(g.t, g.gap_predicted, color=col, lw=0, marker="x", ms=3.5, label=f"{tr} training: Eq. (2)")
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("threshold probability $p_t$")
        ax.set_title(ds.capitalize(), fontsize=8)
    axes[0].set_ylabel("NB(noisy test) - NB(clean test)"); axes[1].legend(fontsize=6.3)
    fig.tight_layout(); fig.savefig(F / "fig_noise_robust_training.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["illustration", "sim", "lidc", "cases"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("ok", w)
