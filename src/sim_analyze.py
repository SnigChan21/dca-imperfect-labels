"""Aggregate simulation results into summary tables (CSV) used by the figures."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T_ = ROOT / "results/tables"
ORDER = ["naive", "oracle", "est", "strat", "imp", "gold"]


def load():
    return pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(T_ / "sim_*.parquet"))))


def main():
    df = load()
    df["err"] = df.nb_hat - df.nb_true
    df["flip"] = (np.sign(df.d_hat) != np.sign(df.d_true)) & (df.d_true.abs() > 0.01)
    df["flip_eligible"] = df.d_true.abs() > 0.01
    key = ["noise", "level", "pi", "N", "estimator"]
    # per threshold
    g = df.groupby(key + ["t"])
    per_t = g.agg(bias=("err", "mean"), sd=("err", "std"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
                  cover=("cover", "mean"), width=("width", "median"), d_cover=("d_cover", "mean"),
                  flips=("flip", "sum"), elig=("flip_eligible", "sum"),
                  nb_true=("nb_true", "first"), nb_noisy_pop=("nb_noisy_pop", "first")).reset_index()
    per_t["flip_rate"] = per_t.flips / per_t.elig.replace(0, np.nan)
    per_t.to_csv(T_ / "sim_per_threshold.csv", index=False)
    # averaged over thresholds
    summ = per_t.groupby(key).agg(abs_bias=("bias", lambda b: b.abs().mean()), rmse=("rmse", "mean"),
                                  cover=("cover", "mean"), cover_min=("cover", "min"), width=("width", "mean"),
                                  flips=("flips", "sum"), elig=("elig", "sum")).reset_index()
    summ["flip_rate"] = summ.flips / summ.elig.replace(0, np.nan)
    naive = summ[summ.estimator == "naive"].set_index(["noise", "level", "pi", "N"]).rmse
    summ["rmse_ratio_vs_naive"] = summ.apply(lambda r: r.rmse / naive.loc[(r.noise, r.level, r.pi, r.N)], axis=1)
    summ["estimator"] = pd.Categorical(summ.estimator, ORDER)
    summ = summ.sort_values(key)
    summ.to_csv(T_ / "sim_summary.csv", index=False)
    # best estimator per scenario (excluding the oracle, which needs unknowable rates)
    feas = summ[summ.estimator != "oracle"]
    best = feas.loc[feas.groupby(["noise", "level", "pi", "N"], observed=True).rmse.idxmin()]
    best.to_csv(T_ / "sim_best.csv", index=False)
    # boundary-instability diagnostics for the estimated-rates inversion
    diag = df[df.estimator == "est"].groupby(["noise", "level", "pi", "N"]).agg(
        J_flag=("J_flag", "mean"), J_flag_boot=("J_flag_boot", "mean"), clip_boot=("clip_boot", "mean")).reset_index()
    diag.to_csv(T_ / "sim_diagnostics.csv", index=False)
    # population bias check: closed form is exact in the population (naive population NB - true NB)
    pop = per_t[per_t.estimator == "naive"][["noise", "level", "pi", "t", "nb_true", "nb_noisy_pop"]].drop_duplicates()
    pop["pop_bias"] = pop.nb_noisy_pop - pop.nb_true
    pop.to_csv(T_ / "sim_population_bias.csv", index=False)
    print(summ[(summ.level == "moderate")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
