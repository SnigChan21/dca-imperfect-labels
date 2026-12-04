"""Summaries of the LIDC-IDRI multi-reader benchmark."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T_ = ROOT / "results/tables"
ORDER = ["naive", "corrected", "stratified", "imputation", "gold_only"]


def summarise(tag):
    d = pd.read_parquet(T_ / f"lidc_{tag}.parquet")
    d = d[d.estimator != "benchmark"].copy()
    d["err"] = d.nb - d.nb_bench
    d["agree_all"] = np.where(d.d_vs_all_bench.abs() > 0.01, np.sign(d.d_vs_all) == np.sign(d.d_vs_all_bench), np.nan)
    d["agree_model"] = np.where(d.d_vs_other_bench.abs() > 0.005, np.sign(d.d_vs_other) == np.sign(d.d_vs_other_bench), np.nan)
    per_t = d.groupby(["benchmark", "model", "estimator", "t"]).agg(
        bias=("err", "mean"), sd=("err", "std"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
        cover=("cover_bench", "mean"), width=("width", "median"), agree_all=("agree_all", "mean"),
        agree_model=("agree_model", "mean"), nb_bench=("nb_bench", "mean")).reset_index()
    per_t.to_csv(T_ / f"lidc_{tag}_per_threshold.csv", index=False)
    s = per_t.groupby(["benchmark", "model", "estimator"]).agg(
        abs_bias=("bias", lambda b: b.abs().mean()), sd=("sd", "mean"), rmse=("rmse", "mean"),
        cover=("cover", "mean"), width=("width", "mean"), agree_all=("agree_all", "mean"),
        agree_model=("agree_model", "mean")).reset_index()
    # integrated absolute error per draw (mean |err| over thresholds), then median and IQR over draws
    iae = d.groupby(["benchmark", "model", "estimator", "draw"]).err.apply(lambda e: e.abs().mean()).reset_index()
    q = iae.groupby(["benchmark", "model", "estimator"]).err.quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = ["iae_q25", "iae_median", "iae_q75"]
    s = s.merge(q.reset_index(), on=["benchmark", "model", "estimator"])
    # share of draws in which each estimator beats naive on integrated error
    piv = iae.pivot_table(index=["benchmark", "model", "draw"], columns="estimator", values="err")
    for e in ORDER[1:]:
        s.loc[s.estimator == e, "beats_naive_share"] = s[s.estimator == e].apply(
            lambda r: float((piv.loc[(r.benchmark, r.model)][e] < piv.loc[(r.benchmark, r.model)]["naive"]).mean()), axis=1)
    s["estimator"] = pd.Categorical(s.estimator, ORDER); s = s.sort_values(["benchmark", "model", "estimator"])
    s.to_csv(T_ / f"lidc_{tag}_summary.csv", index=False)
    m = pd.read_csv(T_ / f"lidc_{tag}_meta.csv")
    meta = {c: {"mean": float(m[c].mean()), "min": float(m[c].min()), "max": float(m[c].max())}
            for c in m.columns if c != "draw"}
    json.dump(meta, open(T_ / f"lidc_{tag}_meta_summary.json", "w"), indent=1)
    print(s.round(3).to_string(index=False)); print(json.dumps({k: {kk: round(v, 3) for kk, v in vv.items()} for k, vv in meta.items()}, indent=0))


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["rule4"]:
        summarise(tag)
