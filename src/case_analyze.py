"""Summaries of the Debrecen/Cleveland re-analysis and the noise-robust-training check."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T_ = ROOT / "results/tables"
ORDER = ["naive", "known_rates", "est_rates", "imputation", "gold_only"]


def main():
    a = pd.read_parquet(T_ / "case_partA.parquet")
    s = a.groupby(["dataset", "noise", "level", "estimator"]).agg(
        mae=("mae", "mean"), mae_q90=("mae", lambda x: x.quantile(0.9))).reset_index()
    x = a[a.model == "XGB"].groupby(["dataset", "noise", "level", "estimator"]).agg(
        keep_xgb_vs_all=("concl_xgb_below_all", "mean"), keep_lr_vs_xgb=("concl_lr_above_xgb", "mean")).reset_index()
    s = s.merge(x, on=["dataset", "noise", "level", "estimator"])
    s["estimator"] = pd.Categorical(s.estimator, ORDER)
    s["level"] = pd.Categorical(s.level, ["mild", "moderate", "severe"])
    s = s.sort_values(["dataset", "noise", "level", "estimator"])
    s.to_csv(T_ / "case_summary.csv", index=False)
    b = pd.read_csv(T_ / "case_partB.csv")
    bb = b.groupby(["dataset", "training", "t"]).agg(gap=("gap", "mean"), gap_predicted=("gap_predicted", "mean"),
                                                   nb_clean=("nb_clean_test", "mean"),
                                                   nb_noisy=("nb_noisy_test", "mean")).reset_index()
    bb.to_csv(T_ / "case_partB_summary.csv", index=False)
    meta = json.load(open(T_ / "case_meta.json"))
    out = {d: {"max_abs_gap_minus_pred": float((bb[bb.dataset == d].gap - bb[bb.dataset == d].gap_predicted).abs().max()),
               "gap_range": [float(bb[bb.dataset == d].gap.min()), float(bb[bb.dataset == d].gap.max())]}
           for d in bb.dataset.unique()}
    json.dump(out, open(T_ / "case_partB_key.json", "w"), indent=1)
    print(s.round(3).to_string(index=False)); print(out)
    print({k: meta[k]["conclusions_true"] for k in ("debrecen", "cleveland")})


if __name__ == "__main__":
    main()
