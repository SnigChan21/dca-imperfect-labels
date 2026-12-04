# Decision-curve analysis under imperfect labels

Tools and experiments for estimating and correcting the **net benefit** of a clinical prediction model when the reference labels it is evaluated against contain errors (for example, from human graders).

Decision-curve analysis (DCA) counts true and false positives against reference labels. If those labels are wrong, the decision curve, the treat-all line and the model-versus-treat-all comparison are all biased. This repository provides:

- **Closed-form bias** of net benefit, of the treat-all policy and of their difference under class-conditional label error, with a numerical check (`src/test_core.py`).
- **Corrected estimators** (`src/nb_core.py`):
  - *inversion* with known or estimated reader error rates (matrix method), with safeguards: Youden index floored at 0.1, prevalence clipped to [0, 1], true-positive mass clipped to its feasible range;
  - *score-stratified inversion* for errors that vary with the score;
  - *two-phase imputation*, which uses a validation subsample with better labels and does not assume uniform errors;
  - percentile-bootstrap confidence intervals (case or patient-cluster resampling).
- **Simulation study:** 42 scenarios with uniform and borderline-case (instance-dependent) errors, N = 200, 500 and 2,000.
- **Multi-reader benchmark** on LIDC-IDRI (897 lung nodules, four radiologists each): recovering the consensus decision curve from one reader's labels.
- **Two screening datasets** (Diabetic Retinopathy Debrecen, Cleveland heart disease) under injected grader error, plus a check that confident-learning training does not remove the evaluation bias.

## Quick example

```python
import numpy as np
from nb_core import net_benefit, corrected_nb, imputed_nb

t = np.array([0.1, 0.2, 0.3])
nb_naive = net_benefit(y_noisy, scores, t)                       # labels taken at face value
nb_inv, nb_all, flag = corrected_nb(y_noisy, scores, t, alpha=0.85, beta=0.90)  # known reader sensitivity/specificity
nb_imp, nb_all_imp = imputed_nb(scores, y_noisy, y_gold, gold_mask, t)          # validation subsample with better labels
```

## Requirements

CPU only. Tested with Python 3.13 on a 2-core machine with 7 GB of RAM.

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # important: prevents thread oversubscription
```

## Data

All data are public and are not redistributed here.

```bash
python scripts/get_data.py      # Debrecen (UCI) and Cleveland (PMLB, original UCI coding), checksum-verified
python src/lidc_extract.py      # LIDC-IDRI reader annotations from pylidc (~6 min, no CT images needed)
```

If a download is blocked on your network, `scripts/get_data.py` lists the manual download links.

## Running the experiments

Run from `src/`:

| Step | Command | Time (2 cores) |
|---|---|---|
| Check the bias formula and corrections | `python test_core.py` | seconds |
| Simulation study | `python sim.py` | ~42 min |
| LIDC-IDRI benchmark | `RULE=4 python lidc_bench.py && RULE=3 python lidc_bench.py` | ~3 min |
| Screening datasets + noise-robust training | `python case_studies.py` | ~2 min |
| Summaries | `python sim_analyze.py && python lidc_analyze.py rule4 rule3 && python case_analyze.py` | seconds |
| Figures | `python figures.py` | seconds |

All random seeds are fixed. `results/` contains the summary tables (CSV/JSON) and figures from a full run. Per-replicate outputs (`*.parquet`) are not committed; the scripts regenerate them.

## Repository layout

```
src/nb_core.py        estimators and bootstrap helpers
src/test_core.py      numerical verification of the bias formula and corrections
src/sim.py            simulation study               src/sim_analyze.py    summaries
src/lidc_extract.py   LIDC annotations via pylidc    src/lidc_bench.py     multi-reader benchmark
src/lidc_analyze.py   LIDC summaries                 src/case_studies.py   screening datasets + cleanlab check
src/case_analyze.py   screening-dataset summaries    src/figures.py        all figures
scripts/get_data.py   dataset download + checksums
results/              summary tables and figures
```

## Data sources

- **Diabetic Retinopathy Debrecen:** Antal & Hajdu, *Knowledge-Based Systems* 60 (2014); UCI Machine Learning Repository, id 329.
- **Cleveland heart disease:** Detrano et al., *American Journal of Cardiology* 64 (1989); UCI Machine Learning Repository, accessed through PMLB (Olson et al., *BioData Mining* 10, 2017).
- **LIDC-IDRI:** Armato et al., *Medical Physics* 38 (2011), via the pylidc library (Hancock & Magnan, *Journal of Medical Imaging* 3, 2016); distributed by The Cancer Imaging Archive under CC BY 3.0.

## Licence

MIT (see `LICENSE`).
