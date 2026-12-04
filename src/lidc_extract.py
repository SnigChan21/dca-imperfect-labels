"""Extract LIDC-IDRI nodule-level, reader-level annotations from the pylidc database.
One row per (nodule, annotation). Nodules are pylidc clusters of annotations (one per reader)."""
import numpy as np
for k, v in {"int": int, "float": float, "bool": bool}.items():   # pylidc uses removed numpy aliases
    if not hasattr(np, k):
        setattr(np, k, v)
import pandas as pd
import pylidc as pl
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CH = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation",
      "texture", "malignancy"]
rows = []
for si, s in enumerate(pl.query(pl.Scan).all()):
    try:
        nods = s.cluster_annotations(verbose=False)
    except Exception as e:  # noqa: BLE001
        print("skip", s.patient_id, e); continue
    for ni, nod in enumerate(nods):
        for ai, a in enumerate(nod):
            r = {"patient_id": s.patient_id, "scan_id": s.id, "nodule": f"{s.id}_{ni}", "n_ann": len(nod),
                 "ann_id": a.id, "slice_thickness": s.slice_thickness, "pixel_spacing": s.pixel_spacing}
            r.update({c: getattr(a, c) for c in CH})
            r.update({"diameter": a.diameter, "volume": a.volume, "surface_area": a.surface_area})
            rows.append(r)
    if si % 100 == 0:
        print(si, len(rows), flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data/lidc_annotations.csv", index=False)
print(df.shape, df.nodule.nunique(), df.groupby("nodule").n_ann.first().value_counts().sort_index().to_dict())
