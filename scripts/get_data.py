"""Download the two public screening datasets into data/raw/ and verify their checksums.

LIDC-IDRI needs no download: its reader annotations ship with the `pylidc` package
(run `python src/lidc_extract.py`).

If a download fails (some networks block these hosts), download the files manually:
  Debrecen : https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen
             -> unzip, place messidor_features.arff in data/raw/deb/
  Cleveland: https://github.com/EpistasisLab/pmlb/tree/master/datasets/heart_disease_cleveland
             -> place heart_disease_cleveland.tsv.gz in data/raw/cleve/ as hdc.tsv.gz
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
FILES = {
    "deb/messidor_features.arff": {
        "url": "https://archive.ics.uci.edu/static/public/329/diabetic+retinopathy+debrecen.zip",
        "member": "messidor_features.arff",
        "sha256": "b83485dd519127ac1ba06a95da5f1d12d4bde2a362eb32d7d353bdcabfa08a93"},
    "cleve/hdc.tsv.gz": {
        "url": "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/"
               "heart_disease_cleveland/heart_disease_cleveland.tsv.gz",
        "member": None,
        "sha256": "f901a05ccbd6bd1701b83ea8baa1c454be72cb8c41b00e2cec1bb09d6154e691"},
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ok = True
    for rel, spec in FILES.items():
        dest = RAW / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                with urllib.request.urlopen(spec["url"], timeout=60) as r:
                    blob = r.read()
                if spec["member"]:
                    with zipfile.ZipFile(io.BytesIO(blob)) as z:
                        name = next(n for n in z.namelist() if n.endswith(spec["member"]))
                        blob = z.read(name)
                dest.write_bytes(blob)
            except Exception as e:  # noqa: BLE001
                print(f"[download failed] {rel}: {e}\n  -> see manual instructions at the top of this script")
                ok = False
                continue
        digest = sha256(dest)
        match = digest == spec["sha256"]
        ok &= match
        print(f"{rel}: {'OK' if match else 'CHECKSUM MISMATCH (file differs from the reference version)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
