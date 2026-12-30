"""Download RFMiD (laser scar label: LS) and write data/manifest.csv.

    python download_data.py            # every laser image + a random sample of the others (500 images, about 1.3 GB)
    python download_data.py --full     # all 3200 images (about 8 GB)
    python download_data.py --rfmid2   # also RFMiD 2.0 (860 images, 64 MB)

RFMiD is CC BY 4.0 (Pachade et al., Data 2021). The official copy is on IEEE DataPort
and needs a free account; this script reads a public mirror of the same files.
RFMiD 2.0 (Panchal et al., Data 2023, CC BY 4.0) comes straight from Zenodo.
"""
import argparse
import csv
import hashlib
import io
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/ctmedtech/RFMID/resolve/main/"
ZENODO = "https://zenodo.org/records/7505822/files/RFMiD2_0.zip?download=1"
ZENODO_MD5 = "f9fe268dd74825fd89a9e212c1e48624"
# split: (folder, image folder, label table, non-laser images kept in the sample)
SPLITS = {
    "train": ("Training_Set/Training_Set/", "Training", "RFMiD_Training_Labels.csv", 253),
    "val": ("Evaluation_Set/Evaluation_Set/", "Validation", "RFMiD_Validation_Labels.csv", 83),
    "test": ("Test_Set/Test_Set/", "Test", "RFMiD_Testing_Labels.csv", 85),
}
SPLITS2 = {"train": ("Training_set", "RFMiD_2_Training_labels.csv"),
           "val": ("Validation_set", "RFMiD_2_Validation_labels.csv"),
           "test": ("Test_set", "RFMiD_2_Testing_labels.csv")}


def fetch(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
                if len(data) == int(r.headers.get("Content-Length", len(data))):
                    return data
        except OSError as e:
            if k == tries - 1:
                raise RuntimeError(f"could not download {url}: {e}")
        time.sleep(2 ** k)
    raise RuntimeError(f"incomplete download: {url}")


def read_table(raw):
    text = raw.decode("utf-8-sig", errors="replace")
    return [{k.strip(): v for k, v in r.items() if k} for r in csv.DictReader(io.StringIO(text))]


def findings(row, skip):
    return " ".join(k for k, v in row.items() if k not in skip and (v or "").strip() in ("1", "1.0"))


def rfmid(out, full, workers):
    rows, jobs = [], []
    for split, (folder, sub, table, n_neg) in SPLITS.items():
        labels = read_table(fetch(MIRROR + folder + table))
        laser = [r for r in labels if r["LS"] == "1"]
        other = [r for r in labels if r["LS"] != "1"]
        if not full:
            other = random.Random(0).sample(other, n_neg)
        for r in laser + other:
            path = out / "rfmid" / split / f"{r['ID']}.png"
            rows.append(dict(dataset="rfmid", split=split, id=r["ID"], laser=int(r["LS"] == "1"),
                             findings=findings(r, ("ID", "Disease_Risk", "LS")), path=path.as_posix()))
            jobs.append((MIRROR + folder + f"{sub}/{r['ID']}.png", path))

    def get(job):
        url, path = job
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(fetch(url))
            tmp.rename(path)

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(get, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"RFMiD {i}/{len(jobs)}", flush=True)
    return rows


def rfmid2(out):
    raw = fetch(ZENODO)
    if hashlib.md5(raw).hexdigest() != ZENODO_MD5:
        raise RuntimeError("RFMiD 2.0 checksum does not match the Zenodo record")
    rows, outer = [], zipfile.ZipFile(io.BytesIO(raw))
    for split, (name, table) in SPLITS2.items():
        inner = zipfile.ZipFile(io.BytesIO(outer.read(name + ".zip")))
        files = {Path(n).name: n for n in inner.namelist()}
        folder = out / "rfmid2" / split
        folder.mkdir(parents=True, exist_ok=True)
        for r in read_table(inner.read(files[table])):
            if f"{r['ID']}.jpg" not in files:
                continue
            path = folder / f"{r['ID']}.jpg"
            path.write_bytes(inner.read(files[f"{r['ID']}.jpg"]))
            rows.append(dict(dataset="rfmid2", split=split, id=r["ID"], laser=int(r["LS"] == "1"),
                             findings=findings(r, ("ID", "LS")), path=path.as_posix()))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--full", action="store_true", help="all 3200 RFMiD images")
    ap.add_argument("--rfmid2", action="store_true", help="also download RFMiD 2.0")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    rows = rfmid(a.out, a.full, a.workers) + (rfmid2(a.out) if a.rfmid2 else [])
    with open(a.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for d in sorted({r["dataset"] for r in rows}):
        for s in SPLITS:
            sel = [r for r in rows if r["dataset"] == d and r["split"] == s]
            print(f"{d} {s}: {len(sel)} images, {sum(r['laser'] for r in sel)} with laser marks")
