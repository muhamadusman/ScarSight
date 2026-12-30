"""Train on the RFMiD training split, set the photo threshold on training and validation, score the test split.

    python run_all.py                  # data/manifest.csv written by download_data.py
    python run_all.py --channel gray   # grey image, as in the paper
"""
import argparse
import csv
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from classify import ACCEPT, TOP, RegionClassifier
from scarsight import Config, overlay, process

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET = 0.85  # share of treated photos that the photo threshold should find
# best start / grow threshold per channel, from compare.py
THRESHOLDS = {"gray": (0.25, 0.15), "green": (0.25, 0.15), "pallor": (0.45, 0.25)}


def extract(path, cfg):
    cv2.setNumThreads(1)
    raw = cv2.imread(path)
    img, mask, _, (_, feats), (_, fine) = process(raw, cfg)
    return feats, img[mask > 0].mean(0), (raw.shape[1], raw.shape[0]), fine


def load(rows, cfg, workers, cache):
    key = json.dumps([asdict(cfg), [r["path"] for r in rows]])
    if cache.exists():
        old = pickle.loads(cache.read_bytes())
        if old["key"] == key:
            return old["out"]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(partial(extract, cfg=cfg), [r["path"] for r in rows], chunksize=4))
    cache.write_bytes(pickle.dumps(dict(key=key, out=out)))
    return out


def photo_threshold(feats, y, s, train, val, kind):
    """Highest threshold that finds the target share of treated photos.

    Uses the validation scores and 5-fold cross-validated scores of the training photos.
    """
    held = s.copy()
    fold = np.zeros(len(y), int)
    for c in (0, 1):
        idx = np.random.RandomState(0).permutation(np.flatnonzero(train & (y == c)))
        fold[idx] = np.arange(len(idx)) % 5
    for k in range(5):
        a, b = np.flatnonzero(train & (fold != k)), np.flatnonzero(train & (fold == k))
        held[b] = RegionClassifier(kind).fit([feats[i] for i in a], y[a]).score([feats[i] for i in b])
    laser = np.sort(held[(train | val) & (y == 1)])
    other = held[(train | val) & (y == 0)]
    t = float(laser[int(np.floor((1 - TARGET) * len(laser)))])
    print(f"threshold {t:.3f}: finds {np.mean(laser >= t):.2f} of {len(laser)} treated photos, "
          f"specificity {np.mean(other < t):.2f} (training by cross-validation, and validation)")
    return t


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def evaluate(name, y, s, t):
    pred = s >= t
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    fp, tn = int((pred & (y == 0)).sum()), int((~pred & (y == 0)).sum())
    rng = np.random.default_rng(0)
    pos, neg = s[y == 1], s[y == 0]
    boot = [roc_auc_score(y_b, np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            for y_b in [np.r_[np.ones(len(pos)), np.zeros(len(neg))]] for _ in range(1000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    (sl, sh), (cl, ch) = wilson(tp, tp + fn), wilson(tn, tn + fp)
    return {"set": name, "laser": len(pos), "other": len(neg), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "sensitivity": tp / (tp + fn), "sens_low": sl, "sens_high": sh,
            "specificity": tn / (tn + fp), "spec_low": cl, "spec_high": ch,
            "accuracy": (tp + tn) / len(y), "auc": roc_auc_score(y, s), "auc_low": lo, "auc_high": hi}


def panel(row, cfg, outliner, treated, path, note):
    """Photograph, blob response, candidates, accepted marks."""
    img, mask, response, _, (labels, feats) = process(row["path"], cfg)
    keep = (outliner.proba(feats) >= ACCEPT) & treated
    clean = img.copy()
    clean[mask == 0] = 0
    shots = [clean[:, :, ::-1], response, labels > 0, overlay(clean, labels, keep)[:, :, ::-1]]
    titles = ["Photograph", "Contrast enhancement", f"Candidates ({len(feats)})", f"Accepted marks ({keep.sum()})"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, im, t in zip(ax, shots, titles):
        a.imshow(im, cmap="gray", vmax=0.8 if t.startswith("Contrast") else None)
        a.set_title(t, fontsize=12)
        a.axis("off")
    fig.suptitle(note, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--channel", choices=list(THRESHOLDS), default="pallor")
    ap.add_argument("--classifier", choices=["svm", "forest"], default="svm")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    start = time.time()
    seed, grow = THRESHOLDS[a.channel]
    cfg = replace(Config(), channel=a.channel, seed=seed, grow=grow)
    cfg = replace(cfg, outline_seed=min(seed, cfg.outline_seed), outline_grow=min(grow, cfg.outline_grow))
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest)))
    data = load(rows, cfg, a.workers, a.manifest.parent / f"features_{a.channel}.pkl")
    feats = [d[0] for d in data]
    tint = np.array([d[1] for d in data])
    y = np.array([int(r["laser"]) for r in rows])
    split = np.array([f"{r['dataset']}/{r['split']}" for r in rows])
    camera = np.array([f"{d[2][0]}x{d[2][1]}" for d in data])
    dr = np.array(["DR" in r["findings"].split() for r in rows])

    train, val, test = (split == f"rfmid/{s}" for s in ("train", "val", "test"))
    model = RegionClassifier(a.classifier).fit([f for f, k in zip(feats, train) if k], y[train])
    s = model.score(feats)
    fine = [d[3] for d in data]
    outliner = RegionClassifier(a.classifier).fit([f for f, k in zip(fine, train) if k], y[train])
    drawn = np.array([(outliner.proba(f) >= ACCEPT).sum() for f in fine])
    t = photo_threshold(feats, y, s, train, val, a.classifier)

    common = camera == "2144x1424"
    sets = {"RFMiD validation (used for the threshold)": val,
            "RFMiD test": test,
            "RFMiD test, one camera only": test & common,
            "RFMiD test, laser vs diabetic retinopathy without laser": test & ((y == 1) | dr)}
    ext = np.char.startswith(split, "rfmid2/")
    if ext.any():
        sets["RFMiD 2.0, all images (external)"] = ext
    table = [evaluate(n, y[m], s[m], t) for n, m in sets.items()]
    # control: can the overall colour of the photograph alone tell the two groups apart?
    control = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0)
    control.fit(tint[train], y[train])
    control_auc = roc_auc_score(y[test], control.predict_proba(tint[test])[:, 1])

    with open(a.out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, table[0].keys())
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in table)
    with open(a.out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "id", "laser", "size", "candidates", "score", "predicted", "marks_drawn"])
        for r, c, ft, v, d in zip(rows, camera, feats, s, drawn):
            w.writerow([r["dataset"], r["split"], r["id"], r["laser"], c, len(ft), round(v, 4), int(v >= t), int(d) if v >= t else 0])
    summary = dict(channel=a.channel, classifier=a.classifier, threshold=round(t, 4), target_sensitivity=TARGET, top=TOP, accept=ACCEPT,
                   mean_colour_control_auc=round(control_auc, 3), config=asdict(cfg))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.out / "model.pkl").write_bytes(pickle.dumps(dict(model=model, outliner=outliner, threshold=t, config=cfg)))

    # sample panels: two best and one median hit, the worst miss, the worst false alarm, one clean negative
    idx = np.flatnonzero(test)
    order = idx[np.argsort(-s[idx])]
    hits = [i for i in order if y[i] and s[i] >= t]
    misses = [i for i in order if y[i] and s[i] < t]
    alarms = [i for i in order if not y[i] and s[i] >= t]
    clean = [i for i in order if not y[i] and s[i] < t]
    picks = ([("hit", i) for i in dict.fromkeys(hits[:2] + hits[len(hits) // 2:][:1])] +
             [("miss", i) for i in misses[-1:]] + [("false_alarm", i) for i in alarms[:1]] +
             [("correct_negative", i) for i in clean[len(clean) // 2:][:1]])
    for old in (a.out / "figures").glob("test_*.png"):
        old.unlink()
    for kind, i in picks:
        r = rows[i]
        panel(r, cfg, outliner, s[i] >= t, a.out / "figures" / f"test_{kind}_{r['id']}.png",
              f"RFMiD test {r['id']}: {'laser marks' if y[i] else 'no laser marks'}, "
              f"predicted {'laser marks' if s[i] >= t else 'none'} (score {s[i]:.2f}, threshold {t:.2f})")
    for r in table:
        print(f"{r['set']}: sens {r['sensitivity']:.2f} [{r['sens_low']:.2f}, {r['sens_high']:.2f}]  "
              f"spec {r['specificity']:.2f} [{r['spec_low']:.2f}, {r['spec_high']:.2f}]  acc {r['accuracy']:.2f}  "
              f"AUC {r['auc']:.2f} [{r['auc_low']:.2f}, {r['auc_high']:.2f}]  "
              f"(TP {r['TP']} FN {r['FN']} FP {r['FP']} TN {r['TN']})")
    found = test & (y == 1) & (s >= t)
    print(f"marks drawn per treated test photo that was found: median {np.median(drawn[found]):.0f}")
    print(f"mean colour control, RFMiD test AUC {control_auc:.2f}")
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
