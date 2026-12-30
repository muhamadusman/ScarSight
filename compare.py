"""Compare settings on the training split (5-fold cross-validation) and the validation split.

The test split is never read here. Writes results/settings.csv.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from classify import RegionClassifier
from scarsight import (Config, candidates, enhance, find_disc, find_vessels,
                       region_features, separate_background)

CHANNELS = ("gray", "green", "pallor")
THRESHOLDS = ((0.45, 0.25), (0.35, 0.20), (0.25, 0.15))
KINDS = ("svm", "forest")


def extract(path):
    cv2.setNumThreads(1)
    img, mask = separate_background(cv2.imread(path))
    vessels = find_vessels(img, mask)
    disc = find_disc(img, mask, vessels)
    out = {}
    for channel in CHANNELS:
        response = enhance(img, mask, vessels, replace(Config(), channel=channel))
        for seed, grow in THRESHOLDS:
            labels = candidates(response, vessels, disc, replace(Config(), seed=seed, grow=grow))
            out[channel, seed, grow] = region_features(img, labels)
    return out


def assess(job):
    (channel, seed, grow), kind, feats, y, train, fold = job
    s = np.zeros(len(y))
    for k in range(5):
        fit_on, held = train & (fold != k), train & (fold == k)
        model = RegionClassifier(kind, jobs=1).fit([feats[i] for i in np.flatnonzero(fit_on)], y[fit_on])
        s[held] = model.score([feats[i] for i in np.flatnonzero(held)])
    model = RegionClassifier(kind, jobs=1).fit([feats[i] for i in np.flatnonzero(train)], y[train])
    s[~train] = model.score([feats[i] for i in np.flatnonzero(~train)])
    n = np.array([len(f) for f in feats])
    return dict(channel=channel, seed=seed, grow=grow, classifier=kind,
                candidates_laser=round(n[y == 1].mean(), 1), candidates_other=round(n[y == 0].mean(), 1),
                auc_cv=round(roc_auc_score(y[train], s[train]), 3),
                auc_val=round(roc_auc_score(y[~train], s[~train]), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["dataset"] == "rfmid" and r["split"] in ("train", "val")]
    y = np.array([int(r["laser"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    fold = np.zeros(len(y), int)
    for c in (0, 1):  # same share of laser photos in every fold
        idx = np.random.RandomState(0).permutation(np.flatnonzero(train & (y == c)))
        fold[idx] = np.arange(len(idx)) % 5
    with ProcessPoolExecutor(a.workers) as ex:
        data = list(ex.map(extract, [r["path"] for r in rows], chunksize=4))
        jobs = [(key, kind, [d[key] for d in data], y, train, fold) for key in data[0] for kind in KINDS]
        table = list(ex.map(assess, jobs))
    Path("results").mkdir(exist_ok=True)
    with open("results/settings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, table[0].keys())
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(*r.values(), sep="\t")
