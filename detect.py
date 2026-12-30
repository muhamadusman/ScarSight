"""Find laser marks in one or more fundus photos (needs results/model.pkl, written by run_all.py).

    python detect.py photo.jpg -o marks/
"""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

from run_all import ACCEPT, score
from scarsight import overlay, process

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("marks"))
    ap.add_argument("--model", type=Path, default=Path("results/model.pkl"))
    a = ap.parse_args()
    saved = pickle.loads(a.model.read_bytes())
    a.out.mkdir(parents=True, exist_ok=True)
    for photo in a.photos:
        img, _, _, labels, feats = process(photo, saved["config"])
        keep = saved["model"].predict_proba(feats)[:, 1] >= ACCEPT if len(feats) else np.zeros(0, bool)
        s = score(saved["model"], [feats])[0] if len(feats) else 0.0
        cv2.imwrite(str(a.out / f"{photo.stem}_marks.png"), overlay(img, labels, keep))
        print(f"{photo}: {'laser marks' if s >= saved['threshold'] else 'no laser marks'} "
              f"(score {s:.2f}, threshold {saved['threshold']:.2f}, {keep.sum()} regions drawn)")
