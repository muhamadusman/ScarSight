"""Find laser marks in one or more fundus photos (needs results/model.pkl, written by run_all.py).

    python detect.py photo.jpg -o marks/
"""
import argparse
import pickle
from pathlib import Path

import cv2

from classify import ACCEPT
from scarsight import overlay, process

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("marks"))
    ap.add_argument("--model", type=Path, default=Path("results/model.pkl"))
    ap.add_argument("--accept", type=float, default=ACCEPT,
                    help="strictness from 0 to 1; lower outlines more marks (default %(default)s)")
    ap.add_argument("--always", action="store_true", help="also outline marks when the photo is judged untreated")
    a = ap.parse_args()
    saved = pickle.loads(a.model.read_bytes())
    a.out.mkdir(parents=True, exist_ok=True)
    for photo in a.photos:
        img, _, _, (_, feats), (labels, fine) = process(photo, saved["config"])
        s = saved["model"].score([feats])[0]
        keep = (saved["outliner"].proba(fine) >= a.accept) & (s >= saved["threshold"] or a.always)
        cv2.imwrite(str(a.out / f"{photo.stem}_marks.png"), overlay(img, labels, keep))
        print(f"{photo}: {'laser marks' if s >= saved['threshold'] else 'no laser marks'} "
              f"(score {s:.2f}, threshold {saved['threshold']:.2f}, {keep.sum()} regions drawn)")
