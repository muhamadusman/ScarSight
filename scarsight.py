"""Laser mark segmentation in colour fundus photographs.

Background separation -> contrast enhancement -> candidate regions -> nine colour,
texture and shape features per region -> region classification -> image decision.
"""
from dataclasses import dataclass

import cv2
import numpy as np

FEATURES = ["mean_red", "mean_green", "mean_blue", "energy", "entropy",
            "aspect_ratio", "area", "compactness", "perimeter"]


@dataclass
class Config:
    diameter: int = 900        # the field of view is resized to this width in pixels
    rim: float = 0.03          # width of the border strip that is ignored, as a share of the diameter
    background: float = 0.045  # sigma of the background estimate, as a share of the diameter
    channel: str = "pallor"    # "green", "pallor" or "both" (the larger of the two)
    scales: tuple = (4.0, 6.0, 9.0, 13.0)  # sigma of the blob filters in pixels
    seed: float = 0.45         # a candidate must reach this response somewhere
    grow: float = 0.25         # and extends down to this response
    min_area: int = 40
    max_area: int = 3500


def separate_background(img, cfg=Config()):
    """Crop to the field of view, resize to a fixed diameter, return image and mask."""
    red = cv2.GaussianBlur(img[:, :, 2], (0, 0), max(1, img.shape[1] / 400))
    level = max(12, 0.25 * np.median(red[red > 20])) if (red > 20).any() else 12
    n, lab, stats, _ = cv2.connectedComponentsWithStats((red > level).astype(np.uint8))
    if n < 2:
        raise ValueError("no field of view found")
    x, y, w, h, _ = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    s = cfg.diameter / w
    size = (cfg.diameter, max(1, round(h * s)))
    out = cv2.resize(img[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize((lab[y:y + h, x:x + w] == k).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = cv2.drawContours(np.zeros_like(mask), [max(contours, key=cv2.contourArea)], -1, 1, -1)
    # opening removes the small notch that Topcon and Kowa cameras leave on the rim
    # (done at a quarter of the size, the outline does not need more)
    q = 4
    r = round(0.06 * cfg.diameter / q)
    small = cv2.resize(mask, (size[0] // q, size[1] // q), interpolation=cv2.INTER_AREA)
    small = cv2.morphologyEx(cv2.copyMakeBorder(small, r, r, r, r, cv2.BORDER_CONSTANT), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))[r:-r, r:-r]
    opened = cv2.resize(small.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5
    return out, mask * opened.astype(np.uint8)


def masked_blur(x, mask, sigma):
    return cv2.GaussianBlur(x * mask, (0, 0), sigma) / (cv2.GaussianBlur(mask, (0, 0), sigma) + 1e-6)


def wide_blur(x, mask, sigma, q=4):
    """masked_blur for large sigma, computed at a quarter of the size."""
    size = (x.shape[1] // q, x.shape[0] // q)
    small = [cv2.resize(v, size, interpolation=cv2.INTER_AREA) for v in (x * mask, mask)]
    a, b = (cv2.GaussianBlur(v, (0, 0), sigma / q) for v in small)
    return cv2.resize(a / (b + 1e-6), x.shape[::-1], interpolation=cv2.INTER_LINEAR)


def blob_response(x, m, cfg):
    """Flatten a channel (local mean and contrast), then keep bright round spots."""
    sigma = cfg.background * cfg.diameter
    mean = wide_blur(x, m, sigma)
    std = np.sqrt(np.maximum(wide_blur((x - mean) ** 2, m, sigma), 0))
    flat = (x - mean) / (std + 0.5 * np.median(std[m > 0]) + 1e-3) * m
    response = np.zeros_like(flat)
    for s in cfg.scales:
        response = np.maximum(response, masked_blur(flat, m, s) - masked_blur(flat, m, 1.6 * s))
    return response


def enhance(img, mask, cfg=Config()):
    """Blob response in [0, 1].

    green:  bright spots on the green channel.
    pallor: spots that are grey next to the orange retina, log(G) + log(B) - 2 log(R).
            Laser scars lose the red of the choroid, also when they are not bright.
    """
    m = mask.astype(np.float32)
    x = img.astype(np.float32)
    response = np.zeros(mask.shape, np.float32)
    if cfg.channel in ("green", "both"):
        response = blob_response(x[:, :, 1], m, cfg)
    if cfg.channel in ("pallor", "both"):
        b, g, r = cv2.split(np.log(cv2.GaussianBlur(x, (0, 0), 1.5) + 8))
        response = np.maximum(response, blob_response(g + b - 2 * r, m, cfg))
    pad = int(cfg.rim * cfg.diameter)
    # distance to the border instead of an erosion with a large kernel
    dist = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
    core = (dist[1:-1, 1:-1] > pad).astype(np.float32)
    return np.clip(response, 0, 1) * core


def candidates(response, cfg=Config()):
    """Hysteresis threshold, then hole filling and an area limit. Returns a label map."""
    low = (response > cfg.grow).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(low, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    labels, k = np.zeros(low.shape, np.int32), 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [c], -1, 1, -1, offset=(-x, -y))
        if not cfg.min_area <= region.sum() <= cfg.max_area:
            continue
        if response[y:y + h, x:x + w][region > 0].max() < cfg.seed:
            continue
        k += 1
        labels[y:y + h, x:x + w][region > 0] = k
    return labels


def region_features(img, labels):
    """The nine features F1 to F9, one row per candidate region."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys_all, xs_all = np.nonzero(labels)
    order = np.argsort(labels[ys_all, xs_all], kind="stable")
    ys_all, xs_all = ys_all[order], xs_all[order]
    cuts = np.searchsorted(labels[ys_all, xs_all], np.arange(1, labels.max() + 2))
    rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        ys, xs = ys_all[a:b], xs_all[a:b]
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        blue, green, red = img[ys, xs].astype(np.float64).mean(0)
        v = gray[ys, xs].astype(np.float64) / 255
        p = np.bincount(gray[y0:y1, x0:x1].ravel(), minlength=256) / ((y1 - y0) * (x1 - x0))
        p = p[p > 0]
        region = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
        region[ys - y0 + 1, xs - x0 + 1] = 1
        contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        perimeter = cv2.arcLength(contour, True)
        cov = np.cov(np.vstack([xs, ys]).astype(np.float64)) + np.eye(2) / 12
        minor, major = np.sqrt(np.linalg.eigvalsh(cov))
        area = float(len(ys))
        rows.append([red, green, blue, (v ** 2).sum(), -(p * np.log2(p)).sum(), minor / major, area,
                     4 * np.pi * area / max(perimeter, 1) ** 2, perimeter])
    return np.array(rows, dtype=np.float32).reshape(-1, len(FEATURES))


def process(source, cfg=Config()):
    """All steps before classification, for a file name or a BGR image."""
    img = source if isinstance(source, np.ndarray) else cv2.imread(str(source), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(source)
    img, mask = separate_background(img, cfg)
    response = enhance(img, mask, cfg)
    labels = candidates(response, cfg)
    return img, mask, response, labels, region_features(img, labels)


def overlay(img, labels, keep, color=(0, 255, 0)):
    """Paint the accepted regions on the photograph."""
    out = img.copy()
    out[np.isin(labels, np.flatnonzero(keep) + 1)] = color
    return out
