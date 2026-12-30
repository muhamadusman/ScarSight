"""Laser mark segmentation in colour fundus photographs.

Background separation -> contrast enhancement -> candidate regions, without the optic disc
and vessels -> nine colour, texture and shape features per region (classified in classify.py).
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
    channel: str = "pallor"    # "gray" (as in the paper), "green" or "pallor"
    scales: tuple = (4.0, 6.0, 9.0, 13.0, 19.0)  # sigma of the blob filters in pixels
    seed: float = 0.45         # a candidate must reach this response somewhere
    grow: float = 0.25         # and extends down to this response
    min_area: int = 40
    max_area: int = 9000
    # second, more sensitive pass: draws the marks once the photo is judged to be treated
    outline_seed: float = 0.35
    outline_grow: float = 0.20
    outline_min_area: int = 80
    disc_radius: float = 0.09  # candidates this close to the optic disc are dropped, share of the diameter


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


def enhance(img, mask, vessels, cfg=Config()):
    """Blob response in [0, 1]. Vessels are left out of all averages, so that the
    retina between two dark vessels does not look like a bright spot.

    gray:   bright spots on the grey image, as in the paper.
    green:  bright spots on the green channel.
    pallor: spots that are grey next to the orange retina, log(G) + log(B) - 2 log(R).
            Laser scars lose the red of the choroid, also when they are not bright.
    """
    m = (mask * (cv2.dilate(vessels, np.ones((5, 5), np.uint8)) == 0)).astype(np.float32)
    if cfg.channel == "pallor":
        b, g, r = cv2.split(np.log(cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5) + 8))
        x = g + b - 2 * r
    elif cfg.channel == "green":
        x = img[:, :, 1].astype(np.float32)
    elif cfg.channel == "gray":
        x = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        raise ValueError(f"unknown channel {cfg.channel}")
    response = blob_response(x, m, cfg)
    pad = int(cfg.rim * cfg.diameter)
    # distance to the border instead of an erosion with a large kernel
    dist = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
    core = (dist[1:-1, 1:-1] > pad).astype(np.float32)
    return np.clip(response, 0, 1) * core


def find_vessels(img, mask, cfg=Config()):
    """Dark, thin structures on the green channel, by a bottom-hat filter."""
    green = cv2.GaussianBlur(img[:, :, 1], (0, 0), 1.5)
    k = round(0.022 * cfg.diameter) | 1
    hat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    hat = hat.astype(np.float32) * (cv2.erode(mask, np.ones((2 * k + 1,) * 2, np.uint8), borderValue=0) > 0)
    inside = hat[mask > 0]
    vessels = (hat > max(4.0, inside.mean() + 1.5 * inside.std())).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(vessels)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = length > 0.08 * cfg.diameter
    keep[0] = False
    return keep[lab].astype(np.uint8)


def find_disc(img, mask, vessels, cfg=Config()):
    """Centre (x, y) of the optic disc: a bright spot of disc size where vessels meet."""
    m = mask.astype(np.float32)
    x = img[:, :, 1].astype(np.float32) + 0.5 * img[:, :, 2]
    r = 0.075 * cfg.diameter
    bright = wide_blur(x, m, 0.5 * r) - wide_blur(x, m, 2.0 * r)
    density = wide_blur(vessels.astype(np.float32), m, 0.8 * r)
    inside = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT),
                                   cv2.DIST_L2, 5)[1:-1, 1:-1] > 0.5 * r
    bright = np.clip(bright, 0, None) / (bright[inside].max() + 1e-6)
    density = density / (density[inside].max() + 1e-6)
    y, x = np.unravel_index(np.argmax(bright * (0.2 + density) * inside), mask.shape)
    return int(x), int(y)


def candidates(response, vessels, disc, cfg=Config(), outline=False):
    """Hysteresis threshold, removal of vessels and optic disc, area limit. Returns a label map."""
    seed, grow, min_area = ((cfg.outline_seed, cfg.outline_grow, cfg.outline_min_area) if outline
                            else (cfg.seed, cfg.grow, cfg.min_area))
    low = (response > grow).astype(np.uint8)
    low[vessels > 0] = 0
    cv2.circle(low, disc, round(cfg.disc_radius * cfg.diameter), 0, -1)
    low = cv2.morphologyEx(low, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(low, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    labels, k = np.zeros(low.shape, np.int32), 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [c], -1, 1, -1, offset=(-x, -y))
        if not min_area <= region.sum() <= cfg.max_area:
            continue
        if response[y:y + h, x:x + w][region > 0].max() < seed:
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
    """All steps before classification, for a file name or a BGR image.

    Returns the image, its mask, the blob response, and (labels, features) of the strict
    pass, which decides on the photo, and of the sensitive pass, which draws the marks.
    """
    img = source if isinstance(source, np.ndarray) else cv2.imread(str(source), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(source)
    img, mask = separate_background(img, cfg)
    vessels = find_vessels(img, mask, cfg)
    response = enhance(img, mask, vessels, cfg)
    disc = find_disc(img, mask, vessels, cfg)
    passes = [candidates(response, vessels, disc, cfg, outline) for outline in (False, True)]
    strict, sensitive = [(labels, region_features(img, labels)) for labels in passes]
    return img, mask, response, strict, sensitive


def overlay(img, labels, keep, color=(0, 255, 0)):
    """Outline the accepted regions on the photograph."""
    marks = np.isin(labels, np.flatnonzero(keep) + 1).astype(np.uint8)
    contours, _ = cv2.findContours(marks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(img.copy(), contours, -1, color, 3)
