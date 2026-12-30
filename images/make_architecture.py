"""Draw the pipeline figure from real intermediate results (needs results/model.pkl).

    python images/make_architecture.py data/rfmid/test/408.png
"""
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classify import ACCEPT, TOP  # noqa: E402
from scarsight import find_disc, find_vessels, overlay, process  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
W, H = 15.2, 11.75           # figure size in inches; all positions below are in inches
S = 2.75                     # side of an image panel
RED = "#d62728"

saved = pickle.loads(Path("results/model.pkl").read_bytes())
cfg, t = saved["config"], saved["threshold"]
img, mask, response, (lab1, f1), (lab2, f2) = process(sys.argv[1], cfg)
vessels = find_vessels(img, mask, cfg)
disc = find_disc(img, mask, vessels, cfg)
p1, p2 = saved["model"].proba(f1), saved["outliner"].proba(f2)
score = saved["model"].score([f1])[0]
assert score >= t, "pick a photo that is judged to be treated"
photo = img.copy()
photo[mask == 0] = 0

fig = plt.figure(figsize=(W, H), facecolor="white")
bg = fig.add_axes([0, 0, 1, 1])
bg.set(xlim=(0, W), ylim=(0, H))
bg.axis("off")


def panel(x, y, im, caption, w=S, h=S, **kw):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.imshow(im, aspect="auto", **kw)
    ax.set(xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    label(x + w / 2, y, caption)
    return ax


def label(x, y, caption):
    bg.text(x, y - 0.1, caption, ha="center", va="top", fontsize=15, linespacing=1.15)


def arrow(points, dashed=False):
    style = dict(color="black", lw=1.4, ls=(0, (5, 3)) if dashed else "-")
    if len(points) > 2:
        bg.plot(*zip(*points[:-1]), solid_joinstyle="miter", **style)
    bg.annotate("", points[-1], points[-2], arrowprops=dict(
        arrowstyle="->,head_length=0.5,head_width=0.28", shrinkA=0, shrinkB=0, **style))


rgb = photo[:, :, ::-1]
X = [0.35, 4.22, 8.09, 11.96]
R1, R2, R3 = 8.8, 4.55, 0.8

# row 1: preprocessing, shared by both passes
panel(X[0], R1, rgb, "(a) Photo, field of view\nresized to 900 px")
panel(X[1], R1, mask, "(b) Background mask", cmap="gray")
normal = (rgb * 0.45).astype(np.uint8)
normal[vessels > 0] = (90, 170, 255)
ax = panel(X[2], R1, normal, "(c) Blood vessels and optic disc,\nremoved from the search")
ax.add_patch(plt.Circle(disc, cfg.disc_radius * cfg.diameter, fill=False, color="#ffd400", lw=2))
panel(X[3], R1, response, "(d) Enhanced contrast of\n" + r"$\log G+\log B-2\,\log R$", cmap="gray", vmin=0, vmax=0.7)
mid = R1 + S / 2
for a, b in zip(X[:-1], X[1:]):
    arrow([(a + S + 0.2, mid), (b - 0.2, mid)])

# row 2: strict pass, decides on the photo
panel(X[0], R2, lab1 > 0, f"(e) Strict threshold {cfg.seed:.2f},\n{len(f1)} candidates", cmap="gray")
turn = 7.75
arrow([(X[3] + S / 2, R1 - 0.68), (X[3] + S / 2, turn), (X[0] + S / 2, turn), (X[0] + S / 2, R2 + S + 0.06)])

k = int(np.argmax(p1 * (f1[:, 6] > np.median(f1[:, 6]))))
ys, xs = np.where(lab1 == k + 1)
c, half = (int(xs.mean()), int(ys.mean())), 42
x0, y0 = np.clip(c[0] - half, 0, img.shape[1] - 2 * half), np.clip(c[1] - half, 0, img.shape[0] - 2 * half)
patch = rgb[y0:y0 + 2 * half, x0:x0 + 2 * half]
region = (lab1 == k + 1)[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.uint8)
z = 1.45
zx, zy = X[1] - 0.1, R2 + (S - z) / 2
ax = panel(zx, zy, patch, "", w=z, h=z)
ax.contour(region, [0.5], colors=[RED], linewidths=1.8)
for s in ax.spines.values():
    s.set(visible=True, color=RED, lw=1.2)
e = fig.axes[-2]
sx, sy = S / img.shape[1], S / img.shape[0]
bx, by = X[0] + x0 * sx, R2 + S - (y0 + 2 * half) * sy
bg.set_zorder(5)
bg.patch.set_alpha(0)
bg.add_patch(plt.Rectangle((bx, by), 2 * half * sx, 2 * half * sy, fill=False, color=RED, lw=1.2))
bg.plot([bx + 2 * half * sx, zx], [by + 2 * half * sy, zy + z], color=RED, lw=1)
bg.plot([bx + 2 * half * sx, zx], [by, zy], color=RED, lw=1)
names = ["Mean red", "Mean green", "Mean blue", "Energy", "Entropy", "Aspect ratio", "Area", "Compactness", "Perimeter"]
fmt = ["{:.0f}", "{:.0f}", "{:.0f}", "{:.1f}", "{:.2f}", "{:.2f}", "{:.0f}", "{:.2f}", "{:.0f}"]
tx, tw, step = zx + z + 0.17, 1.85, S / 9
for y in (R2 + S, R2):
    bg.plot([tx, tx + tw], [y, y], color="black", lw=1.2)
for i, (n, f) in enumerate(zip(names, fmt)):
    y = R2 + S - (i + 0.5) * step
    bg.text(tx + 0.05, y, n, fontsize=13, va="center")
    bg.text(tx + tw - 0.05, y, f.format(f1[k, i]), fontsize=13, va="center", ha="right")
    if i in (2, 4):
        bg.plot([tx, tx + tw], [y - step / 2] * 2, color="black", lw=0.6)
label((zx + tx + tw) / 2, R2, "(f) Nine color, texture and\nshape features per region")

gx, gw = X[2] + 0.62, S - 0.62
ax = fig.add_axes([gx / W, (R2 + 0.42) / H, gw / W, (S - 0.42) / H])
order = np.sort(p1)[::-1]
ax.bar(np.arange(1, len(order) + 1), order, width=0.75, color=["#333333"] * min(TOP, len(order)) + ["#bbbbbb"] * max(0, len(order) - TOP))
ax.axhline(ACCEPT, color="black", lw=1, ls=":")
ax.set(ylim=(0, 1.05), yticks=[0, 0.5, 1], xticks=[1, TOP] + ([len(order)] if len(order) > TOP + 2 else []))
ax.set_xlabel("Region, ranked", fontsize=13, labelpad=1)
ax.set_ylabel("SVM output", fontsize=13, labelpad=2)
ax.tick_params(labelsize=12)
ax.spines[["top", "right"]].set_visible(False)
label(X[2] + S / 2 + 0.1, R2, "(g) SVM with RBF kernel;\nthe ten highest are averaged")

dx, dy, dw, dh = X[3] + S / 2, R2 + S / 2, 1.38, 0.98
bg.add_patch(plt.Polygon([(dx - dw, dy), (dx, dy + dh), (dx + dw, dy), (dx, dy - dh)], fill=False, lw=1.4))
bg.text(dx, dy, f"Photo score\n{score:.2f} $\\geq$ {t:.2f}?", ha="center", va="center", fontsize=15)
bg.text(dx, dy + dh + 0.12, "(h) Decision for the photo", ha="center", va="bottom", fontsize=15)

y2 = R2 + S / 2
arrow([(tx + tw + 0.12, y2), (X[2] - 0.02, y2)])
arrow([(X[2] + S + 0.12, y2), (dx - dw - 0.06, y2)])

# row 3: sensitive pass, draws the marks
panel(X[0], R3, lab2 > 0, f"(i) Sensitive threshold {cfg.outline_seed:.2f},\n{len(f2)} candidates", cmap="gray")
arrow([(X[0] + S / 2, turn), (0.14, turn), (0.14, R3 + S / 2), (X[0] - 0.04, R3 + S / 2)])
y3 = R3 + S / 2
bw, bh, bx = 2.6, 1.15, X[1] + 0.08
bg.add_patch(plt.Rectangle((bx, y3 - bh / 2), bw, bh, fill=False, lw=1.4))
bg.text(bx + bw / 2, y3, "Same nine features,\nsecond SVM", ha="center", va="center", fontsize=15)
label(bx + bw / 2, y3 - bh / 2, "(j) Region kept if its\n" + f"SVM output is at least {ACCEPT}")
keep = p2 >= ACCEPT
panel(X[2], R3, overlay(photo, lab2, keep)[:, :, ::-1], f"(k) Laser marks,\n{keep.sum()} regions outlined")
arrow([(X[0] + S + 0.2, y3), (bx - 0.08, y3)])
arrow([(bx + bw + 0.12, y3), (X[2] - 0.12, y3)])
arrow([(dx, dy - dh - 0.05), (dx, y3), (X[2] + S + 0.12, y3)], dashed=True)
bg.text(dx + 0.12, dy - dh - 0.45, "yes", fontsize=14, style="italic", va="center", ha="left")
bg.text((X[2] + S + dx + dw) / 2 + 0.1, y3 - 0.2, "If no, the photo is judged\nuntreated and nothing is drawn.", fontsize=14, va="top", ha="center")

out = Path(__file__).resolve().parent / "scarsight_architecture"
fig.savefig(out.with_suffix(".png"), dpi=170)
fig.savefig(out.with_suffix(".pdf"), dpi=300)
