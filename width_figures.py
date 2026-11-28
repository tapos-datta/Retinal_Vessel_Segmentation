"""Figures for the width tests W0 and W1, drawn from the stored results.

    python width_figures.py

Reads results/width_w0/per_image.csv, results/width_w1/per_image.csv and results/width_w1/summary.md (for the
calibrated `rgb` baseline, which depends on the 50 random draws and is computed by width_w1_test.py).
Writes figures/report/width_w0.png and width_w1.png, each with a caption .md, and copies them to report/figures/
if that folder exists.
"""
import csv
import re
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "report"
REPORT_FIGS = ROOT / "report" / "figures"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.dpi": 220, "savefig.bbox": "tight",
})
# the report's variant colours (report/make_figures.py)
C = {"rgb": "#7f7f7f", "clahe": "#2ca58d", "hybrid": "#1f5fbf", "enh3": "#e8871e", "hybrid_weber": "#8e44ad"}
ORDER = ["rgb", "clahe", "hybrid", "enh3", "hybrid_weber"]
KS = [-2, -1, 0, 1, 2, 3, 4]
GRID = [1.5, 2, 2.5, 3, 4, 5, 6, 7, 8]
GRID_TAGS = ["1.5", "2", "2.5", "3", "4", "5", "6", "7", "8"]
NAMES = {"fives": "FIVES", "rav": "RAV", "avseg": "Fundus-AVSeg"}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def group(r):
    return r["dataset"] if r["source"] == "lodo" else NAMES[r["source"]]


def seed_mean(rows, col):
    """Mean over seeds of the per-seed image mean (the convention of every summary)."""
    by = defaultdict(list)
    for r in rows:
        v = r.get(col, "")
        if v not in ("", "nan"):
            by[r["seed"]].append(float(v))
    return float(np.mean([np.mean(v) for v in by.values()]))


def save(fig, name, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    (OUT / f"{name}_caption.md").write_text(caption.strip() + "\n")
    if REPORT_FIGS.is_dir():
        shutil.copy(OUT / f"{name}.png", REPORT_FIGS / f"fig_{name}.png")
    print("wrote", OUT / f"{name}.png")


def w0():
    rows = read(ROOT / "results" / "width_w0" / "per_image.csv")
    panels = ["FIVES", "CHASE_DB1", "STARE", "DRIVE", "HRF", "RAV", "Fundus-AVSeg"]
    data = defaultdict(list)
    for r in rows:
        data[(group(r), r["variant"])].append(r)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, ds in zip(axes, panels):
        for v in ORDER:
            rs = data[(ds, v)]
            base = seed_mean(rs, "dice_k+0")
            ys = [seed_mean(rs, f"dice_k{k:+d}") - base for k in KS]
            ax.plot(KS, ys, color=C[v], lw=2, marker="o", ms=4, label=v)
        ax.axhline(0, color="#bbbbbb", lw=1, zorder=0)
        ax.axvline(0, color="#e5e5e5", lw=1, zorder=0)
        n = len({r["id"] for r in data[(ds, "rgb")]})
        ax.set_title(f"{ds} ({n})")
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    axes[-1].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, frameon=False, loc="center", title="variant")
    axes[3].tick_params(axis="x", labelbottom=True)
    axes[3].set_xlabel("k: erode (−) or dilate (+) by k px")
    for ax in axes[4:7]:
        ax.set_xlabel("k: erode (−) or dilate (+) by k px")
    axes[0].set_ylabel("Dice change vs k = 0")
    axes[4].set_ylabel("Dice change vs k = 0")
    axes[0].set_ylim(-0.25, 0.06)
    caption = """
Width test W0: how much Dice stroke width alone moves. Each frozen model's binary prediction is eroded (k < 0) or
dilated (k > 0) by a disc of radius |k| pixels at original resolution; the curve is the 3-seed mean Dice change
against the unchanged prediction (no TTA, threshold 0.5). FIVES gains +0.032 to +0.045 by thickening 1-2 px and
CHASE_DB1 +0.022 to +0.032 by thinning 1 px; DRIVE, HRF, RAV and Fundus-AVSeg peak at k = 0. Number of images in
brackets. Source: results/width_w0/per_image.csv.
"""
    save(fig, "width_w0", caption)


def w1_baselines():
    """Per dataset: (rgb k = 0, rgb post-hoc on 5 images) from the W1 summary table."""
    out = {}
    for line in (ROOT / "results" / "width_w1" / "summary.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 3 and re.fullmatch(r"0\.\d{4}", cells[1] or "") and re.fullmatch(r"0\.\d{4}", cells[2] or ""):
            out[cells[0]] = (float(cells[1]), float(cells[2]))
    return out


def w1():
    rows = read(ROOT / "results" / "width_w1" / "per_image.csv")
    base = w1_baselines()
    panels = [("CHASE_DB1", "CHASE_DB1"), ("DRIVE", "DRIVE"), ("HRF", "HRF"), ("STARE", "STARE"), ("FIVES", "FIVES")]
    data = defaultdict(list)
    for r in rows:
        data[group(r)].append(r)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), sharey=True)
    for ax, (ds, key) in zip(axes, panels):
        rs = data[ds]
        ys = [seed_mean(rs, f"d{t}_0") for t in GRID_TAGS]
        label_w = float(np.median([float(r["label_w"]) for r in rs if r["label_w"] not in ("", "nan")]))
        k0, post = base[key]
        ax.plot(GRID, ys, color=C["rgb"], lw=2, marker="o", ms=5, label="rgb_wcond at w")
        ax.axhline(post, color="#222222", lw=1.4, ls="--", label="rgb, post-hoc k (5 images)")
        ax.axhline(k0, color="#999999", lw=1.2, ls=":", label="rgb, k = 0")
        ax.axvline(label_w, color="#c0392b", lw=1.4, label="median label w")
        best = int(np.argmax(ys))
        off = {"DRIVE": (10, -14), "FIVES": (-14, 7)}.get(ds, (0, 6))
        ax.annotate(f"{ys[best]:.3f}", (GRID[best], ys[best]), textcoords="offset points", xytext=off,
                    ha="center", fontsize=8,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.88))
        ax.set_xscale("log")
        ax.set_xticks(GRID); ax.set_xticklabels(GRID_TAGS); ax.minorticks_off()
        ax.set_title(ds)
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    axes[0].set_ylabel("Dice (3-seed mean)")
    fig.supxlabel("requested width w (relative to the FOV diameter, ×10⁻³)", y=-0.04)
    axes[0].set_ylim(0.55, 0.83)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    caption = """
Width test W1: a width-conditioned model (rgb_wcond) predicted at nine requested widths w on the LODO held-out
datasets and FIVES (3-seed means, no TTA). The conditioning works inside an image (a larger w gives thicker vessels),
but the w that gives the best Dice is far from the labels' measured width (red line) on CHASE_DB1 and HRF, and even
the best w stays at or below plain rgb with a post-hoc dilation or erosion chosen on 5 images (dashed). The
pre-registered decision is fail. Source: results/width_w1/per_image.csv and summary.md.
"""
    save(fig, "width_w1", caption)


if __name__ == "__main__":
    w0()
    w1()
