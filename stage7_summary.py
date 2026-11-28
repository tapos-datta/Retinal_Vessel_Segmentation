"""Stage 7 summary: independent external test on RAV and Fundus-AVSeg (rule in PROTOCOL.md, fixed 2026-11-26).

Reads runs/<variant>/all/all/seed<k>/external_<DS>/per_image.csv for the five frozen models, applies the
pre-registered rule and writes results/stage7/summary.md plus by-group tables. Changes nothing it reads.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
VARIANTS = ["rgb", "hybrid", "clahe", "enh3", "hybrid_weber"]
SEEDS = [1, 2, 3]
DATASETS = {"RAV": "external_RAV", "AVSEG": "external_AVSEG"}
OUT = ROOT / "results" / "stage7"


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load(ds_dir):
    """dice[variant] -> array (n_images, n_seeds), ids in a fixed order."""
    dice, ids = {}, None
    for v in VARIANTS:
        cols = []
        for s in SEEDS:
            rows = read_csv(ROOT / "runs" / v / "all" / "all" / f"seed{s}" / ds_dir / "per_image.csv")
            d = {r["id"]: float(r["dice"]) for r in rows}
            ids = ids or sorted(d)
            assert sorted(d) == ids, f"{v} seed{s} {ds_dir}: image set differs"
            cols.append([d[i] for i in ids])
        dice[v] = np.array(cols).T
    return ids, dice


def rule_q1(d):
    if all(x >= 0.005 for x in d):
        return "replicated"
    if all(abs(x) < 0.005 for x in d):
        return "no difference"
    if any(x <= -0.005 for x in d):
        return "worse"
    return "mixed"


def rule_q2(d):
    if all(x >= 0 for x in d):
        return "FIVES loss was mostly the labelling convention"
    if all(x <= -0.01 for x in d):
        return "the weakness is in the images"
    return "mixed"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Stage 7: independent external test (RAV, Fundus-AVSeg)", "",
             "Frozen `all` models, seeds 1-3, 8-fold TTA, threshold 0.5, FOV-masked Dice at original resolution.",
             "Seed mean = mean over seeds of the per-seed image-mean Dice.", ""]
    data, means = {}, {}
    for ds, ddir in DATASETS.items():
        ids, dice = load(ddir)
        meta = {r["id"]: r for r in read_csv(ROOT / "data" / ddir / "metadata.csv")}
        data[ds] = (ids, dice, meta)
        means[ds] = {v: dice[v].mean(0) for v in VARIANTS}  # per-seed means

    lines += ["## Mean Dice (3 seeds)", "",
              "| Model | RAV | sd seeds | − rgb | Wilcoxon p | AVSEG | sd seeds | − rgb | Wilcoxon p |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    diff = {}
    for v in VARIANTS:
        row = [f"`{v}`"]
        for ds in DATASETS:
            _, dice, _ = data[ds]
            m = means[ds][v]
            dv = m.mean() - means[ds]["rgb"].mean()
            diff[(v, ds)] = dv
            if v == "rgb":
                row += [f"{m.mean():.4f}", f"{m.std(ddof=1):.4f}", "", ""]
            else:
                a, b = dice[v].mean(1), dice["rgb"].mean(1)
                p = wilcoxon(a, b).pvalue
                row += [f"{m.mean():.4f}", f"{m.std(ddof=1):.4f}", f"{dv:+.4f}", f"{p:.2g}"]
        lines.append("| " + " | ".join(row) + " |")

    q1 = [diff[("hybrid_weber", ds)] for ds in DATASETS]
    q2 = [diff[("hybrid", ds)] for ds in DATASETS]
    lines += ["", "## Decision (pre-registered rule)", "",
              f"- Q1 `hybrid_weber` − `rgb`: RAV {q1[0]:+.4f}, AVSEG {q1[1]:+.4f} → **{rule_q1(q1)}**",
              f"- Q2 `hybrid` − `rgb`: RAV {q2[0]:+.4f}, AVSEG {q2[1]:+.4f} → **{rule_q2(q2)}**",
              "", "Caveat: RAV labels were made by correcting the output of a model trained on public datasets, "
              "so they may lean towards public-dataset conventions.", ""]

    # secondary breakdowns (reported, not deciding)
    for ds, key in [("AVSEG", "condition"), ("AVSEG", "quality"), ("RAV", "device")]:
        ids, dice, meta = data[ds]
        groups = {}
        for k, i in enumerate(ids):
            groups.setdefault(meta[i][key] or "unknown", []).append(k)
        lines += [f"## {ds} by {key} (image mean over seeds)", "",
                  "| Group | n | " + " | ".join(f"`{v}`" for v in VARIANTS) + " | hw − rgb | hybrid − rgb |",
                  "| --- | --- | " + " | ".join("---" for _ in VARIANTS) + " | --- | --- |"]
        rows = []
        for g, ks in sorted(groups.items(), key=lambda x: -len(x[1])):
            m = {v: dice[v][ks].mean() for v in VARIANTS}
            rows.append([g, len(ks)] + [m[v] for v in VARIANTS])
            lines.append(f"| {g} | {len(ks)} | " + " | ".join(f"{m[v]:.4f}" for v in VARIANTS)
                         + f" | {m['hybrid_weber'] - m['rgb']:+.4f} | {m['hybrid'] - m['rgb']:+.4f} |")
        lines.append("")
        with open(OUT / f"{ds}_by_{key}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "n"] + VARIANTS)
            w.writerows(rows)

    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
