"""Width test W1: can the width-conditioned model (`rgb_wcond`) beat post-hoc width calibration? Rule in PROTOCOL.md.

Each trained `rgb_wcond` model predicts every test image (no TTA, threshold 0.5) at 9 fixed widths w (x1000 of the
FOV diameter) and at the median label width of its own training images. For each prediction we keep Dice with the
prediction eroded, unchanged and dilated by one pixel (k = -1, 0, +1), centreline recall, and on the LODO images
the mean predicted vessel width (for precondition P).

The analysis repeats W0's 5-image calibration draws (50 per seed, random seed 0) for both sides of the comparison:
`rgb` with post-hoc k chosen on the 5 images (from results/width_w0/per_image.csv), and `rgb_wcond` with w measured
from the same 5 labels (median, snapped to the grid). `rgb` centreline recall comes from results/label_style.

Usage (safe to stop and restart; finished images are kept):
    python width_w1_test.py
    python width_w1_test.py --runs runs_smoke --limit 2 --out results/w1_check      # quick check
    python width_w1_test.py --summary-only
Writes results/width_w1/per_image.csv, pool_widths.csv and summary.md.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from skimage.morphology import skeletonize

from u2nete.data import iter_samples, load_metadata
from u2nete.infer import predict_sample
from u2nete.io import read_binary
from u2nete.model import build_model
from u2nete.utils import ROOT, configure_backend, get_device, load_json
from u2nete.width import relative_width

VARIANT = "rgb_wcond"
GRID = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
TAGS = [f"{w:g}" for w in GRID] + ["tm"]          # "tm" = median label width of the model's training images
EXTERNAL = {"fives": "data/external_FIVES", "rav": "data/external_RAV", "avseg": "data/external_AVSEG"}
KS = (-1, 0, 1)
N_CAL, N_DRAWS = 5, 50
W0_KS = [-2, -1, 0, 1, 2, 3, 4]


def cols(tag):
    return [f"d{tag}_m1", f"d{tag}_0", f"d{tag}_p1", f"cl{tag}", f"pw{tag}"]


FIELDS = ["source", "fold", "seed", "id", "dataset", "condition", "label_w", "w_tm"] + [c for t in TAGS for c in cols(t)]


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def measure(pred, gt_f, fov_f, skel_gt, want_width):
    """Dice at k = -1, 0, +1, centreline recall, and (optionally) mean predicted diameter."""
    p = pred.astype(np.uint8)
    out = []
    for k in KS:
        q = p if k == 0 else (cv2.dilate(p, disc(1)) if k > 0 else cv2.erode(p, disc(1)))
        q = q.astype(bool) & fov_f
        out.append(2.0 * (q & gt_f).sum() / max(q.sum() + gt_f.sum(), 1))
    pm = p.astype(bool) & fov_f
    out.append(float((skel_gt & pm).sum() / max(skel_gt.sum(), 1)))
    if want_width:
        sk = skeletonize(pm)
        out.append(float((2.0 * distance_transform_edt(pm) - 1.0)[sk].mean()) if sk.any() else float("nan"))
    else:
        out.append(float("nan"))
    return out


def pool_widths(path, pool):
    """Relative label width (x1000) of every pool image, cached."""
    if path.exists():
        with open(path) as f:
            return {r["id"]: float(r["width_rel"]) for r in csv.DictReader(f)}
    meta = load_metadata(pool)
    out = {}
    for i in sorted(meta):
        gt, fov = read_binary(pool / "masks" / f"{i}.png"), read_binary(pool / "fov" / f"{i}.png")
        if (gt.astype(bool) & fov.astype(bool)).any():
            out[i] = relative_width(gt, fov, float(meta[i]["fov_diameter"]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "width_rel"])
        w.writerows(sorted(out.items()))
    return out


def jobs(runs, seeds, sources):
    out = []
    for s in seeds:
        if "lodo" in sources:
            out += [("lodo", d) for d in sorted(Path(runs).glob(f"{VARIANT}/lodo/*/seed{s}")) if (d / "best.pt").exists()]
        d = Path(runs) / VARIANT / "all" / "all" / f"seed{s}"
        if (d / "best.pt").exists():
            out += [(src, d) for src in EXTERNAL if src in sources]
    return out


def run_model(source, run_dir, pw, done, writer, handle, device, limit, batch):
    cfg = load_json(run_dir / "config.json")
    cfg["inference"]["batch"] = batch  # windows per forward pass; does not change the windows or their blending
    _, _, fold, seed = run_dir.parts[-4:]
    if source == "lodo":
        pool = Path(cfg["data"]["pool"])
        ids = load_json(run_dir / "fold.json")["test"]
    else:
        pool = Path(EXTERNAL[source])
    pool = pool if pool.is_absolute() else ROOT / pool
    if source != "lodo":
        ids = sorted(load_metadata(pool))
    ids = ids[:limit]
    todo = [i for i in ids if (source, fold, seed, i) not in done]
    if not todo:
        return
    w_tm = float(np.median([pw[i] for i in load_json(run_dir / "fold.json")["train"]]))
    meta = load_metadata(pool)
    ck = torch.load(run_dir / "best.pt", map_location=device)
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    thr = cfg["inference"]["threshold"]
    for s in iter_samples(todo, pool, cfg["data"], meta):
        gt, fov = read_binary(pool / "masks" / f"{s.id}.png"), read_binary(pool / "fov" / f"{s.id}.png")
        fov_f = fov.astype(bool)
        gt_f = gt.astype(bool) & fov_f
        if not gt_f.any():
            continue  # blank label (2 FIVES images)
        skel_gt = skeletonize(gt_f)
        row = {"source": source, "fold": fold, "seed": seed, "id": s.id, "dataset": s.dataset,
               "condition": meta[s.id].get("condition", ""), "w_tm": f"{w_tm:.4f}",
               "label_w": f"{relative_width(gt, fov, float(meta[s.id]['fov_diameter'])):.4f}"}
        for tag, w in zip(TAGS, GRID + [w_tm]):
            model.wfilm.set_width(w)
            prob = predict_sample(model, s, cfg, device, tta=False, to_original=True)
            vals = measure(prob >= thr, gt_f, fov_f, skel_gt, want_width=source == "lodo" and tag != "tm")
            row.update({c: f"{v:.5f}" for c, v in zip(cols(tag), vals)})
        writer.writerow(row)
        handle.flush()
    print(f"  {source} {fold} {seed}: {len(todo)} images (training median w {w_tm:.2f})", flush=True)
    del model


# ---------------------------------------------------------------- analysis

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def snap(w):
    return GRID[int(np.argmin([abs(np.log(w) - np.log(g)) for g in GRID]))]


def by_dataset_seed(rows, keyf):
    out = defaultdict(dict)
    for r in rows:
        out[(r["dataset"], r["seed"])][r["id"]] = keyf(r)
    return out


def draws(n, rng):
    for _ in range(N_DRAWS):
        idx = rng.permutation(n)
        yield idx[:N_CAL], idx[N_CAL:]


def analyse_dataset(ds, seeds, w1, w0, ls):
    """Calibration-draw means for one dataset. Returns dict of metric -> mean over seeds and draws."""
    acc = defaultdict(list)
    rng = np.random.default_rng(0)
    for seed in seeds:
        a = w1.get((ds, seed), {})
        b = w0.get((ds, seed), {})
        if not a:
            continue
        ids = sorted(a)
        if not set(ids) <= set(b):
            raise SystemExit(f"{ds} seed {seed}: {len(set(ids) - set(b))} W1 images missing from W0")
        if len(ids) < len(b):
            acc["incomplete"].append(1.0)  # some images not predicted yet (or --limit)
        lab = np.array([a[i]["label_w"] for i in ids])
        d1 = {t: np.array([a[i][f"d{t}_0"] for i in ids]) for t in TAGS}
        d1k = {(t, k): np.array([a[i][f"d{t}_{'m1' if k < 0 else 'p1' if k > 0 else '0'}"] for i in ids])
               for t in TAGS for k in KS}
        cl1 = {t: np.array([a[i][f"cl{t}"] for i in ids]) for t in TAGS}
        d0 = np.array([b[i] for i in ids])                       # n x 7, W0 rgb
        cl0 = np.array([ls.get((ds, seed), {}).get(i, np.nan) for i in ids])
        acc["w1_tm"].append(d1["tm"].mean())
        acc["rgb_k0"].append(d0[:, W0_KS.index(0)].mean())
        acc["cl_rgb_all"].append(np.nanmean(cl0))
        if len(ids) <= N_CAL:
            continue  # too few images to calibrate (quick checks only)
        for cal, rest in draws(len(ids), rng):
            j = int(np.argmax(d0[cal].mean(0)))
            acc["rgb_cal"].append(d0[rest, j].mean())
            acc["rgb_k0_rest"].append(d0[rest, W0_KS.index(0)].mean())
            t = f"{snap(float(np.median(lab[cal]))):g}"
            acc["w1_cal"].append(d1[t][rest].mean())
            acc["cl_w1"].append(cl1[t][rest].mean())
            acc["cl_rgb"].append(np.nanmean(cl0[rest]))
            acc["w_chosen"].append(float(t))
            tb = TAGS[int(np.argmax([d1[x][cal].mean() for x in TAGS[:-1]]))]
            acc["w1_dicecal"].append(d1[tb][rest].mean())
            kb = KS[int(np.argmax([d1k[(t, k)][cal].mean() for k in KS]))]
            acc["w1_cal_posthoc"].append(d1k[(t, kb)][rest].mean())
    return {k: float(np.mean(v)) for k, v in acc.items()}


def precondition(rows):
    """Spearman rho between grid w and the mean predicted width over all LODO held-out images, per seed."""
    out = {}
    for seed in sorted({r["seed"] for r in rows if r["source"] == "lodo"}):
        rs = [r for r in rows if r["source"] == "lodo" and r["seed"] == seed]
        means = [np.nanmean([float(r[f"pw{t}"]) for r in rs]) for t in TAGS[:-1]]
        out[seed] = (float(spearmanr(GRID, means)[0]), means)
    return out


def summarize(out, w0_path, ls_path):
    rows = read(out / "per_image.csv")
    if not rows:
        raise SystemExit("no results yet")
    num = lambda r: {k: (float(v) if k not in ("source", "fold", "seed", "id", "dataset", "condition") else v)
                     for k, v in r.items()}
    w1 = by_dataset_seed(rows, num)
    w0 = by_dataset_seed([r for r in read(w0_path) if r["variant"] == "rgb"],
                         lambda r: [float(r[f"dice_k{k:+d}"]) for k in W0_KS])
    ls = by_dataset_seed([r for r in read(ls_path) if r["variant"] == "rgb"], lambda r: float(r["cl_recall"])) \
        if Path(ls_path).exists() else {}
    seeds = sorted({r["seed"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows}, key=lambda d: (d in ("FIVES", "RAV", "AVSEG"), d))
    lodo_ds = sorted({r["dataset"] for r in rows if r["source"] == "lodo"})
    res = {d: analyse_dataset(d, seeds, w1, w0, ls) for d in datasets}

    L = ["# Width test W1", "", f"`{VARIANT}`, seeds {', '.join(seeds)}, no TTA, threshold 0.5. Calibration: "
         f"{N_DRAWS} draws of {N_CAL} images per seed (random seed 0), the same draws for both sides. "
         "Rule in PROTOCOL.md (\"Width test W1\").", ""]
    pc = precondition(rows)
    L += ["## Precondition P: predicted width follows w (LODO held-out images)", "",
          "| Seed | Spearman ρ | Mean predicted diameter (px) at w = " + ", ".join(TAGS[:-1]) + " |", "|---|---|---|"]
    for s, (rho, means) in pc.items():
        L.append(f"| {s} | {rho:.3f} | " + " / ".join(f"{m:.2f}" for m in means) + " |")
    p_ok = bool(pc) and all(rho >= 0.9 for rho, _ in pc.values())

    L += ["", "## Per dataset (3-seed means)", "",
          "| Dataset | rgb k=0 | rgb post-hoc (5 img) | wcond 5-img w | − post-hoc | wcond train-median w | − rgb k=0 | "
          "cl_recall wcond / rgb | wcond Dice-chosen w | wcond + post-hoc k | mean chosen w |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in datasets:
        r = res[d]
        if not r:
            continue
        L.append(f"| {d} | {r['rgb_k0']:.4f} | {r['rgb_cal']:.4f} | {r['w1_cal']:.4f} | {r['w1_cal'] - r['rgb_cal']:+.4f} | "
                 f"{r['w1_tm']:.4f} | {r['w1_tm'] - r['rgb_k0']:+.4f} | {r['cl_w1']:.4f} / {r['cl_rgb']:.4f} | "
                 f"{r['w1_dicecal']:.4f} | {r['w1_cal_posthoc']:.4f} | {r['w_chosen']:.2f} |")

    def group(keys):
        if not keys or not all(res.get(k) for k in keys):
            return None
        return {m: float(np.mean([res[k][m] for k in keys])) for m in res[keys[0]]}

    groups = {"LODO": group(lodo_ds) if len(lodo_ds) == 4 else None, "FIVES": group(["FIVES"]) if "FIVES" in res else None}
    L += ["", "## Decision (LODO = mean of the 4 held-out datasets)", ""]
    if not p_ok:
        L.append(f"- P: **not met** (ρ = {', '.join(f'{rho:.3f}' for rho, _ in pc.values())}) → **W1 stops: conditioning "
                 "not learned**; R1–R3 not evaluated")
    else:
        L.append(f"- P: met (ρ = {', '.join(f'{rho:.3f}' for rho, _ in pc.values())})")
    rr = {}
    for name, g in groups.items():
        if g is None:
            L.append(f"- {name}: incomplete")
            continue
        r1 = g["w1_cal"] - g["rgb_cal"]
        r2 = g["w1_tm"] - g["rgb_k0"]
        r3 = g["cl_w1"] - g["cl_rgb"]
        rr[name] = (r1 >= 0.003, r2 >= -0.003, r3 >= -0.01)
        L.append(f"- {name}: R1 wcond − rgb post-hoc {r1:+.4f} ({'met' if rr[name][0] else 'not met'}); "
                 f"R2 wcond(train median) − rgb k=0 {r2:+.4f} ({'met' if rr[name][1] else 'not met'}); "
                 f"R3 centreline recall {r3:+.4f} ({'met' if rr[name][2] else 'not met'})")
    if p_ok and len(rr) == 2:
        r1s = [rr[n][0] for n in rr]
        rest_ok = all(rr[n][1] and rr[n][2] for n in rr)
        verdict = ("PASS" if rest_ok and all(r1s) else "PARTIAL" if rest_ok and any(r1s) else
                   "FAIL: post-hoc width calibration on 5 images is the recommended method")
        L.append(f"\n**{verdict}**")
    complete = (len(seeds) == 3 and groups["LODO"] is not None and groups["FIVES"] is not None
                and not any("incomplete" in r for r in res.values()))
    if not complete:
        L.append("\n(INCOMPLETE: not every model and dataset has finished; decisions are provisional)")
    L += ["", "FIVES informed earlier designs and W0, so it is not an independent test. RAV and Fundus-AVSeg are "
          "reported only; W0 found no width mismatch there."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--sources", nargs="*", default=["lodo", *EXTERNAL])
    ap.add_argument("--out", default="results/width_w1")
    ap.add_argument("--w0", default="results/width_w0/per_image.csv")
    ap.add_argument("--label-style", default="results/label_style/per_image.csv")
    ap.add_argument("--limit", type=int, default=None, help="images per model (quick test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=4, help="sliding windows per forward pass (memory only)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        todo = jobs(args.runs, args.seeds, args.sources)
        if not todo:
            raise SystemExit(f"no {VARIANT} checkpoints found under {args.runs}/")
        cfg0 = load_json(todo[0][1] / "config.json")
        device = get_device(args.device)
        configure_backend(device, cfg0["train"].get("gpu_memory_fraction"))
        pool = Path(cfg0["data"]["pool"])
        pw = pool_widths(out / "pool_widths.csv", pool if pool.is_absolute() else ROOT / pool)
        path = out / "per_image.csv"
        done = set()
        if path.exists():
            with open(path) as f:
                done = {(r["source"], r["fold"], r["seed"], r["id"]) for r in csv.DictReader(f)}
        new = not path.exists()
        print(f"{len(todo)} model/source jobs, {len(TAGS)} widths per image, no TTA, device {device}", flush=True)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for n, (src, d) in enumerate(todo, 1):
                print(f"=== [{n}/{len(todo)}] {src} {d} ===", flush=True)
                run_model(src, d, pw, done, w, f, device, args.limit, args.batch)
    summarize(out, args.w0, args.label_style)


if __name__ == "__main__":
    main()
