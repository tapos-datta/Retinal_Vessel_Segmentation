"""Width test W0: how much Dice does stroke width alone move? Frozen models, no training.

Each frozen model predicts every test image once (no TTA, threshold 0.5). The binary prediction is then dilated
(k = +1 ... +4) or eroded (k = -1, -2) with a disc of radius |k| pixels at original resolution and cut to the FOV,
and Dice inside the FOV is stored for every k. The analysis (oracle k, 5-image calibration, decisions D1-D3) runs on
these numbers alone. Rule in PROTOCOL.md ("Width test W0"), fixed before any result.

Sources: LODO models on their held-out images; `all` models on FIVES, RAV and Fundus-AVSeg.

Usage (safe to stop and restart; finished images are kept):
    python width_w0_test.py                          # 5 variants, seeds 1-3, all four sources
    python width_w0_test.py --limit 2 --variants rgb --seeds 1      # quick check
    python width_w0_test.py --summary-only
Writes results/width_w0/per_image.csv and summary.md.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from u2nete.data import iter_samples, load_metadata
from u2nete.infer import predict_sample
from u2nete.io import read_binary
from u2nete.metrics import compute
from u2nete.model import build_model
from u2nete.utils import ROOT, configure_backend, get_device, load_json

VARIANTS = ["rgb", "clahe", "hybrid", "enh3", "hybrid_weber"]
KS = [-2, -1, 0, 1, 2, 3, 4]
KCOLS = [f"dice_k{k:+d}" for k in KS]
EXTERNAL = {"fives": "data/external_FIVES", "rav": "data/external_RAV", "avseg": "data/external_AVSEG"}
FIELDS = ["source", "variant", "fold", "seed", "id", "dataset", "condition", *KCOLS]
N_CAL, N_DRAWS = 5, 50


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dice_by_k(pred, gt, fov):
    """Dice inside the FOV for each width change k. pred, gt, fov: binary arrays of the same shape."""
    f = fov.astype(bool)
    g = gt.astype(bool) & f
    p = pred.astype(np.uint8)
    out = {}
    for k in KS:
        q = p if k == 0 else (cv2.dilate(p, disc(k)) if k > 0 else cv2.erode(p, disc(-k)))
        q = q.astype(bool) & f
        out[k] = 2.0 * (q & g).sum() / max(q.sum() + g.sum(), 1)
    return out


def jobs(runs, variants, seeds, sources):
    out = []
    for v in variants:
        for s in seeds:
            if "lodo" in sources:
                out += [("lodo", d) for d in sorted(Path(runs).glob(f"{v}/lodo/*/seed{s}")) if (d / "best.pt").exists()]
            d = Path(runs) / v / "all" / "all" / f"seed{s}"
            if (d / "best.pt").exists():
                out += [(src, d) for src in EXTERNAL if src in sources]
    return out


def run_model(source, run_dir, done, writer, handle, device, limit):
    cfg = load_json(run_dir / "config.json")
    variant, _, fold, seed = run_dir.parts[-4:]
    if source == "lodo":
        pool = Path(cfg["data"]["pool"])
        ids = load_json(run_dir / "fold.json")["test"]
    else:
        pool = Path(EXTERNAL[source])
    pool = pool if pool.is_absolute() else ROOT / pool
    if source != "lodo":
        ids = sorted(load_metadata(pool))
    ids = ids[:limit]
    todo = [i for i in ids if (source, variant, fold, seed, i) not in done]
    if not todo:
        return
    meta = load_metadata(pool)
    ck = torch.load(run_dir / "best.pt", map_location=device)
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    thr = cfg["inference"]["threshold"]
    for s in iter_samples(todo, pool, cfg["data"], meta):
        gt, fov = read_binary(pool / "masks" / f"{s.id}.png"), read_binary(pool / "fov" / f"{s.id}.png")
        if not (gt.astype(bool) & fov.astype(bool)).any():
            continue  # blank label: cannot be scored (2 FIVES images)
        prob = predict_sample(model, s, cfg, device, tta=False, to_original=True)
        d = dice_by_k(prob >= thr, gt, fov)
        ref = compute(prob, gt, fov, thr, with_cldice=False)["dice"]
        assert abs(ref - d[0]) < 1e-6, f"{s.id}: k=0 Dice {d[0]:.6f} differs from metrics.compute {ref:.6f}"
        writer.writerow({"source": source, "variant": variant, "fold": fold, "seed": seed, "id": s.id,
                         "dataset": s.dataset, "condition": meta[s.id].get("condition", ""),
                         **{c: f"{d[k]:.5f}" for c, k in zip(KCOLS, KS)}})
        handle.flush()
    print(f"  {source} {variant} {fold} {seed}: {len(todo)} images", flush=True)
    del model


# ---------------------------------------------------------------- analysis

def load(out):
    with open(out / "per_image.csv") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("no results yet")
    # table[(dataset, variant)][seed] = (ids, matrix n_images x len(KS))
    acc = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        acc[(r["dataset"], r["variant"])][r["seed"]][r["id"]] = [float(r[c]) for c in KCOLS]
    table = {}
    for key, by_seed in acc.items():
        table[key] = {s: (sorted(d), np.array([d[i] for i in sorted(d)])) for s, d in by_seed.items()}
    return table


def oracle(by_seed):
    """3-seed mean Dice per k; returns (dice at k=0, best k, dice at best k)."""
    m = np.mean([x.mean(0) for _, x in by_seed.values()], axis=0)
    j = int(np.argmax(m))
    return m[KS.index(0)], KS[j], m[j]


def calibrated(by_seed, rng_seed=0):
    """5-image calibration: mean over seeds and draws of (Dice at chosen k, Dice at k=0) on the remaining images,
    and how often each k was chosen."""
    rng = np.random.default_rng(rng_seed)
    got, base, picks = [], [], defaultdict(int)
    for s in sorted(by_seed):
        _, x = by_seed[s]
        n = len(x)
        if n <= N_CAL:
            continue
        for _ in range(N_DRAWS):
            idx = rng.permutation(n)
            cal, rest = idx[:N_CAL], idx[N_CAL:]
            j = int(np.argmax(x[cal].mean(0)))
            picks[KS[j]] += 1
            got.append(x[rest, j].mean())
            base.append(x[rest, KS.index(0)].mean())
    if not got:
        return float("nan"), float("nan"), {}
    return float(np.mean(got)), float(np.mean(base)), dict(picks)


def summarize(out):
    table = load(out)
    datasets = sorted({d for d, _ in table}, key=lambda d: (d in ("FIVES", "RAV", "AVSEG"), d))
    variants = [v for v in VARIANTS if any(v == vv for _, vv in table)]
    L = ["# Width test W0", "",
         "Frozen models, no TTA, threshold 0.5. k > 0 dilates the prediction by a disc of radius k pixels, k < 0 "
         "erodes it. Oracle = k with the best 3-seed mean Dice (chosen with the scored labels). Calibrated = k chosen "
         f"on {N_CAL} random images per seed, scored on the rest, {N_DRAWS} draws; its baseline is k = 0 on the same "
         "rest. Rule in PROTOCOL.md (\"Width test W0\").", ""]
    L += ["| Dataset | Variant | Seeds | Dice k=0 | Oracle k* | Dice k* | Oracle gain | Calibrated gain | Share of oracle |"
          " Calibrated Dice | Most chosen k |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for d in datasets:
        for v in variants:
            if (d, v) not in table:
                continue
            bs = table[(d, v)]
            d0, k, dk = oracle(bs)
            cg, cb, picks = calibrated(bs)
            share = (cg - cb) / (dk - d0) if dk - d0 >= 0.001 else float("nan")  # undefined without a real gain
            top = max(picks, key=picks.get) if picks else "-"
            res[(d, v)] = dict(d0=d0, k=k, dk=dk, gain=dk - d0, cgain=cg - cb, share=share, cal=cg, n=len(bs))
            L.append(f"| {d} | {v} | {len(bs)} | {d0:.4f} | {k:+d} | {dk:.4f} | {dk - d0:+.4f} | {cg - cb:+.4f} | "
                     f"{'-' if np.isnan(share) else f'{share:.0%}'} | {cg:.4f} | {top:+d} |" if picks else
                     f"| {d} | {v} | {len(bs)} | {d0:.4f} | {k:+d} | {dk:.4f} | {dk - d0:+.4f} | - | - | - | - |")

    L += ["", "## Spread between variants (best − worst)", "", "| Dataset | at k = 0 | at oracle k* | at calibrated k |",
          "|---|---|---|---|"]
    for d in datasets:
        r = [res[(d, v)] for v in variants if (d, v) in res]
        if len(r) > 1:
            sp = lambda key: max(x[key] for x in r) - min(x[key] for x in r)
            L.append(f"| {d} | {sp('d0'):.4f} | {sp('dk'):.4f} | {sp('cal'):.4f} |")

    complete = all(("FIVES", v) in res and res[("FIVES", v)]["n"] == 3 for v in VARIANTS)
    L += ["", "## Decisions (FIVES)", ""]
    if all(("FIVES", v) in res for v in variants) and variants:
        f = {v: res[("FIVES", v)] for v in variants}
        d1 = all(f[v]["gain"] >= 0.02 for v in variants) and len(variants) == len(VARIANTS)
        d2 = all(f[v]["share"] >= 0.75 for v in variants) and len(variants) == len(VARIANTS)
        L.append(f"- D1, oracle gain ≥ +0.02 for all five: " + ", ".join(f"{v} {f[v]['gain']:+.4f}" for v in variants)
                 + f" → **{'go: W1 is worth doing' if d1 else 'no-go: the width idea stops here'}**")
        L.append(f"- D2, calibration recovers ≥ 75% of the oracle gain for all five: "
                 + ", ".join(f"{v} {f[v]['share']:.0%}" for v in variants)
                 + f" → **{'yes: post-hoc calibration is a strong baseline W1 must beat' if d2 else 'no'}**")
        if "hybrid_weber" in f and "rgb" in f:
            diff0 = f["hybrid_weber"]["d0"] - f["rgb"]["d0"]
            diff = f["hybrid_weber"]["cal"] - f["rgb"]["cal"]
            verdict = ("explained by width" if abs(diff) < 0.005 else
                       "partly not width" if diff >= 0.005 else "reversed by calibration")
            L.append(f"- D3, `hybrid_weber` − `rgb` at calibrated k: {diff:+.4f} (at k = 0: {diff0:+.4f}) → **{verdict}**")
    if not complete:
        L.append("\n(INCOMPLETE: not all FIVES models have finished; decisions are provisional)")
    L += ["", "Dice here is without TTA, so k = 0 values are slightly below the TTA numbers in the stage reports."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--sources", nargs="*", default=["lodo", *EXTERNAL])
    ap.add_argument("--out", default="results/width_w0")
    ap.add_argument("--limit", type=int, default=None, help="images per model (quick test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        todo = jobs(args.runs, args.variants, args.seeds, args.sources)
        if not todo:
            raise SystemExit(f"no checkpoints found under {args.runs}/")
        device = get_device(args.device)
        configure_backend(device, load_json(todo[0][1] / "config.json")["train"].get("gpu_memory_fraction"))
        path = out / "per_image.csv"
        done = set()
        if path.exists():
            with open(path) as f:
                done = {(r["source"], r["variant"], r["fold"], r["seed"], r["id"]) for r in csv.DictReader(f)}
        new = not path.exists()
        print(f"{len(todo)} model/source jobs, no TTA, device {device}", flush=True)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for n, (src, d) in enumerate(todo, 1):
                print(f"=== [{n}/{len(todo)}] {src} {d} ===", flush=True)
                run_model(src, d, done, w, f, device, args.limit)
    summarize(out)


if __name__ == "__main__":
    main()
