"""Pick the web opponent among Hider checkpoints of a mixed-crowd run, on fresh seeds.

    python scripts/select_checkpoint.py --config configs/mobile.yaml --detector runs/R/checkpoints/final.pt \
        --ckpts runs/R/checkpoints/iter_*.pt runs/R/checkpoints/final.pt --seed 12000 --episodes 400 --out runs/R/selection.json

Score (lower = harder to catch) = mean DETECTED rate over: heuristic at the larger crowd sizes (with 3 dots the heuristic's
tau can never be reached, log.md 2026-12-21) and the given learned Detector at every eval size. A checkpoint must also
complete its mission vs a passive Detector (EXTRACTED >= --min-extract at the middle size) to be eligible.
This is a game-opponent choice, not a benchmark claim.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.env.crowd import config_for_dots  # noqa: E402
from anomaly.evaluation.evaluate import evaluate, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--detector", required=True, help="learned Detector checkpoint used as the reference opponent")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--sizes", default="3,7,11")
    ap.add_argument("--heuristic-sizes", default="7,11")
    ap.add_argument("--seed", type=int, default=12000)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--min-extract", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    sizes = [int(x) for x in a.sizes.split(",")]
    hsizes = [int(x) for x in a.heuristic_sizes.split(",")]
    mid = sizes[len(sizes) // 2]
    seeds = range(a.seed, a.seed + a.episodes)
    ckpts = sorted({p for pat in a.ckpts for p in glob.glob(pat)}, key=os.path.getmtime)
    rows = []
    for ck in ckpts:
        r = {"ckpt": ck.replace("\\", "/")}
        terms = []
        for n in sizes:
            c = config_for_dots(cfg, n)
            s = summarize(evaluate(c, ck, a.detector, seeds, a.workers))
            r[f"D@{n}"] = s["P_detected"]
            terms.append(s["P_detected"][0])
            if n in hsizes:
                s = summarize(evaluate(c, ck, "heuristic", seeds, a.workers))
                r[f"heur@{n}"] = s["P_detected"]
                terms.append(s["P_detected"][0])
            if n == mid:
                s = summarize(evaluate(c, ck, "passive", seeds, a.workers))
                r[f"passive_ext@{n}"] = s["P_extracted"]
        r["score"] = sum(terms) / len(terms)
        r["eligible"] = r[f"passive_ext@{mid}"][0] >= a.min_extract
        rows.append(r)
        print(f"{os.path.basename(ck):16s} score {r['score']:.3f} " +
              " ".join(f"{k} {v[0]:.3f}" for k, v in r.items() if isinstance(v, (list, tuple))), flush=True)
    ok = [r for r in rows if r["eligible"]]
    best = min(ok, key=lambda r: r["score"]) if ok else None
    out = {"config": a.config, "detector": a.detector, "seeds": [a.seed, a.seed + a.episodes - 1], "rows": rows,
           "best": best and best["ckpt"]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("best:", out["best"])


if __name__ == "__main__":
    main()
