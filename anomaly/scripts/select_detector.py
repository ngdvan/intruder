"""Pick a Detector checkpoint by its worst case over a pool of Hiders (robust selection, log.md 2026-12-22).

Every candidate Detector plays every Hider on the same seeds; the score of a candidate is the WORST (highest) Hider
payoff over the pool, so a Detector that only beats one opponent cannot win the selection. Writes a JSON table.

    python scripts/select_detector.py --config configs/mobile_plaza_pool.yaml \
        --detectors runs/X/checkpoints/iter_*.pt --hiders H.pt,greedy,... --seed 10000 --episodes 300 --out sel.json
"""
from __future__ import annotations

import argparse
import glob
import json
import time

from anomaly.config import config_hash, load_config
from anomaly.evaluation.evaluate import evaluate, evaluate_crowds, summarize

CROWDS = False  # --crowds: cycle every crowd size of the config (evaluate alone plays only world.n_dots)


def _eval(cfg, h, d, seeds, workers):
    ev = evaluate_crowds if CROWDS else evaluate
    for attempt in range(3):  # Windows process pools occasionally die with WinError 6; the episodes are deterministic
        try:
            return summarize(ev(cfg, h, d, seeds, workers))
        except Exception as e:  # noqa: BLE001
            print(f"  retry {h} vs {d}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)
    return summarize(ev(cfg, h, d, seeds, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--detectors", nargs="+", required=True, help="checkpoints (globs ok) or baseline names")
    ap.add_argument("--hiders", required=True, help="comma-separated Hider specs (checkpoints or baseline names)")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crowds", action="store_true", help="cycle every crowd size (world.n_dots_choices)")
    a = ap.parse_args()
    global CROWDS
    CROWDS = a.crowds
    cfg = load_config(a.config)
    dets = [p for d in a.detectors for p in (sorted(glob.glob(d)) if "*" in d else [d])]
    hiders = a.hiders.split(",")
    seeds = range(a.seed, a.seed + a.episodes)
    rows = []
    for d in dets:
        row = {"detector": d, "by_hider": {}}
        for h in hiders:
            s = _eval(cfg, h, d, seeds, a.workers)
            row["by_hider"][h] = {k: s[k] for k in ("P_detected", "P_out_of_guesses", "P_extracted", "P_mission_failed",
                                                   "payoff_hider", "first_accusation_tick_mean",
                                                   "P_first_accusation_correct", "P_first_accusation_before_any_credit",
                                                   "accusations_per_ep", "P_detected_random_guess", "P_mission_failed")}
            print(f"{d[-40:]:40s} {h[-28:]:28s} det {s['P_detected'][0]:.3f} oog {s['P_out_of_guesses'][0]:.3f} "
                  f"Hpay {s['payoff_hider'][0]:+.3f}", flush=True)
        pays = {h: v["payoff_hider"][0] for h, v in row["by_hider"].items()}
        row["worst_hider"] = max(pays, key=pays.get)
        row["worst_hider_payoff"] = pays[row["worst_hider"]]
        row["mean_hider_payoff"] = sum(pays.values()) / len(pays)
        rows.append(row)
        print(f"== {d}: worst {row['worst_hider']} {row['worst_hider_payoff']:+.3f}, mean {row['mean_hider_payoff']:+.3f}",
              flush=True)
    best = min(rows, key=lambda r: (r["worst_hider_payoff"], r["mean_hider_payoff"]))
    out = {"config": a.config, "config_hash": config_hash(cfg), "seed0": a.seed, "episodes": a.episodes,
           "hiders": hiders, "rows": rows, "selected": best["detector"]}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"selected: {best['detector']} (worst Hider payoff {best['worst_hider_payoff']:+.3f})")


if __name__ == "__main__":
    main()
