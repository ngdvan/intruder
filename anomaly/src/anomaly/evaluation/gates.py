"""Calibration gates G1-G5 (spec §12)."""
from __future__ import annotations

import json
import os
import platform
import time

from ..config import config_hash
from .evaluate import evaluate, summarize
from .probe import run_probe
from .stats import two_proportion_z, wilson

PROBE_TRAIN_SEED0 = 30000  # probe training episodes come from a separate seed range (not val/test)


def run_gates(cfg, episodes=1000, seed=10000, probe_train=5000, workers=None, only=None, log=print) -> dict:
    seeds = range(seed, seed + episodes)
    res = {"config_hash": config_hash(cfg), "episodes": episodes, "seed0": seed,
           "machine": f"{platform.processor()} / {platform.system()}", "gates": {}}
    t0 = time.time()
    want = lambda g: only is None or g in only

    if want("G1"):
        tr = evaluate(cfg, "npc_clone", "passive", range(PROBE_TRAIN_SEED0, PROBE_TRAIN_SEED0 + probe_train),
                      workers, probe=True)
        te = evaluate(cfg, "npc_clone", "passive", seeds, workers, probe=True)
        pr = run_probe(tr, te)
        lo, hi = pr["auroc_ci"]
        ok = lo <= 0.5 <= hi and 0.45 <= pr["auroc"] <= 0.55 and lo >= 0.45 and hi <= 0.55
        res["gates"]["G1"] = {"name": "leakage / indistinguishability", "auroc": pr["auroc"], "ci": pr["auroc_ci"],
                              "classifier": pr["classifier"], "top_ks": dict(list(pr["ks"].items())[:5]),
                              "probe_train_episodes": probe_train, "pass": bool(ok)}
        log(f"G1 AUROC={pr['auroc']:.3f} CI={pr['auroc_ci']} pass={ok}")

    if want("G2"):
        s = summarize(evaluate(cfg, "visitor_clone", "passive", seeds, workers))
        ok = s["P_extracted"][0] <= 0.20
        res["gates"]["G2"] = {"name": "no free ride", "P_extracted": s["P_extracted"], "pass": bool(ok)}
        log(f"G2 visitor_clone P(EXTRACTED)={s['P_extracted']} pass={ok}")

    if want("G3"):
        s = summarize(evaluate(cfg, "greedy", "passive", seeds, workers))
        ok = s["P_extracted"][0] >= 0.90
        res["gates"]["G3"] = {"name": "feasibility", "P_extracted": s["P_extracted"],
                              "completion_tick_mean": s["completion_tick_mean"], "pass": bool(ok)}
        log(f"G3 greedy P(EXTRACTED)={s['P_extracted']} pass={ok}")

    if want("G4"):
        s = summarize(evaluate(cfg, "npc_clone", "random", seeds, workers))
        p, lo, hi = s["P_detected"]
        chance = cfg["detector"]["guesses"] / cfg["world"]["n_dots"]  # 3/30 = 0.10 in spec v0.2
        ok = lo <= chance <= hi
        res["gates"]["G4"] = {"name": "chance reference", "hider": "npc_clone", "P_detected": s["P_detected"],
                              "chance": chance, "pass": bool(ok)}
        log(f"G4 random detector P(DETECTED)={s['P_detected']} pass={ok}")

    if want("G5"):
        rg = evaluate(cfg, "greedy", "heuristic", seeds, workers)
        rc = evaluate(cfg, "npc_clone", "heuristic", seeds, workers)
        kg = sum(r["outcome"] == "DETECTED" for r in rg)
        kc = sum(r["outcome"] == "DETECTED" for r in rc)
        diff, z, pval = two_proportion_z(kg, len(rg), kc, len(rc))
        ok = diff > 0 and pval < 0.01
        res["gates"]["G5"] = {"name": "non-trivial detectability", "id_greedy": wilson(kg, len(rg)),
                              "id_clone": wilson(kc, len(rc)), "diff": diff, "z": z, "p_value": pval,
                              "pass": bool(ok)}
        log(f"G5 id(greedy)={wilson(kg, len(rg))} id(clone)={wilson(kc, len(rc))} p={pval:.2e} pass={ok}")

    res["all_pass"] = all(g["pass"] for g in res["gates"].values())
    res["wall_time_s"] = round(time.time() - t0, 1)
    return res


def save_gates(res, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "gates.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
