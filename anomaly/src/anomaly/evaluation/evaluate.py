"""Episode runner, parallel evaluation and outcome summaries (spec §14)."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..agents.baselines import make_baseline
from ..config import config_hash
from ..env.game import AnomalyEnv
from ..env.geometry import Geometry
from ..env.world import DEADLINE, DETECTED, EXTRACTED, OUT_OF_GUESSES
from ..replay.recorder import ReplayRecorder
from .stats import bootstrap_mean, wilson


def make_policy(spec: str, role: str, cfg, geom, deterministic: bool = False):
    if spec.endswith(".pt"):
        from ..agents.models import TorchPolicy
        return TorchPolicy.from_checkpoint(spec, role, cfg, deterministic=deterministic)
    return make_baseline(spec, role, cfg, geom)


def run_episode(env: AnomalyEnv, hp, dp, seed: int, recorder: ReplayRecorder | None = None, probe: bool = False):
    obs, _ = env.reset(seed)
    w = env.world
    hp.reset(w.rng.policy_H)
    dp.reset(w.rng.policy_D)
    if recorder:
        recorder.start(w)
    while True:
        ah = hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"])
        ad = dp.act(obs["detector"]["observation"], obs["detector"]["action_mask"])
        t = w.t
        obs, rew, term, trunc, info = env.step({"hider": ah, "detector": ad})
        if recorder:
            recorder.tick(w, t)
        if term["hider"]:
            break
    if recorder:
        recorder.finish(w)
    rec = {
        "seed": int(seed),
        "outcome": w.outcome,
        "tick": int(w.terminal_tick),
        "progress": int(w.progress),
        "t_c": int(w.t_c),
        "credit_ticks": list(w.credit_ticks),
        "accusations": int(w.n_accusations),
        "correct": bool(w.correct_accusation),
        "pulses": len(w.pub.pulses),
        "pulls": sum(k == "pull" for k in w.pub.pulse_kinds),
        "tracks": len(w.pub.tracks),
        "pulse_ticks": [int(p[0]) for p in w.pub.pulses],
        "pulse_hider_hits": int(sum(w.pulse_hider_affected)),
        "invalid": int(w.invalid_action_count),
        "payoff_h": w.payoffs()[0],
        "payoff_d": w.payoffs()[1],
    }
    if probe:
        rec["probe_X"] = w.pub.probe_features()
        rec["probe_y"] = int(w.hider_slot)
    return rec


_W = {}


def _worker_init(cfg, hider, detector, deterministic):
    import torch
    torch.set_num_threads(1)
    geom = Geometry(cfg)
    _W["env"] = AnomalyEnv(cfg, geom, robust_eval=True)
    _W["hp"] = make_policy(hider, "hider", cfg, geom, deterministic)
    _W["dp"] = make_policy(detector, "detector", cfg, geom, deterministic)


def _worker_run(args):
    seeds, probe = args
    return [run_episode(_W["env"], _W["hp"], _W["dp"], s, probe=probe) for s in seeds]


def evaluate(cfg, hider: str, detector: str, seeds, workers: int | None = None, probe: bool = False,
             deterministic: bool = False):
    seeds = list(seeds)
    workers = workers or min(os.cpu_count() or 1, 6)
    if workers <= 1 or len(seeds) < 40:
        _worker_init(cfg, hider, detector, deterministic)
        return _worker_run((seeds, probe))
    chunks = [seeds[i::workers * 4] for i in range(workers * 4)]
    out = []
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(cfg, hider, detector, deterministic)) as ex:
        for r in ex.map(_worker_run, [(c, probe) for c in chunks if c]):
            out.extend(r)
    out.sort(key=lambda r: r["seed"])
    return out


def summarize(recs) -> dict:
    n = len(recs)
    k = lambda pred: sum(1 for r in recs if pred(r))
    s = {"episodes": n}
    s["P_extracted"] = wilson(k(lambda r: r["outcome"] == EXTRACTED), n)
    s["P_detected"] = wilson(k(lambda r: r["outcome"] == DETECTED), n)
    s["P_mission_failed"] = wilson(k(lambda r: r["outcome"] == DEADLINE), n)
    s["P_out_of_guesses"] = wilson(k(lambda r: r["outcome"] == OUT_OF_GUESSES), n)  # 0 unless detector.last_miss_ends
    s["P_failed_by_progress"] = {
        p: k(lambda r, p=p: r["outcome"] == DEADLINE and r["progress"] == p) / max(n, 1) for p in range(4)
    }
    s["payoff_hider"] = bootstrap_mean([r["payoff_h"] for r in recs], n_boot=2000)
    det = [r["tick"] for r in recs if r["outcome"] == DETECTED]
    s["detection_tick_mean"] = float(np.mean(det)) if det else None
    tc = [r["t_c"] for r in recs if r["t_c"] >= 0]
    s["completion_tick_mean"] = float(np.mean(tc)) if tc else None
    acc = sum(r["accusations"] for r in recs)
    s["accusations_per_ep"] = acc / max(n, 1)
    s["accusation_precision"] = (k(lambda r: r["correct"]) / acc) if acc else None
    s["pulses_per_ep"] = sum(r["pulses"] for r in recs) / max(n, 1)
    s["pulls_per_ep"] = sum(r.get("pulls", 0) for r in recs) / max(n, 1)
    s["tracks_per_ep"] = sum(r.get("tracks", 0) for r in recs) / max(n, 1)
    pulses = sum(r["pulses"] for r in recs)
    s["P_hider_in_pulse"] = (sum(r["pulse_hider_hits"] for r in recs) / pulses) if pulses else None
    s["invalid_actions"] = sum(r["invalid"] for r in recs)
    return s


def replay_rules(cfg) -> dict:
    """Public rule parameters the viewer needs (resources, tool durations)."""
    d = cfg["detector"]
    tr = d.get("track") or {}
    return {"n_dots": cfg["world"]["n_dots"], "guesses": d["guesses"], "pulse_charges": d["pulse_charges"],
            "pulse_cooldown": d["pulse_cooldown"], "pulse_pull": bool(d.get("pulse_pull", False)),
            "track": bool(tr.get("enabled", False)), "track_duration": tr.get("duration", 10),
            "track_cooldown": tr.get("cooldown", 25)}


def record_replays(cfg, hider: str, detector: str, seeds, out_dir: str, deterministic=False):
    from ..replay.recorder import update_index
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom, robust_eval=True)
    hp = make_policy(hider, "hider", cfg, geom, deterministic)
    dp = make_policy(detector, "detector", cfg, geom, deterministic)
    recs = []
    for s in seeds:
        rr = ReplayRecorder(config_hash(cfg), geom, s, {"hider": hider, "detector": detector}, replay_rules(cfg))
        recs.append(run_episode(env, hp, dp, s, recorder=rr))
        tag = lambda x: os.path.basename(x).replace(".pt", "")
        rr.save(os.path.join(out_dir, f"ep_{s}_{tag(hider)}_vs_{tag(detector)}.json"))
    update_index(out_dir)
    return recs
