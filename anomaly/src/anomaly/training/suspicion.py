"""Supervised suspicion model: data collection, training, identifiability curve (log.md 2026-12-22).

Data: episodes of a Hider pool against ProbeDetector (random push pulses aimed at random dots, never accuses, so
every tick of the episode is a sample). Each sample = the PUBLIC Detector observation at tick t + the label
world.hider_slot. The label is used only in the cross-entropy loss here; the model's input is public data only.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..agents.baselines import Policy, decode_positions
from ..agents.suspicion import make_suspicion_net
from ..env.actions import PUSH, DetectorActions
from ..env.crowd import config_for_dots, crowd_sizes
from ..env.game import AnomalyEnv
from ..env.geometry import Geometry
from ..evaluation.evaluate import make_policy

KEYS = ["hist_fine", "hist_coarse", "slot_summary", "cleared", "last_wrong_accuse", "scalars"]


class ProbeDetector(Policy):
    """Data-collection Detector: never accuses; when a pulse is allowed, w.p. `p` push-pulses at the centre nearest
    a uniformly chosen dot (so pulses hit dots and the model sees startle reactions)."""

    role = "detector"

    def __init__(self, cfg, geom, p: float = 0.08):
        self.geom, self.p = geom, p
        self.push = DetectorActions(cfg).slice(PUSH)

    def reset(self, rng):
        self.rng = rng

    def act(self, obs, mask):
        if mask[self.push].any() and self.rng.random() < self.p:
            pos = decode_positions(obs, self.geom)
            d = pos[int(self.rng.integers(len(pos)))]
            c = self.geom.pulse_centers
            j = int(np.argmin((c[:, 0] - d[0]) ** 2 + (c[:, 1] - d[1]) ** 2))
            if mask[self.push.start + j]:
                return self.push.start + j
        return 0


class _Crowds:
    """One env + policy cache per crowd size."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.geom = Geometry(cfg)
        self.sizes = crowd_sizes(cfg)
        self.cfgs = {n: (cfg if len(self.sizes) == 1 else config_for_dots(cfg, n)) for n in self.sizes}
        self.envs = {n: AnomalyEnv(c, self.geom, robust_eval=True) for n, c in self.cfgs.items()}
        self.pols = {}

    def hider(self, spec, n):
        if (spec, n) not in self.pols:
            self.pols[(spec, n)] = make_policy(spec, "hider", self.cfgs[n], self.geom)
        return self.pols[(spec, n)]

    def probe(self, n):
        if ("probe", n) not in self.pols:
            self.pols[("probe", n)] = ProbeDetector(self.cfgs[n], self.geom)
        return self.pols[("probe", n)]


def run_probe_episode(cr: _Crowds, spec: str, n: int, seed: int, on_tick):
    """Play one episode; on_tick(obs_detector, hider_slot, t) is called before every step."""
    env = cr.envs[n]
    obs, _ = env.reset(seed)
    w = env.world
    hp, dp = cr.hider(spec, n), cr.probe(n)
    hp.reset(w.rng.policy_H)
    dp.reset(w.rng.policy_D)
    while True:
        od = obs["detector"]["observation"]
        on_tick(od, w.hider_slot, w.t)
        ah = hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"])
        ad = dp.act(od, obs["detector"]["action_mask"])
        obs, _, term, _, _ = env.step({"hider": ah, "detector": ad})
        if term["hider"]:
            return w.outcome


def _collect_worker(args):
    import torch as _t
    _t.set_num_threads(1)
    cfg, pool, ticks, seed, stride, part = args
    return collect(cfg, pool, ticks, seed, log=lambda m: None, stride=stride, part=part)


def collect(cfg, pool: dict, ticks: int, seed: int, log=print, stride: int = 1, workers: int = 1, part: int = 0):
    """Play >= `ticks` env ticks and keep every `stride`-th tick of each episode (random phase per episode) as a
    labelled sample. pool: {hider spec: weight}. Returns {n_dots: dict of arrays} and info.
    Part p (one per worker) plays episodes k = 0, 1, ... with seed seed*1_000_000 + 500_000 + p*20_000 + k and crowd
    size sizes[k % len(sizes)] (never val/test seeds). Deterministic for fixed (seed, workers)."""
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_collect_worker, [(cfg, pool, -(-ticks // workers), seed, stride, w)
                                                  for w in range(workers)]))
        out = {}
        for d, _ in parts:
            for n, arrs in d.items():
                if len(arrs["y"]) == 0:
                    continue
                if n not in out:
                    out[n] = {k: [v] for k, v in arrs.items()}
                else:
                    for k, v in arrs.items():
                        out[n][k].append(v)
        out = {n: {k: np.concatenate(v) for k, v in d.items()} for n, d in out.items()}
        info = {"ticks": sum(i["ticks"] for _, i in parts), "samples": sum(i["samples"] for _, i in parts),
                "episodes": sum(i["episodes"] for _, i in parts), "workers": workers, "stride": stride,
                "episodes_per_hider": {s: sum(i["episodes_per_hider"][s] for _, i in parts) for s in sorted(pool)},
                "wall_s": round(time.time() - t0, 1)}
        log(f"collected {info['ticks']} ticks ({info['samples']} samples, stride {stride}) in {info['episodes']} "
            f"episodes ({info['wall_s']} s, {workers} workers)")
        return out, info
    cr = _Crowds(cfg)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7, part]))
    specs = sorted(pool)
    p = np.array([pool[s] for s in specs], float)
    p /= p.sum()
    data = {n: {k: [] for k in KEYS + ["y", "t", "ep"]} for n in cr.sizes}
    used, k, t0 = 0, 0, time.time()
    per_spec = {s: 0 for s in specs}
    while used < ticks:
        n = cr.sizes[k % len(cr.sizes)]
        spec = specs[int(rng.choice(len(specs), p=p))]
        d = data[n]

        phase = int(rng.integers(stride))
        cnt = [0]

        def on_tick(od, y, t, d=d, k=k, phase=phase, cnt=cnt):
            cnt[0] += 1
            if (t + phase) % stride:
                return
            for key in KEYS:
                d[key].append(od[key])
            d["y"].append(y); d["t"].append(t); d["ep"].append(part * 20_000 + k)

        run_probe_episode(cr, spec, n, seed * 1_000_000 + 500_000 + part * 20_000 + k, on_tick)
        used += cnt[0]
        per_spec[spec] += 1
        k += 1
    out = {n: {key: np.stack(v) if v else np.zeros(0) for key, v in d.items()} for n, d in data.items()}
    info = {"ticks": used, "samples": sum(len(d["y"]) for d in data.values()), "episodes": k,
            "episodes_per_hider": per_spec, "wall_s": round(time.time() - t0, 1)}
    log(f"collected {used} ticks in {k} episodes ({info['wall_s']} s)")
    return out, info


def train(cfg, data: dict, seed: int, epochs: int = 30, lr: float = 1e-3, batch: int = 256, patience: int = 4,
          log=print, init: str | None = None):
    """Cross-entropy over dots. 10% of the episodes (by episode id) are held out for early stopping."""
    torch.manual_seed(seed)
    geom = Geometry(cfg)
    net = make_suspicion_net(cfg, geom)
    if init:
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["model"])
        log(f"fine-tuning from {init}")
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    split = {}
    for n, d in data.items():
        if len(d["y"]) == 0:
            continue
        val = (d["ep"] % 10) == 9
        split[n] = (np.flatnonzero(~val), np.flatnonzero(val))

    def tens(d, idx):
        return {k: torch.as_tensor(d[k][idx]) for k in KEYS}, torch.as_tensor(d["y"][idx])

    def val_loss():
        net.eval()
        tot, cnt, hit = 0.0, 0, 0
        with torch.no_grad():
            for n, (_, vi) in split.items():
                for s in range(0, len(vi), 1024):
                    o, y = tens(data[n], vi[s:s + 1024])
                    z = net(o)
                    tot += float(torch.nn.functional.cross_entropy(z, y, reduction="sum"))
                    hit += int((z.argmax(1) == y).sum())
                    cnt += len(y)
        net.train()
        return tot / max(cnt, 1), hit / max(cnt, 1)

    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(epochs):
        batches = []
        for n, (ti, _) in split.items():
            perm = rng.permutation(ti)
            batches += [(n, perm[s:s + batch]) for s in range(0, len(perm), batch)]
        order = rng.permutation(len(batches))
        tl = 0.0
        for b in order:
            n, idx = batches[b]
            o, y = tens(data[n], idx)
            loss = torch.nn.functional.cross_entropy(net(o), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(idx)
        vl, va = val_loss()
        ntr = sum(len(ti) for ti, _ in split.values())
        hist.append({"epoch": ep, "train_loss": tl / ntr, "val_loss": vl, "val_top1": va})
        log(f"epoch {ep:2d} train {tl / ntr:.4f} val {vl:.4f} top1 {va:.3f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net.eval(), hist


BUCKETS = [(0, 9), (10, 19), (20, 29), (30, 39), (40, 59), (60, 89), (90, 119), (120, 179)]


@torch.no_grad()
def curve(cfg, net, hiders, seed0: int, episodes: int, log=print):
    """Identifiability over time on held-out seeds: for each Hider and tick bucket, top-1 accuracy of the model,
    mean p(true Hider), chance 1/n, and how many episodes are still running (the rest ended: escape / deadline)."""
    cr = _Crowds(cfg)
    out = {}
    for spec in hiders:
        rows = {b: {"hit": 0, "p": 0.0, "chance": 0.0, "n": 0, "eps": set()} for b in BUCKETS}
        outcomes = []
        for i in range(episodes):
            n = cr.sizes[i % len(cr.sizes)]

            def on_tick(od, y, t):
                z = net({k: torch.as_tensor(od[k][None]) for k in KEYS})[0]
                pr = torch.softmax(z, 0).numpy()
                for b in BUCKETS:
                    if b[0] <= t <= b[1]:
                        r = rows[b]
                        r["hit"] += int(np.argmax(pr) == y); r["p"] += float(pr[y]); r["chance"] += 1.0 / len(pr)
                        r["n"] += 1; r["eps"].add(i)
                        break

            outcomes.append(run_probe_episode(cr, spec, n, seed0 + i, on_tick))
        out[spec] = {f"{b[0]}-{b[1]}": {"top1": r["hit"] / r["n"] if r["n"] else None,
                                        "p_hider": r["p"] / r["n"] if r["n"] else None,
                                        "chance": r["chance"] / r["n"] if r["n"] else None,
                                        "episodes_running": len(r["eps"])} for b, r in rows.items()}
        out[spec]["_outcomes"] = {o: outcomes.count(o) for o in sorted(set(outcomes))}
        log(f"{spec[-34:]:34s} " + " ".join(
            f"{k}:{v['top1']:.2f}" if v["top1"] is not None else f"{k}:-" for k, v in out[spec].items() if k[0] != "_"))
    return out
