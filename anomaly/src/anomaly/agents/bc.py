"""Behavior-cloning warm start for the Hider (spec §13.5, track T1, first stage)."""
from __future__ import annotations

import time

import numpy as np
import torch

from ..env.game import AnomalyEnv
from ..env.geometry import Geometry
from .baselines import PassiveDetector, make_baseline
from .models import OPTIONAL_KEYS, ROLE_KEYS, make_net, nav_enabled

BC_SEED0 = 40000  # BC data seeds: disjoint from validation (1e4) and test (2e4)


def collect_bc(cfg, sources, total_ticks: int, gamma: float, log=print):
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom)
    probe_obs, _ = env.reset(BC_SEED0)
    keys = ROLE_KEYS["hider"] + [k for k in OPTIONAL_KEYS if k in probe_obs["hider"]["observation"]]
    data = {k: [] for k in keys}
    masks, acts, rets = [], [], []
    ticks, ep = 0, 0
    outcomes = {}
    while ticks < total_ticks:
        src = sources[ep % len(sources)]
        hp = make_baseline(src, "hider", cfg, geom)
        dp = PassiveDetector()
        obs, _ = env.reset(BC_SEED0 + ep)
        hp.reset(env.world.rng.policy_H); dp.reset(env.world.rng.policy_D)
        ep_start = len(acts)
        while True:
            o, m = obs["hider"]["observation"], obs["hider"]["action_mask"]
            a = hp.act(o, m)
            for k in keys:
                data[k].append(o[k].astype(np.float16) if o[k].dtype == np.float32 and o[k].ndim >= 2 else o[k])
            masks.append(m); acts.append(a)
            obs, rew, term, _, info = env.step({"hider": a, "detector": dp.act(obs["detector"]["observation"], None)})
            ticks += 1
            if term["hider"]:
                n = len(acts) - ep_start
                r = rew["hider"]
                rets.extend([r * gamma ** (n - 1 - i) for i in range(n)])
                outcomes.setdefault(src, []).append(env.world.outcome)
                break
        ep += 1
    log(f"BC data: {ticks} ticks, {ep} episodes; " + ", ".join(
        f"{s}: ext {np.mean([o == 'EXTRACTED' for o in v]):.2f}" for s, v in outcomes.items()))
    return {k: np.stack(v) for k, v in data.items()}, np.stack(masks), np.array(acts), np.array(rets, np.float32)


def train_bc(cfg, seed: int, log=print):
    ws = cfg["warmstart"]
    gamma = cfg["train"]["gamma"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    obs, masks, acts, rets = collect_bc(cfg, ws["bc_sources"], int(ws["bc_ticks"]), gamma, log)
    geom = Geometry(cfg)
    net = make_net("hider", geom, nav=nav_enabled(cfg), cfg=cfg)
    opt = torch.optim.Adam(net.parameters(), lr=float(ws["bc_lr"]))
    M = len(acts)
    idx_all = rng.permutation(M)
    n_val = max(M // 10, 1)
    val, tr = idx_all[:n_val], idx_all[n_val:]
    B = int(ws["bc_batch"])

    def batch(ix):
        o = {k: torch.as_tensor(v[ix].astype(np.float32)) for k, v in obs.items()}
        return o, torch.as_tensor(masks[ix]), torch.as_tensor(acts[ix]), torch.as_tensor(rets[ix])

    hist = []
    for ep in range(int(ws["bc_epochs"])):
        net.train()
        perm = rng.permutation(tr)
        losses = []
        for s in range(0, len(perm), B):
            o, m, a, r = batch(perm[s : s + B])
            dist, v = net(o, m)
            loss = -dist.log_prob(a).mean() + 0.5 * ((v - r) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            o, m, a, r = batch(val)
            dist, v = net(o, m)
            nll = float(-dist.log_prob(a).mean())
            acc = float((dist.mode() == a).float().mean())
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_nll": nll, "val_acc": acc})
        log(f"BC epoch {ep}: train loss {np.mean(losses):.3f} | val nll {nll:.3f} acc {acc:.3f}")
    return net, {"ticks": int(M), "history": hist, "wall_s": round(time.time() - t0, 1)}
