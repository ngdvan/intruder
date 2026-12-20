"""PPO update for one role (spec §13.2-13.3). Frozen-opponent transitions are excluded by the caller."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def gae(rewards, values, dones, last_values, gamma, lam):
    """rewards/values/dones: (L, N); last_values: (N,). done[t]=1 => episode ended after step t (bootstrap 0)."""
    L, N = rewards.shape
    adv = np.zeros((L, N), np.float32)
    nxt_adv = np.zeros(N, np.float32)
    nxt_v = last_values
    for t in reversed(range(L)):
        nd = 1.0 - dones[t]
        delta = rewards[t] + gamma * nxt_v * nd - values[t]
        nxt_adv = delta + gamma * lam * nd * nxt_adv
        adv[t] = nxt_adv
        nxt_v = values[t]
    return adv, adv + values


def explained_variance(y_pred, y):
    vy = np.var(y)
    return float("nan") if vy == 0 else float(1 - np.var(y - y_pred) / vy)


def ppo_update(net: nn.Module, opt, batch: dict, cfg_t: dict, role: str, lr: float, gen: np.random.Generator):
    """batch: obs (dict of np arrays, first dim M), mask, action, logp, value, adv, ret."""
    for g in opt.param_groups:
        g["lr"] = lr
    M = len(batch["action"])
    stats = {"transitions": M}
    if M == 0:
        return stats
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    T = lambda x: torch.as_tensor(x)
    obs = {k: T(v) for k, v in batch["obs"].items()}
    mask, act, old_lp, ret, adv_t = T(batch["mask"]), T(batch["action"]), T(batch["logp"]), T(batch["ret"]), T(adv)
    mb = int(cfg_t["minibatch"])
    clip = float(cfg_t["clip"])
    logs = {k: [] for k in ["policy_loss", "value_loss", "entropy", "entropy_type", "entropy_target", "approx_kl",
                            "clip_frac", "grad_norm"]}
    stop = False
    epochs_done = 0
    for _ in range(int(cfg_t["epochs"])):
        perm = gen.permutation(M)
        for s in range(0, M, mb):
            idx = torch.as_tensor(perm[s : s + mb])
            o = {k: v[idx] for k, v in obs.items()}
            dist, v = net(o, mask[idx])
            lp = dist.log_prob(act[idx])
            ratio = torch.exp(lp - old_lp[idx])
            a = adv_t[idx]
            pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            vl = 0.5 * ((ret[idx] - v) ** 2).mean()
            if role == "detector":
                ht, htg = dist.entropy_parts()
                ent_loss = cfg_t["ent_d_type"] * ht.mean() + cfg_t["ent_d_target"] * htg.mean()
                logs["entropy_type"].append(float(ht.mean().detach())); logs["entropy_target"].append(float(htg.mean().detach()))
                ent = ht + htg
            else:
                ent = dist.entropy()
                ent_loss = cfg_t["ent_h"] * ent.mean()
            loss = pg + cfg_t["vf_coef"] * vl - ent_loss
            opt.zero_grad()
            loss.backward()
            gn = nn.utils.clip_grad_norm_(net.parameters(), cfg_t["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                lr_ = lp - old_lp[idx]
                kl = float(((torch.exp(lr_) - 1) - lr_).mean())
            logs["policy_loss"].append(float(pg.detach())); logs["value_loss"].append(float(vl.detach()))
            logs["entropy"].append(float(ent.mean().detach())); logs["approx_kl"].append(kl)
            logs["clip_frac"].append(float(((ratio - 1).abs() > clip).float().mean()))
            logs["grad_norm"].append(float(gn))
            if kl > cfg_t["target_kl"]:
                stop = True
                break
        epochs_done += 1
        if stop:
            break
    for k, v in logs.items():
        if v:
            stats[k] = float(np.mean(v))
    stats["epochs_done"] = epochs_done
    stats["early_stop"] = stop
    stats["explained_variance"] = explained_variance(batch["value"], batch["ret"])
    stats["lr"] = lr
    for k, v in stats.items():
        if isinstance(v, float) and not np.isfinite(v) and k != "explained_variance":
            raise FloatingPointError(f"non-finite {k} in {role} update")
    return stats
