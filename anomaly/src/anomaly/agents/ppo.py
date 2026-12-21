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


def _group_loss(net, g, idx, cfg_t, role, clip):
    """PPO loss terms on rows `idx` of one group (all rows of a group share the crowd size)."""
    o = {k: v[idx] for k, v in g["obs"].items()}
    dist, v = net(o, g["mask"][idx])
    lp = dist.log_prob(g["action"][idx])
    old = g["logp"][idx]
    ratio = torch.exp(lp - old)
    a = g["adv"][idx]
    pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
    vl = 0.5 * ((g["ret"][idx] - v) ** 2).mean()
    out = {"pg": pg, "vl": vl}
    if role == "detector":
        ht, htg = dist.entropy_parts()
        out["ent_loss"] = cfg_t["ent_d_type"] * ht.mean() + cfg_t["ent_d_target"] * htg.mean()
        out["ht"], out["htg"], out["ent"] = ht.mean(), htg.mean(), (ht + htg).mean()
    else:
        ent = dist.entropy().mean()
        out["ent_loss"], out["ent"] = cfg_t["ent_h"] * ent, ent
    with torch.no_grad():
        lr_ = lp - old
        out["kl"] = ((torch.exp(lr_) - 1) - lr_).mean()
        out["clip_frac"] = ((ratio - 1).abs() > clip).float().mean()
    return out


def ppo_update(net: nn.Module, opt, batch, cfg_t: dict, role: str, lr: float, gen: np.random.Generator):
    """batch: dict with obs (dict of np arrays, first dim M), mask, action, logp, value, adv, ret — or a list of such
    dicts, one per crowd size (observation widths differ between groups). With groups, every minibatch takes a
    proportional share of every group and the loss is the size-weighted mean, so each gradient step sees all sizes.
    A single group reproduces the original one-batch update exactly."""
    for g in opt.param_groups:
        g["lr"] = lr
    groups = [batch] if isinstance(batch, dict) else [b for b in batch if len(b["action"])]
    M = sum(len(b["action"]) for b in groups)
    stats = {"transitions": M}
    if M == 0:
        return stats
    adv_all = np.concatenate([b["adv"] for b in groups])
    mu, sd = adv_all.mean(), adv_all.std() + 1e-8  # one normalization over all groups
    T = lambda x: torch.as_tensor(x)
    G = [{"obs": {k: T(v) for k, v in b["obs"].items()}, "mask": T(b["mask"]), "action": T(b["action"]),
          "logp": T(b["logp"]), "ret": T(b["ret"]), "adv": T((b["adv"] - mu) / sd), "M": len(b["action"])}
         for b in groups]
    mb = int(cfg_t["minibatch"])
    clip = float(cfg_t["clip"])
    logs = {k: [] for k in ["policy_loss", "value_loss", "entropy", "entropy_type", "entropy_target", "approx_kl",
                            "clip_frac", "grad_norm"]}
    stop = False
    epochs_done = 0
    for _ in range(int(cfg_t["epochs"])):
        if len(G) == 1:
            perm = gen.permutation(M)
            steps = [[perm[s : s + mb]] for s in range(0, M, mb)]
        else:
            K = -(-M // mb)
            split = [np.array_split(gen.permutation(g["M"]), K) for g in G]
            steps = [[split[gi][k] for gi in range(len(G))] for k in range(K)]
        for parts in steps:
            tot = sum(len(ix) for ix in parts)
            acc = {}
            for g, ix in zip(G, parts):
                if len(ix) == 0:
                    continue
                w = len(ix) / tot
                for k, v in _group_loss(net, g, torch.as_tensor(ix), cfg_t, role, clip).items():
                    acc[k] = acc.get(k, 0.0) + w * v
            loss = acc["pg"] + cfg_t["vf_coef"] * acc["vl"] - acc["ent_loss"]
            opt.zero_grad()
            loss.backward()
            gn = nn.utils.clip_grad_norm_(net.parameters(), cfg_t["max_grad_norm"])
            opt.step()
            kl = float(acc["kl"])
            if role == "detector":
                logs["entropy_type"].append(float(acc["ht"].detach())); logs["entropy_target"].append(float(acc["htg"].detach()))
            logs["policy_loss"].append(float(acc["pg"].detach())); logs["value_loss"].append(float(acc["vl"].detach()))
            logs["entropy"].append(float(acc["ent"].detach())); logs["approx_kl"].append(kl)
            logs["clip_frac"].append(float(acc["clip_frac"]))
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
    stats["explained_variance"] = explained_variance(np.concatenate([b["value"] for b in groups]),
                                                     np.concatenate([b["ret"] for b in groups]))
    stats["lr"] = lr
    for k, v in stats.items():
        if isinstance(v, float) and not np.isfinite(v) and k != "explained_variance":
            raise FloatingPointError(f"non-finite {k} in {role} update")
    return stats
