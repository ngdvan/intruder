"""PPO for the small macro policies (log.md 2026-12-22): the Detector stopper or the macro-action Hider learns
against a fixed, weighted pool of opponents; the other side never updates (stationary single-agent problem).

Both learners use the public suspicion model (fixed during a run). Crowd size of env i = sizes[i % len(sizes)].
Rewards: the learner's true terminal payoff only (no shaping).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import yaml

from ..agents.macro_hider import PUBLIC, MacroHiderCore, MacroHiderNet
from ..agents.stopper import StopperFeatures, StopperNet
from ..env.crowd import config_for_dots, crowd_sizes
from ..env.game import AnomalyEnv
from ..env.geometry import Geometry
from ..evaluation.evaluate import make_policy

OTHER = {"detector": "hider", "hider": "detector"}


class MacroPPO:
    def __init__(self, cfg, role: str, susp_net, opponents: dict, seed: int, run_dir: str, n_envs: int = 36,
                 rollout: int = 256, init: str | None = None, lr: float = 3e-4, ent: float = 0.01, log=print,
                 go_bias: float | None = None):
        self.cfg, self.role, self.susp, self.seed, self.run_dir, self.log = cfg, role, susp_net.eval(), seed, run_dir, log
        self.N, self.L, self.lr0, self.ent = n_envs, rollout, lr, ent
        torch.manual_seed(seed)
        self.geom = Geometry(cfg)
        sizes = crowd_sizes(cfg)
        self.cfgs = [cfg if len(sizes) == 1 else config_for_dots(cfg, sizes[i % len(sizes)]) for i in range(n_envs)]
        self.n = [int(c["world"]["n_dots"]) for c in self.cfgs]
        self.groups = [[i for i in range(n_envs) if self.n[i] == k] for k in sorted(set(self.n))]
        self.envs = [AnomalyEnv(c, self.geom, robust_eval=True) for c in self.cfgs]
        if role == "detector":
            self.net = StopperNet()
            self.cores = [StopperFeatures(c, self.geom) for c in self.cfgs]
        else:
            self.net = MacroHiderNet(go_bias=go_bias)
            self.cores = [MacroHiderCore(c, self.geom) for c in self.cfgs]
        if init:
            ck = torch.load(init, map_location="cpu", weights_only=True)
            self.net.load_state_dict(ck["stopper" if role == "detector" else "hider"])
            log(f"initialized {role} macro policy from {init}")
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.opp_specs = sorted(opponents)
        p = np.array([opponents[s] for s in self.opp_specs], float)
        self.opp_p = p / p.sum()
        self.opp_cache = {}
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 21]))
        self.gen = torch.Generator().manual_seed(seed)
        self.ticks, self.iteration, self.ep = 0, 0, 0
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        self.metrics = os.path.join(run_dir, "metrics.jsonl")

    # ------------------------------------------------------------------ envs
    def _opp(self, i, spec):
        if (i, spec) not in self.opp_cache:
            self.opp_cache[(i, spec)] = make_policy(spec, OTHER[self.role], self.cfgs[i], self.geom)
        return self.opp_cache[(i, spec)]

    def _reset(self, i):
        obs, _ = self.envs[i].reset(self.seed * 1_000_000 + 700_000 + self.ep)
        self.ep += 1
        w = self.envs[i].world
        spec = self.opp_specs[int(self.rng.choice(len(self.opp_specs), p=self.opp_p))]
        self.cur_spec[i] = spec
        opp = self._opp(i, spec)
        opp.reset(w.rng.policy_D if self.role == "hider" else w.rng.policy_H)
        if self.role == "detector":
            self.cores[i].reset()
        else:
            self.cores[i].reset(w.rng.policy_H)
        self.first_acc[i] = -1
        return obs

    @torch.no_grad()
    def _probs(self):
        out = [None] * self.N
        for g in self.groups:
            o = {k: torch.as_tensor(np.stack([self.obs[i]["detector"]["observation"][k] for i in g])) for k in PUBLIC}
            z = self.susp(o).numpy().astype(np.float64)
            for j, i in enumerate(g):
                live = self.obs[i]["detector"]["observation"]["cleared"] < 0.5
                zz = np.where(live, z[j], -np.inf)
                q = np.exp(zz - zz[live].max())
                out[i] = q / q.sum()
        return out

    def _features(self, P):
        me = self.role
        F = np.zeros((self.N, 26 if me == "hider" else 20), np.float32)
        MM = np.ones((self.N, 5 if me == "hider" else 4), bool)
        for i in range(self.N):
            o = self.obs[i][me]
            if me == "detector":
                F[i] = self.cores[i].update(o["observation"], P[i], o["action_mask"])
                MM[i] = self.cores[i].macro_mask(o["action_mask"])
            else:
                F[i] = self.cores[i].features(o["observation"], P[i])
        return F, MM

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        N, L, me, other = self.N, self.L, self.role, OTHER[self.role]
        if not hasattr(self, "obs"):
            self.cur_spec, self.first_acc = [None] * N, [-1] * N
            self.obs = [self._reset(i) for i in range(N)]
        F = np.zeros((L, N, 26 if me == "hider" else 20), np.float32)
        MM = np.ones((L, N, 5 if me == "hider" else 4), bool)
        A = np.zeros((L, N), np.int64)
        LP = np.zeros((L, N), np.float32)
        V = np.zeros((L, N), np.float32)
        R = np.zeros((L, N), np.float32)
        D = np.zeros((L, N), np.float32)
        outcomes = []
        for t in range(L):
            if t == 0 and getattr(self, "next_F", None) is not None:  # features of these states were built already
                P, F[0], MM[0] = self.next_P, self.next_F, self.next_MM
            else:
                P = self._probs()
                F[t], MM[t] = self._features(P)
            dist, v = self.net(torch.as_tensor(F[t]), torch.as_tensor(MM[t]))
            a = torch.multinomial(dist.probs, 1, generator=self.gen)[:, 0]
            A[t], LP[t], V[t] = a.numpy(), dist.log_prob(a).numpy(), v.numpy()
            for i in range(N):
                o = self.obs[i]
                if me == "detector":
                    a_me = self.cores[i].env_action(int(A[t, i]), o[me]["observation"], P[i], o[me]["action_mask"])
                else:
                    a_me = self.cores[i].move(int(A[t, i]), o[me]["observation"], o[me]["action_mask"])
                a_op = self._opp(i, self.cur_spec[i]).act(o[other]["observation"], o[other]["action_mask"])
                acts = {me: a_me, other: a_op}
                w = self.envs[i].world
                t_env = w.t
                if self.first_acc[i] < 0 and acts["detector"] != 0 and w.acts.decode(acts["detector"])[0] == "accuse":
                    self.first_acc[i] = t_env
                obs, rew, term, _, _ = self.envs[i].step(acts)
                if term[me]:
                    R[t, i] = rew[me]
                    D[t, i] = 1.0
                    outcomes.append((self.cur_spec[i], w.outcome, self.n[i], self.first_acc[i], rew[me]))
                    self.obs[i] = self._reset(i)
                else:
                    self.obs[i] = obs
        # features of the next states: used for the value bootstrap AND as F[0] of the next rollout (each per-episode
        # feature state advances exactly once per tick)
        self.next_P = self._probs()
        self.next_F, self.next_MM = self._features(self.next_P)
        _, last_v = self.net(torch.as_tensor(self.next_F), torch.as_tensor(self.next_MM))
        self.ticks += N * L
        return F, MM, A, LP, V, R, D, last_v.numpy(), outcomes

    # ------------------------------------------------------------------ update
    def update(self, F, MM, A, LP, V, R, D, last_v, total):
        g, lam = 0.995, 0.95
        L, N = R.shape
        adv = np.zeros_like(R)
        last = np.zeros(N, np.float32)
        nv = last_v
        for t in reversed(range(L)):
            nonterm = 1.0 - D[t]
            delta = R[t] + g * nv * nonterm - V[t]
            last = delta + g * lam * nonterm * last
            adv[t] = last
            nv = V[t]
        ret = adv + V
        f = torch.as_tensor(F.reshape(L * N, -1)); mm = torch.as_tensor(MM.reshape(L * N, -1))
        a = torch.as_tensor(A.reshape(-1)); lp0 = torch.as_tensor(LP.reshape(-1))
        ad = torch.as_tensor(adv.reshape(-1)); rt = torch.as_tensor(ret.reshape(-1))
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        lr = self.lr0 * (1 - 0.9 * min(1.0, self.ticks / max(total, 1)))
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        stats = []
        n = L * N
        for _ in range(4):
            perm = torch.randperm(n, generator=self.gen)
            for s in range(0, n, 2048):
                idx = perm[s:s + 2048]
                dist, v = self.net(f[idx], mm[idx])
                lp = dist.log_prob(a[idx])
                ratio = torch.exp(lp - lp0[idx])
                pl = -torch.min(ratio * ad[idx], torch.clamp(ratio, 0.8, 1.2) * ad[idx]).mean()
                vl = ((v - rt[idx]) ** 2).mean()
                en = dist.entropy().mean()
                loss = pl + 0.5 * vl - self.ent * en
                self.opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats.append((pl.item(), vl.item(), en.item(), (lp0[idx] - lp).mean().item()))
        s = np.mean(stats, 0)
        return {"policy_loss": s[0], "value_loss": s[1], "entropy": s[2], "approx_kl": s[3], "lr": lr}

    def checkpoint(self, name):
        path = os.path.join(self.run_dir, "checkpoints", name)
        torch.save({"suspicion": self.susp.state_dict(), ("stopper" if self.role == "detector" else "hider"):
                    self.net.state_dict(), "config_yaml": yaml.safe_dump(self.cfg), "ticks": self.ticks,
                    "iteration": self.iteration, "opponents": dict(zip(self.opp_specs, self.opp_p.tolist())),
                    "role": self.role, "seed": self.seed}, path)
        return path

    def train(self, total: int, ckpt_every: int = 250_000):
        self.log(f"macro PPO: role={self.role} N={self.N} L={self.L} budget={total} opponents={len(self.opp_specs)}")
        t0, next_ck = time.time(), ckpt_every
        while self.ticks < total:
            ti = time.time()
            F, MM, A, LP, V, R, D, lv, oc = self.collect()
            st = self.update(F, MM, A, LP, V, R, D, lv, total)
            self.iteration += 1
            rec = {"iteration": self.iteration, "ticks": self.ticks, **st, "episodes": len(oc),
                   "wall_s": round(time.time() - t0, 1), "ticks_per_s": round(self.N * self.L / (time.time() - ti), 1)}
            if oc:
                rec["payoff"] = float(np.mean([o[4] for o in oc]))
                rec["detected"] = float(np.mean([o[1] == "DETECTED" for o in oc]))
                fa = [o[3] for o in oc if o[3] >= 0]
                rec["first_acc_tick"] = float(np.mean(fa)) if fa else None
                rec["by_opp"] = {s: {"n": sum(o[0] == s for o in oc),
                                     "payoff": float(np.mean([o[4] for o in oc if o[0] == s]))}
                                 for s in self.opp_specs if any(o[0] == s for o in oc)}
            with open(self.metrics, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            fat = rec.get("first_acc_tick")
            self.log(f"it {self.iteration:4d} ticks {self.ticks:8d} | payoff {rec.get('payoff', float('nan')):+.3f} "
                     f"det {rec.get('detected', float('nan')):.2f} first_acc {fat if fat is None else round(fat, 1)} | "
                     f"pl {st['policy_loss']:+.3f} vl {st['value_loss']:.3f} ent {st['entropy']:.3f} "
                     f"kl {st['approx_kl']:.4f} | {rec['ticks_per_s']} t/s")
            if self.ticks >= next_ck:
                next_ck += ckpt_every
                self.checkpoint(f"ticks_{self.ticks // 1000:05d}k.pt")
        path = self.checkpoint("final.pt")
        self.log(f"done: {self.ticks} ticks in {time.time() - t0:.1f}s -> {path}")
        return path
