"""Concurrent IPPO + league training (spec §13)."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from ..agents.baselines import make_baseline
from ..agents.league import Pool
from ..agents.models import make_net, nav_enabled, stack_np, upgrade_state_dict
from ..agents.ppo import gae, ppo_update
from ..config import config_hash
from ..env.crowd import config_for_dots, crowd_sizes
from ..env.game import AnomalyEnv
from ..env.geometry import Geometry
from ..evaluation.evaluate import replay_rules
from ..replay.recorder import ReplayRecorder
from .checkpoints import load_checkpoint, restore_rng, save_checkpoint

CC, HPOOL, DPOOL = "cc", "h_vs_Dpool", "Hpool_vs_d"  # matchup ids
SCRIPT = "Hscript:"  # + baseline name: a scripted Hider (agents/baselines.py) plays; only the Detector learns
FROZEN = "Hfrozen:"  # + index into train.frozen_hiders: a learned Hider loaded from another checkpoint plays (no update)


class Trainer:
    def __init__(self, cfg, seed: int, run_dir: str, mode: str | None = None, init: str | None = None,
                 log=print, freeze: set | None = None):
        self.cfg, self.seed, self.run_dir, self.log = cfg, int(seed), run_dir, log
        self.ct = cfg["train"]
        self.mode = mode or self.ct["mode"]
        self.freeze = set(freeze or ())  # roles kept fixed (best-response training): no PPO update, no pool snapshot
        assert self.freeze <= {"hider", "detector"} and len(self.freeze) < 2, self.freeze
        torch.manual_seed(self.seed)
        self.geom = Geometry(cfg)
        self.nav = nav_enabled(cfg)
        self.H = make_net("hider", self.geom, nav=self.nav, cfg=cfg)
        self.D = make_net("detector", self.geom, cfg=cfg)
        self.opt_h = torch.optim.Adam(self.H.parameters(), lr=self.ct["lr_h"], eps=1e-5)
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=self.ct["lr_d"], eps=1e-5)
        self.pool_h = Pool(int(self.ct["pool_size"]))
        self.pool_d = Pool(int(self.ct["pool_size"]))
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))  # matchup + minibatch RNG
        self.gen = torch.Generator().manual_seed(self.seed)
        self.iteration = 0
        self.ticks = 0
        self.ep_counter = 0
        self.last_snapshot_tick = 0
        self.N, self.L = int(self.ct["n_envs"]), int(self.ct["rollout_len"])
        # Crowd sizes: env i plays sizes[i % len(sizes)] for the whole run. Envs of one size form a group (their
        # observations stack); a single size is one group of all envs, i.e. the original trainer.
        sizes = crowd_sizes(cfg)
        self.env_cfgs = [cfg if len(sizes) == 1 else config_for_dots(cfg, sizes[i % len(sizes)]) for i in range(self.N)]
        self.envs = [AnomalyEnv(c, self.geom) for c in self.env_cfgs]
        self.env_n = [int(c["world"]["n_dots"]) for c in self.env_cfgs]
        self.groups = [[i for i in range(self.N) if self.env_n[i] == n] for n in sorted(set(self.env_n))]
        # train.scripted_hiders: {baseline name: episode fraction}, e.g. {greedy: 0.15}. The rest of the episodes
        # follow train.mode. Keeps a Detector best response from overfitting to one learned Hider.
        sh = self.ct.get("scripted_hiders") or {}
        self.script_names = sorted(sh)
        self.script_p = np.array([float(sh[k]) for k in self.script_names])
        assert self.script_p.sum() <= 1.0 + 1e-9, sh
        self.scripts = [{k: make_baseline(k, "hider", c, self.geom) for k in self.script_names} for c in self.env_cfgs]
        # train.frozen_hiders: {checkpoint path: episode fraction}: extra learned Hiders (e.g. other iterations of a
        # run) that play some episodes with fixed weights. Sorted by path so the matchup draw is order-independent.
        fh = self.ct.get("frozen_hiders") or {}
        self.frozen_paths = sorted(fh)
        self.frozen_p = np.array([float(fh[k]) for k in self.frozen_paths])
        assert self.script_p.sum() + self.frozen_p.sum() <= 1.0 + 1e-9, (sh, fh)
        self.frozen_nets = []
        for fp in self.frozen_paths:
            net = make_net("hider", self.geom, nav=self.nav, cfg=cfg)
            net.load_state_dict(upgrade_state_dict(load_checkpoint(fp)["models"]["hider"]))
            net.eval()
            self.frozen_nets.append(net)
        if init:
            self._load_init(init)
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        self.metrics_path = os.path.join(run_dir, "metrics.jsonl")

    # ------------------------------------------------------------------ init / resume
    def _load_init(self, path):
        ck = load_checkpoint(path)
        reshaped = False  # net surgery (added inputs) changed a parameter shape
        for role, net in (("hider", self.H), ("detector", self.D)):
            if role in ck["models"]:
                sd = upgrade_state_dict(ck["models"][role])
                own = net.state_dict()
                reshaped |= any(k in own and v.shape != own[k].shape for k, v in sd.items() if "static_map" not in k)
                net.load_state_dict(sd)
        if "optims" in ck and "iteration" in ck and ck.get("resume", True) and "pools" in ck and \
                (not self.freeze or ck.get("freeze") == sorted(self.freeze)) and \
                all((__import__("yaml").safe_load(ck["config_yaml"])["train"].get(k) or {}) == (self.ct.get(k) or {})
                    for k in ("scripted_hiders", "frozen_hiders")):  # resume only with the same frozen roles and opponents
            if reshaped:
                self.log("input width changed (net surgery): optimizer state reset, everything else resumed")
            else:
                self.opt_h.load_state_dict(ck["optims"]["hider"])
                self.opt_d.load_state_dict(ck["optims"]["detector"])
            self.iteration, self.ticks = ck["iteration"], ck["ticks"]
            self.ep_counter, self.last_snapshot_tick = ck["episodes"], ck["last_snapshot_tick"]
            self.pool_h.load(ck["pools"]["hider"], lambda: make_net("hider", self.geom, nav=self.nav, cfg=self.cfg))
            self.pool_d.load(ck["pools"]["detector"], lambda: make_net("detector", self.geom, cfg=self.cfg))
            self.rng = restore_rng(ck["rng"])
            self.gen.set_state(ck["torch_gen"])
            self.log(f"resumed from {path} at iteration {self.iteration}, ticks {self.ticks}")
        else:
            self.log(f"initialized weights from {path} (roles: {list(ck['models'])})")

    # ------------------------------------------------------------------ episodes
    def _sample_matchup(self):
        if self.script_names or self.frozen_paths:
            u = self.rng.random()
            names = [SCRIPT + k for k in self.script_names] + [FROZEN + str(j) for j in range(len(self.frozen_paths))]
            c = np.cumsum(np.concatenate([self.script_p, self.frozen_p]))
            if u < c[-1]:
                return names[int(np.searchsorted(c, u, side="right"))], -1
        if self.mode == "pure":
            return CC, -1
        u = self.rng.random()
        mix = self.ct["league_mix"]
        if u < mix[0]:
            return CC, -1
        if u < mix[0] + mix[1]:
            return (HPOOL, self.pool_d.sample(self.rng)) if len(self.pool_d) else (CC, -1)
        return (DPOOL, self.pool_h.sample(self.rng)) if len(self.pool_h) else (CC, -1)

    def _reset_env(self, i):
        seed = self.seed * 1_000_000 + self.ep_counter  # training seeds never overlap val (1e4) / test (2e4)
        self.ep_counter += 1
        obs, _ = self.envs[i].reset(seed)
        self.matchup[i], self.opp[i] = self._sample_matchup()
        if self.matchup[i].startswith(SCRIPT):
            self.scripts[i][self.matchup[i][len(SCRIPT):]].reset(self.envs[i].world.rng.policy_H)
        if i == 0:  # env 0 is recorded for the live viewer (cheap: positions + public events only)
            self.live_rec = ReplayRecorder(config_hash(self.env_cfgs[0]), self.geom, seed,
                                           {"hider": f"live H ({self.matchup[0]})", "detector": "live D"},
                                           replay_rules(self.env_cfgs[0]))
            self.live_rec.start(self.envs[0].world)
        return obs

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        N, L = self.N, self.L
        if not hasattr(self, "cur_obs"):
            self.matchup = [CC] * N
            self.opp = [-1] * N
            self.cur_obs = [self._reset_env(i) for i in range(N)]
        buf = {r: [{"obs": [], "mask": [], "action": np.zeros((L, len(gi)), np.int64),
                    "logp": np.zeros((L, len(gi)), np.float32), "value": np.zeros((L, len(gi)), np.float32),
                    "reward": np.zeros((L, len(gi)), np.float32), "learn": np.zeros((L, len(gi)), bool)}
                   for gi in self.groups] for r in ("hider", "detector")}
        dones = np.zeros((L, N), np.float32)
        rewards = {r: np.zeros((L, N), np.float32) for r in ("hider", "detector")}
        outcomes = []
        for t in range(L):
            acts = {}
            for role, net, pool, opp_tag in (("hider", self.H, self.pool_h, DPOOL), ("detector", self.D, self.pool_d, HPOOL)):
                a_all = np.zeros(N, np.int64)
                for g, gidx in enumerate(self.groups):
                    o_np = stack_np([self.cur_obs[i][role]["observation"] for i in gidx], role)
                    m_np = np.stack([self.cur_obs[i][role]["action_mask"] for i in gidx])
                    o_t = {k: torch.as_tensor(v) for k, v in o_np.items()}
                    m_t = torch.as_tensor(m_np)
                    dist, v = net(o_t, m_t)
                    a = dist.sample(self.gen)
                    lp = dist.log_prob(a)
                    a = a.numpy().copy()
                    # envs (positions within the group) where this role is played by a frozen pool snapshot
                    frozen = [j for j, i in enumerate(gidx) if self.matchup[i] == opp_tag]
                    for k in sorted(set(self.opp[gidx[j]] for j in frozen)):
                        sel = [j for j in frozen if self.opp[gidx[j]] == k]
                        sub = {kk: vv[sel] for kk, vv in o_t.items()}
                        d2, _ = pool.entries[k]["net"](sub, m_t[sel])
                        a[sel] = d2.sample(self.gen).numpy()
                    if role == "hider":
                        for k in range(len(self.frozen_nets)):
                            sel = [j for j, i in enumerate(gidx) if self.matchup[i] == FROZEN + str(k)]
                            if sel:
                                d2, _ = self.frozen_nets[k]({kk: vv[sel] for kk, vv in o_t.items()}, m_t[sel])
                                a[sel] = d2.sample(self.gen).numpy()
                        for j, i in enumerate(gidx):
                            if self.matchup[i].startswith(SCRIPT):
                                ob = self.cur_obs[i]["hider"]
                                a[j] = self.scripts[i][self.matchup[i][len(SCRIPT):]].act(ob["observation"], ob["action_mask"])
                    b = buf[role][g]
                    b["obs"].append(o_np); b["mask"].append(m_np)
                    b["action"][t] = a; b["logp"][t] = lp.numpy(); b["value"][t] = v.numpy()
                    b["learn"][t] = [self.matchup[i] != opp_tag and not (
                        role == "hider" and self.matchup[i].startswith((SCRIPT, FROZEN))) for i in gidx]
                    a_all[gidx] = a
                acts[role] = a_all
            for i, env in enumerate(self.envs):
                t_env = env.world.t
                obs, rew, term, _, info = env.step({"hider": int(acts["hider"][i]), "detector": int(acts["detector"][i])})
                if i == 0:
                    self.live_rec.tick(env.world, t_env)
                rewards["hider"][t, i] = rew["hider"]
                rewards["detector"][t, i] = rew["detector"]
                if term["hider"]:
                    dones[t, i] = 1.0
                    w = env.world
                    outcomes.append((self.matchup[i], w.outcome, w.progress, w.n_accusations, len(w.pub.pulses),
                                     self.env_n[i]))
                    if i == 0:
                        self.live_rec.finish(w)
                        self.live_rec.data["live"] = {"episode": self.ep_counter, "ticks": self.ticks + (t + 1) * N,
                                                      "iteration": self.iteration, "matchup": self.matchup[0]}
                        self.live_episode = self.live_rec.data
                        self._write_live()
                    self.cur_obs[i] = self._reset_env(i)
                else:
                    self.cur_obs[i] = obs
        last = {}
        for role, net in (("hider", self.H), ("detector", self.D)):
            last[role] = []
            for g, gidx in enumerate(self.groups):
                buf[role][g]["reward"] = rewards[role][:, gidx]
                o_t = {k: torch.as_tensor(v) for k, v in
                       stack_np([self.cur_obs[i][role]["observation"] for i in gidx], role).items()}
                m_t = torch.as_tensor(np.stack([self.cur_obs[i][role]["action_mask"] for i in gidx]))
                last[role].append(net(o_t, m_t)[1].numpy())
        self.ticks += N * L
        return buf, dones, last, outcomes

    def _batch(self, b, dones, last_v):
        g = self.ct
        adv, ret = gae(b["reward"], b["value"], dones, last_v, g["gamma"], g["gae_lambda"])
        sel = b["learn"].reshape(-1)
        obs = {k: np.stack([o[k] for o in b["obs"]]).reshape((-1,) + b["obs"][0][k].shape[1:])[sel]
               for k in b["obs"][0]}
        f = lambda x: x.reshape((-1,) + x.shape[2:])[sel]
        return {"obs": obs, "mask": f(np.stack(b["mask"])), "action": f(b["action"]), "logp": f(b["logp"]),
                "value": f(b["value"]), "adv": f(adv), "ret": f(ret)}

    # ------------------------------------------------------------------ main loop
    def lr_at(self, base, total):
        frac = min(1.0, self.ticks / max(total, 1))
        return base * (1 - (1 - self.ct["lr_final_frac"]) * frac)

    def train(self, total_ticks: int, eval_fn=None):
        self.log(f"train: mode={self.mode} N={self.N} L={self.L} budget={total_ticks} ticks "
                 f"config={config_hash(self.cfg)} frozen={sorted(self.freeze) or 'none'}")
        t_start = time.time()
        next_eval = (self.ticks // self.ct["eval_every_ticks"] + 1) * self.ct["eval_every_ticks"]
        try:
            while self.ticks < total_ticks:
                t0 = time.time()
                buf, dones, last, outcomes = self.collect()
                t1 = time.time()
                rec = {"type": "iter", "iteration": self.iteration, "ticks": self.ticks}
                for role, net, opt, lr0 in (("hider", self.H, self.opt_h, self.ct["lr_h"]),
                                            ("detector", self.D, self.opt_d, self.ct["lr_d"])):
                    batch = [self._batch(buf[role][g], dones[:, gidx], last[role][g]) for g, gidx in enumerate(self.groups)]
                    batch = batch[0] if len(batch) == 1 else batch
                    if role in self.freeze:
                        rec[role] = {"frozen": True}
                        continue
                    st = ppo_update(net, opt, batch, self.ct, role, self.lr_at(lr0, total_ticks), self.rng)
                    rec[role] = st
                rec["episodes"] = len(outcomes)
                for mu in (CC, HPOOL, DPOOL, *[SCRIPT + k for k in self.script_names],
                           *[FROZEN + str(j) for j in range(len(self.frozen_paths))]):
                    oc = [o for o in outcomes if o[0] == mu]
                    if oc:
                        rec[f"outcomes_{mu}"] = {
                            "n": len(oc),
                            "extracted": sum(o[1] == "EXTRACTED" for o in oc) / len(oc),
                            "detected": sum(o[1] == "DETECTED" for o in oc) / len(oc),
                            "failed": sum(o[1] == "DEADLINE_MISSION_FAILED" for o in oc) / len(oc),
                            "out_of_guesses": sum(o[1] == "OUT_OF_GUESSES" for o in oc) / len(oc),
                            "mean_progress": float(np.mean([o[2] for o in oc])),
                            "accusations": float(np.mean([o[3] for o in oc])),
                            "pulses": float(np.mean([o[4] for o in oc])),
                        }
                if len(self.groups) > 1:  # current-vs-current outcomes per crowd size
                    rec["cc_by_dots"] = {}
                    for n in sorted(set(self.env_n)):
                        oc = [o for o in outcomes if o[0] == CC and o[5] == n]
                        if oc:
                            rec["cc_by_dots"][str(n)] = {
                                "n": len(oc), "extracted": sum(o[1] == "EXTRACTED" for o in oc) / len(oc),
                                "detected": sum(o[1] == "DETECTED" for o in oc) / len(oc)}
                rec["pool_sizes"] = [len(self.pool_h), len(self.pool_d)]
                rec["time_collect_s"] = round(t1 - t0, 2)
                rec["time_update_s"] = round(time.time() - t1, 2)
                rec["ticks_per_s"] = round(self.N * self.L / (time.time() - t0), 1)
                rec["wall_s"] = round(time.time() - t_start, 1)
                self.iteration += 1
                if self.mode != "pure" and self.ticks - self.last_snapshot_tick >= self.ct["snapshot_every_ticks"]:
                    self.pool_h.push(self.H, self.ticks)
                    self.pool_d.push(self.D, self.ticks)
                    self.last_snapshot_tick = self.ticks
                    rec["snapshot"] = True
                self._write(rec)
                oc = rec.get(f"outcomes_{CC}", {})
                so = [o for o in outcomes if o[0].startswith(SCRIPT)]
                scr = f" script det {sum(o[1] == 'DETECTED' for o in so) / len(so):.2f}" if so else ""
                fo = [o for o in outcomes if o[0].startswith(FROZEN)]
                scr += f" frozenH det {sum(o[1] == 'DETECTED' for o in fo) / len(fo):.2f}" if fo else ""
                self.log(f"it {self.iteration:4d} ticks {self.ticks:8d} | cc ext {oc.get('extracted', float('nan')):.2f} "
                         f"det {oc.get('detected', float('nan')):.2f} prog {oc.get('mean_progress', float('nan')):.2f}{scr} | "
                         f"H pl {rec['hider'].get('policy_loss', 0):+.3f} ent {rec['hider'].get('entropy', 0):.2f} "
                         f"kl {rec['hider'].get('approx_kl', 0):.4f} | D pl {rec['detector'].get('policy_loss', 0):+.3f} "
                         f"entT {rec['detector'].get('entropy_type', 0):.3f} | {rec['ticks_per_s']} t/s")
                if self.ticks >= next_eval:
                    next_eval += self.ct["eval_every_ticks"]
                    self.checkpoint(f"iter_{self.iteration:05d}.pt")
                    if eval_fn:
                        self._write({"type": "eval", "iteration": self.iteration, "ticks": self.ticks,
                                     **eval_fn(self.checkpoint("latest.pt"))})
        except KeyboardInterrupt:
            self.log("interrupted: writing resumable checkpoint")
            self.checkpoint("interrupted.pt")
            raise
        path = self.checkpoint("final.pt")
        self.log(f"done: {self.ticks} ticks in {time.time() - t_start:.1f}s -> {path}")
        return path

    def checkpoint(self, name):
        path = os.path.join(self.run_dir, "checkpoints", name)
        save_checkpoint(path, self)
        return path

    def _write_live(self):
        ep = getattr(self, "live_episode", None)
        if ep is None:
            return
        path = os.path.join(self.run_dir, "live.json")
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(ep, f, separators=(",", ":"))
        except OSError:
            return
        # On Windows the replace fails while a reader (the viewer's HTTP server) has live.json open.
        # Live output is best-effort and must never stop training (crash in log.md 2026-12-20).
        for _ in range(5):
            try:
                os.replace(path + ".tmp", path)
                return
            except PermissionError:
                time.sleep(0.05)

    def _write(self, rec):
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
