"""Deceptive scripted Hiders, frozen learned Hider pool and first-accusation metrics (log.md 2026-12-22)."""
import copy

import numpy as np
import torch

from anomaly.agents.baselines import DECEPTIVE_HIDERS, Policy, make_baseline
from anomaly.config import load_config
from anomaly.env.crowd import config_for_dots
from anomaly.env.game import AnomalyEnv
from anomaly.env.geometry import Geometry
from anomaly.env.world import DEADLINE, DETECTED, EXTRACTED
from anomaly.evaluation.evaluate import run_episode, summarize


def _cfg(n=7):
    return config_for_dots(load_config("configs/mobile_plaza.yaml"), n)


def test_deceptive_hiders_complete_the_mission_and_are_deterministic():
    cfg = _cfg()
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom)
    for name in sorted(DECEPTIVE_HIDERS):
        outs = []
        for seed in range(10000, 10030):
            r1 = run_episode(env, make_baseline(name, "hider", cfg, geom), make_baseline("passive", "detector", cfg, geom), seed)
            r2 = run_episode(env, make_baseline(name, "hider", cfg, geom), make_baseline("passive", "detector", cfg, geom), seed)
            assert r1 == r2, name  # same seed -> same episode
            outs.append(r1["outcome"])
        assert sum(o == EXTRACTED for o in outs) >= 27, (name, outs)  # deadline guard keeps the mission feasible


def test_deceptive_hiders_do_not_walk_straight():
    """Mean ticks to finish the mission is clearly above greedy's (they spend time blending in)."""
    cfg = _cfg()
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom)
    det = make_baseline("passive", "detector", cfg, geom)

    def t_c(name):
        return np.mean([run_episode(env, make_baseline(name, "hider", cfg, geom), det, s)["t_c"]
                        for s in range(10000, 10020)])
    g = t_c("greedy")
    for name in sorted(DECEPTIVE_HIDERS):
        assert t_c(name) > 1.3 * g, name


class _AccuseAt(Policy):
    role = "detector"

    def __init__(self, t, slot):
        self.t, self.slot, self.k = t, slot, 0

    def act(self, obs, mask):
        self.k += 1
        return 1 + self.slot if self.k == self.t + 1 and mask[1 + self.slot] else 0


def test_first_accusation_metrics():
    cfg = _cfg(5)
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom)
    env.reset(10000)
    hs = env.world.hider_slot
    r = run_episode(env, make_baseline("greedy", "hider", cfg, geom), _AccuseAt(4, hs), 10000)
    assert r["outcome"] == DETECTED and r["first_acc_tick"] == 4 and r["first_acc_correct"]
    assert r["first_acc_progress"] == 0
    wrong = (hs + 1) % 5
    r2 = run_episode(env, make_baseline("greedy", "hider", cfg, geom), _AccuseAt(4, wrong), 10000)
    assert r2["first_acc_tick"] == 4 and not r2["first_acc_correct"]
    r3 = run_episode(env, make_baseline("greedy", "hider", cfg, geom), make_baseline("passive", "detector", cfg, geom), 10000)
    assert r3["first_acc_tick"] == -1 and r3["outcome"] in (EXTRACTED, DEADLINE)
    s = summarize([r, r2, r3])
    assert s["P_first_accusation_correct"][0] == 0.5 and s["first_accusation_tick_mean"] == 4.0
    assert s["P_first_accusation_before_any_credit"] == 1.0


def test_frozen_hider_pool_plays_and_is_not_trained(tmp_path):
    from anomaly.training.train import FROZEN, Trainer
    cfg = copy.deepcopy(load_config("configs/mobile_plaza.yaml"))
    cfg["world"]["n_dots_choices"] = [3]
    cfg["train"].update(n_envs=4, rollout_len=32, minibatch=64, epochs=1)
    src = Trainer(cfg, 1, str(tmp_path / "src"), log=lambda m: None)
    p = src.checkpoint("h.pt")
    cfg["train"]["frozen_hiders"] = {p: 1.0}
    tr = Trainer(cfg, 2, str(tmp_path / "run"), freeze={"hider"}, init=p, log=lambda m: None)
    assert all(torch.equal(a, b) for a, b in zip(tr.frozen_nets[0].state_dict().values(), src.H.state_dict().values()))
    buf, dones, last, outcomes = tr.collect()
    assert all(m == FROZEN + "0" for m in tr.matchup)
    assert not any(b["learn"].any() for b in buf["hider"])
    assert all(b["learn"].all() for b in buf["detector"])
    f0 = {k: v.clone() for k, v in tr.frozen_nets[0].state_dict().items()}
    tr.train(2 * 4 * 32)
    assert all(torch.equal(f0[k], v) for k, v in tr.frozen_nets[0].state_dict().items())


def test_pool_config_loads_every_opponent():
    cfg = load_config("configs/mobile_plaza_pool.yaml")
    t = cfg["train"]
    assert cfg["detector"]["last_miss_ends"] is True
    assert sum(t["scripted_hiders"].values()) + sum(t["frozen_hiders"].values()) < 1.0  # rest: the frozen web Hider
    geom = Geometry(cfg)
    for name in t["scripted_hiders"]:
        make_baseline(name, "hider", cfg, geom)
    for held_out in ("shadow", "bv0.5", "visitor_clone"):
        assert held_out not in t["scripted_hiders"]
