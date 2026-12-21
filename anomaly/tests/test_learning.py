"""Learning-system tests (spec §18, items 15-18) and a CI-sized gate G4 (item 20)."""
import copy

import numpy as np
import pytest
import torch

from anomaly.agents.distributions import FactorizedDetectorDist
from anomaly.agents.league import Pool, weights_hash
from anomaly.agents.models import TorchPolicy, make_net
from anomaly.agents.ppo import gae
from anomaly.config import override
from anomaly.env.game import AnomalyEnv
from anomaly.training.checkpoints import load_checkpoint
from anomaly.training.train import CC, DPOOL, HPOOL, Trainer


def test_factorized_distribution_bruteforce():
    torch.manual_seed(0)
    B = 64
    tl, al, pl = torch.randn(B, 3), torch.randn(B, 30), torch.randn(B, 36)
    mask = torch.rand(B, 67) < 0.5
    mask[:, 0] = True
    mask[:8, 1:31] = False   # accuse fully masked
    mask[8:16, 31:] = False  # pulse fully masked
    d = FactorizedDetectorDist(tl, al, pl, mask)
    full = d.probs_full()
    assert torch.allclose(full.sum(-1), torch.ones(B), atol=1e-5)
    assert (full[~mask] < 1e-6).all()
    for a in range(67):
        act = torch.full((B,), a)
        lp = d.log_prob(act)
        legal = mask[:, a]
        assert torch.allclose(lp[legal].exp(), full[legal, a], atol=1e-5)
    s = d.sample()
    assert mask[torch.arange(B), s].all()
    # stored-mask recompute is bit-identical
    d2 = FactorizedDetectorDist(tl.clone(), al.clone(), pl.clone(), mask.clone())
    assert torch.equal(d.log_prob(s), d2.log_prob(s))


def test_gae_bootstrap():
    r = np.array([[0.0], [1.0], [0.0]], np.float32)
    v = np.array([[0.5], [0.5], [0.5]], np.float32)
    d = np.array([[0.0], [1.0], [0.0]], np.float32)
    adv, ret = gae(r, v, d, np.array([2.0], np.float32), 0.9, 1.0)
    assert np.isclose(ret[1, 0], 1.0)            # terminal -> bootstrap 0
    assert np.isclose(ret[2, 0], 0.9 * 2.0)      # rollout boundary -> V(s_next)
    assert np.isclose(ret[0, 0], 0.9 * 1.0)


@pytest.fixture
def tiny_cfg(cfg):
    return override(cfg, **{"train.n_envs": 4, "train.rollout_len": 64, "train.minibatch": 64, "train.epochs": 2,
                            "train.snapshot_every_ticks": 256, "train.eval_every_ticks": 10**9})


def test_ppo_iteration_and_pool_immutability(tiny_cfg, tmp_path):
    tr = Trainer(tiny_cfg, 3, str(tmp_path), mode="league", log=lambda *_: None)
    tr.pool_h.push(tr.H, 0); tr.pool_d.push(tr.D, 0)
    hashes = tr.pool_h.hashes() + tr.pool_d.hashes()
    h0, d0 = weights_hash(tr.H), weights_hash(tr.D)
    tr.train(2 * 4 * 64)
    assert weights_hash(tr.H) != h0 and weights_hash(tr.D) != d0
    assert tr.pool_h.hashes()[: 1] + tr.pool_d.hashes()[: 1] == [hashes[0], hashes[1]]
    import json
    recs = [json.loads(l) for l in open(tmp_path / "metrics.jsonl")]
    it = [r for r in recs if r["type"] == "iter"]
    for r in it:
        for role in ("hider", "detector"):
            for k in ("policy_loss", "value_loss", "grad_norm"):
                assert np.isfinite(r[role][k])


def test_frozen_transitions_excluded(tiny_cfg, tmp_path):
    tr = Trainer(tiny_cfg, 4, str(tmp_path), mode="league", log=lambda *_: None)
    tr.pool_h.push(tr.H, 0); tr.pool_d.push(tr.D, 0)
    tr.cur_obs = None
    del tr.cur_obs
    tr.matchup = [CC] * tr.N
    buf, dones, last, outcomes = tr.collect()
    # rebuild per-step matchup ids from learn flags: hider learns unless Hpool_vs_d, detector unless h_vs_Dpool
    assert len(tr.groups) == 1  # single crowd size: one group of all envs
    bH, bD = buf["hider"][0], buf["detector"][0]
    assert not (~bH["learn"] & ~bD["learn"]).any()
    bh = tr._batch(bH, dones, last["hider"][0])
    assert len(bh["action"]) == int(bH["learn"].sum())


def test_observe_bias_init(cfg, geom):
    torch.manual_seed(0)
    dp = TorchPolicy(make_net("detector", geom), "detector")
    from anomaly.agents.baselines import make_baseline
    hp = make_baseline("greedy", "hider", cfg, geom)
    env = AnomalyEnv(cfg, geom)
    accs = []
    for s in range(100):
        obs, _ = env.reset(s)
        hp.reset(env.world.rng.policy_H); dp.reset(env.world.rng.policy_D)
        while True:
            obs, r, term, *_ = env.step({"hider": hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"]),
                                         "detector": dp.act(obs["detector"]["observation"],
                                                            obs["detector"]["action_mask"])})
            if term["hider"]:
                break
        accs.append(env.world.n_accusations)
    assert np.mean(accs) < 3


def test_checkpoint_resume(tiny_cfg, tmp_path):
    tr = Trainer(tiny_cfg, 5, str(tmp_path), mode="league", log=lambda *_: None)
    path = tr.train(3 * 4 * 64)
    ck = load_checkpoint(path)
    tr2 = Trainer(tiny_cfg, 5, str(tmp_path / "r"), mode="league", init=path, log=lambda *_: None)
    assert tr2.iteration == tr.iteration and tr2.ticks == tr.ticks and tr2.ep_counter == tr.ep_counter
    assert weights_hash(tr2.H) == weights_hash(tr.H) and weights_hash(tr2.D) == weights_hash(tr.D)
    assert tr2.pool_h.hashes() == tr.pool_h.hashes() and len(tr2.pool_d) == len(tr.pool_d)
    assert tr2.rng.random() == copy.deepcopy(tr.rng).random()
    assert tr2.opt_h.state_dict()["state"].keys() == tr.opt_h.state_dict()["state"].keys()


def test_pool_retention():
    p = Pool(size=20)
    net = torch.nn.Linear(1, 1)
    for k in range(60):
        p.push(net, k * 100)
    ticks = [e["tick"] for e in p.entries]
    assert len(ticks) == 20 and ticks[0] == 0 and ticks[-5:] == [5500, 5600, 5700, 5800, 5900]


def test_gate_g4_chance_reference(cfg):
    from anomaly.evaluation.evaluate import evaluate, summarize
    s = summarize(evaluate(cfg, "npc_clone", "random", range(10000, 12000)))
    p, lo, hi = s["P_detected"]
    assert lo <= 0.10 <= hi
