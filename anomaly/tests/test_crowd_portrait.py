"""Portrait mobile map + mixed crowd sizes (configs/mobile.yaml, log.md 2026-12-21)."""
import copy

import numpy as np
import pytest
import torch

from anomaly.agents.league import weights_hash
from anomaly.agents.models import TorchPolicy, collate, make_net
from anomaly.agents.ppo import ppo_update
from anomaly.config import load_config, override
from anomaly.env.crowd import config_for_dots, crowd_sizes, guesses_for
from anomaly.env.game import AnomalyEnv
from anomaly.env.geometry import Geometry
from anomaly.training.checkpoints import load_checkpoint
from anomaly.training.train import Trainer


@pytest.fixture(scope="module")
def pcfg():
    return load_config("configs/mobile.yaml")


def test_default_pulse_centers_unchanged(cfg, geom):
    # spec §8.4 formula j = 6r + c -> (4c+1, 3r+1) is still the default
    exp = [(4 * c + 1, 3 * r + 1) for r in range(6) for c in range(6)]
    assert geom.pulse_centers.tolist() == [list(e) for e in exp]


def test_portrait_geometry(pcfg):
    g = Geometry(pcfg)
    assert (g.W, g.H) == (10, 18) and g.H > g.W
    # point symmetry (x, y) -> (W-1-x, H-1-y): no station or corner is favoured
    assert (g.free == g.free[::-1, ::-1]).all()
    st = {tuple(s) for s in g.stations.tolist()}
    assert st == {(g.W - 1 - x, g.H - 1 - y) for x, y in st}
    assert len(g.pulse_centers) == 36  # same Detector head width as the default grid
    assert (g.station_dist[:, g.free] < 10**6).all()  # every free cell reaches every station
    cov = np.zeros((g.H, g.W), bool)
    r = g.pulse_radius
    for cx, cy in g.pulse_centers:
        cov[max(0, cy - r): cy + r + 1, max(0, cx - r): cx + r + 1] = True
    assert cov[g.free].all()


def test_config_for_dots(pcfg):
    assert crowd_sizes(pcfg) == list(range(3, 12))
    for n in crowd_sizes(pcfg):
        c = config_for_dots(pcfg, n)
        assert c["world"]["n_dots"] == n and "n_dots_choices" not in c["world"]
        assert c["detector"]["guesses"] == guesses_for(n)
        assert c["npc"]["archetype_sampling"] == "binomial"
    assert pcfg["world"]["n_dots_choices"]  # input not mutated
    assert [guesses_for(n) for n in range(3, 12)] == [1, 2, 2, 2, 3, 3, 3, 3, 4]


def test_detector_net_any_crowd_size(pcfg):
    g = Geometry(pcfg)
    torch.manual_seed(0)
    D = make_net("detector", g, cfg=pcfg)  # built for the base size (5)
    for n in (3, 8, 11):
        env = AnomalyEnv(config_for_dots(pcfg, n), g)
        obs, _ = env.reset(7)
        o, m = obs["detector"]["observation"], obs["detector"]["action_mask"]
        dist, v = D(collate([o], "detector"), torch.as_tensor(m)[None])
        p = dist.probs_full()[0]
        assert p.shape[0] == len(m) and torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-5)
        assert (p[~torch.as_tensor(m)] < 1e-6).all()
        a = int(dist.sample()[0])
        assert m[a]
        env.step({"hider": 0, "detector": a})


def test_weights_load_across_maps(pcfg, tmp_path):
    """An easy-stage checkpoint (default 24x18 map) loads on the portrait map; the map buffer follows the new config."""
    ecfg = load_config("configs/easy.yaml")
    tr = Trainer(override(ecfg, **{"train.n_envs": 2, "train.rollout_len": 16}), 1, str(tmp_path), log=lambda *_: None)
    path = tr.checkpoint("x.pt")
    for role in ("hider", "detector"):
        pol = TorchPolicy.from_checkpoint(path, role, pcfg)
        assert tuple(pol.net.enc.static_map.shape[-2:]) == (18, 10)
    tr2 = Trainer(override(pcfg, **{"train.n_envs": 9, "train.rollout_len": 16}), 1, str(tmp_path / "p"), init=path,
                  log=lambda *_: None)
    new = tr2.H.state_dict()
    sd = {k: v for k, v in tr.H.state_dict().items() if "static_map" not in k and k != "enc.ent.0.weight"}
    assert all(torch.equal(v, new[k]) for k, v in sd.items())
    w_old, w_new = tr.H.state_dict()["enc.ent.0.weight"], new["enc.ent.0.weight"]  # +2 visit-stat columns at 120
    assert torch.equal(w_new[:, :120], w_old[:, :120]) and torch.equal(w_new[:, 122:], w_old[:, 120:])
    assert not w_new[:, 120:122].any()


def test_grouped_ppo_single_group_is_identity(pcfg):
    """ppo_update([b]) == ppo_update(b): a one-element group list is the original update."""
    g = Geometry(pcfg)
    c = config_for_dots(pcfg, 4)
    env = AnomalyEnv(c, g)
    obs_l, mask_l = [], []
    for s in range(3):
        obs, _ = env.reset(s)
        for _ in range(40):
            obs_l.append(obs["hider"]["observation"]); mask_l.append(obs["hider"]["action_mask"])
            obs, *_ = env.step({"hider": int(np.flatnonzero(obs["hider"]["action_mask"])[-1]), "detector": 0})
    M = len(obs_l)
    rng = np.random.default_rng(0)
    b = {"obs": {k: v.numpy() for k, v in collate(obs_l, "hider").items()}, "mask": np.stack(mask_l),
         "action": np.array([int(np.flatnonzero(m)[0]) for m in mask_l]), "logp": np.full(M, -2.0, np.float32),
         "value": rng.normal(size=M).astype(np.float32), "adv": rng.normal(size=M).astype(np.float32),
         "ret": rng.normal(size=M).astype(np.float32)}
    hashes = []
    for batch in (b, [b]):
        torch.manual_seed(0)
        net = make_net("hider", g, cfg=c)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        ppo_update(net, opt, batch, {**pcfg["train"], "minibatch": 32, "target_kl": 1e9}, "hider", 1e-3,
                   np.random.default_rng(1))
        hashes.append(weights_hash(net))
    assert hashes[0] == hashes[1]


def test_mixed_crowd_training(pcfg, tmp_path):
    tc = override(pcfg, **{"train.n_envs": 9, "train.rollout_len": 48, "train.minibatch": 64, "train.epochs": 1,
                           "train.snapshot_every_ticks": 400, "train.eval_every_ticks": 10**9})
    tr = Trainer(tc, 2, str(tmp_path), mode="league", log=lambda *_: None)
    assert [len(gr) for gr in tr.groups] == [1] * 9 and sorted(tr.env_n) == list(range(3, 12))
    h0 = weights_hash(tr.H)
    path = tr.train(2 * 9 * 48)
    assert weights_hash(tr.H) != h0
    import json
    it = [json.loads(l) for l in open(tmp_path / "metrics.jsonl") if '"iter"' in l]
    for r in it:
        assert r["hider"]["transitions"] > 0 and np.isfinite(r["hider"]["policy_loss"])
        assert np.isfinite(r["detector"]["policy_loss"])
    # deterministic: same seed, same weights
    tr2 = Trainer(tc, 2, str(tmp_path / "b"), mode="league", log=lambda *_: None)
    tr2.train(2 * 9 * 48)
    assert weights_hash(tr2.H) == weights_hash(tr.H) and weights_hash(tr2.D) == weights_hash(tr.D)
    ck = load_checkpoint(path)
    assert ck["ticks"] == tr.ticks


def test_visit_stats_features(cfg, pcfg):
    from anomaly.env.observations import N_SUMMARY, summary_width
    assert summary_width(cfg) == N_SUMMARY  # spec observation unchanged
    assert summary_width(pcfg) == N_SUMMARY + 2
    g = Geometry(pcfg)
    env = AnomalyEnv(config_for_dots(pcfg, 7), g)
    obs, _ = env.reset(3)
    for _ in range(120):
        obs, _, term, *_ = env.step({"hider": int(np.flatnonzero(obs["hider"]["action_mask"])[-1]), "detector": 0})
        if term["hider"]:
            break
    s = obs["detector"]["observation"]["slot_summary"]
    vc = env.world.pub.tracker.visit_count
    assert s.shape == (7, N_SUMMARY + 2)
    assert np.allclose(s[:, 24], np.minimum(vc.sum(1) / 12, 1)) and np.allclose(s[:, 25], (vc > 0).sum(1) / 6)
    assert vc.sum() > 0  # someone visited a station in 120 ticks
    assert np.array_equal(s, obs["hider"]["observation"]["slot_summary"])  # same public data for both roles


def test_net_surgery_preserves_policy(pcfg, tmp_path):
    """Old weights (no visit stats) loaded into the wider net give the same action distribution."""
    old_cfg = copy.deepcopy(pcfg)
    old_cfg["obs"] = {"visit_stats": False}
    g = Geometry(pcfg)
    env = AnomalyEnv(config_for_dots(pcfg, 6), g)
    obs, _ = env.reset(5)
    for _ in range(60):
        obs, *_ = env.step({"hider": int(np.flatnonzero(obs["hider"]["action_mask"])[0]), "detector": 0})
    for role in ("hider", "detector"):
        torch.manual_seed(1)
        old = make_net(role, g, cfg=old_cfg)
        new = make_net(role, g, cfg=pcfg)
        new.load_state_dict(old.state_dict())
        o, m = obs[role]["observation"], torch.as_tensor(obs[role]["action_mask"])[None]
        o_old = dict(o, slot_summary=o["slot_summary"][:, :24])
        d_old, v_old = old(collate([o_old], role), m)
        d_new, v_new = new(collate([o], role), m)
        p_old = d_old.logp_all if role == "hider" else torch.log(d_old.probs_full() + 1e-12)
        p_new = d_new.logp_all if role == "hider" else torch.log(d_new.probs_full() + 1e-12)
        assert torch.allclose(p_old, p_new, atol=1e-5) and torch.allclose(v_old, v_new, atol=1e-5)


def test_mobile_short_extraction(pcfg):
    """mobile.yaml: the Hider escapes 5 ticks after completing its mission (greedy vs passive always does)."""
    assert pcfg["mission"]["extraction_ticks"] == 5
    from anomaly.agents.baselines import make_baseline
    from anomaly.env.world import EXTRACTED
    c = config_for_dots(pcfg, 5)
    g = Geometry(c)
    env = AnomalyEnv(c, g)
    hp = make_baseline("greedy", "hider", c, g)
    for seed in range(5):
        obs, _ = env.reset(seed)
        hp.reset(env.world.rng.policy_H)
        while True:
            obs, _, term, *_ = env.step({"hider": hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"]),
                                         "detector": 0})
            if term["hider"]:
                break
        w = env.world
        assert w.outcome == EXTRACTED and w.terminal_tick - w.t_c == 5, (w.terminal_tick, w.t_c)
