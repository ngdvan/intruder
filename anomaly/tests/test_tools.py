"""Easy-curriculum config and the extra Detector tools (pull pulse, tracking)."""
import numpy as np
import pytest
import torch

from anomaly.agents.distributions import FactorizedDetectorDist
from anomaly.agents.models import TorchPolicy, collate, make_net
from anomaly.config import load_config
from anomaly.env.actions import ACCUSE, OBSERVE, PULL, PUSH, TRACK, DetectorActions
from anomaly.env.game import AnomalyEnv
from anomaly.env.geometry import Geometry
from anomaly.env.observations import rebuild_public_obs
from anomaly.env.world import World


@pytest.fixture(scope="module")
def ecfg():
    return load_config("configs/easy.yaml")


@pytest.fixture(scope="module")
def egeom(ecfg):
    return Geometry(ecfg)


def test_layout(ecfg, cfg):
    a = DetectorActions(ecfg)
    assert a.size == 1 + 5 + 36 + 36 + 5
    for kind, arg in [(OBSERVE, None), (ACCUSE, 4), (PUSH, 0), (PULL, 35), (TRACK, 2)]:
        assert a.decode(a.encode(kind, arg)) == (kind, arg)
    assert DetectorActions(cfg).size == 67  # spec v0.2 layout unchanged


def test_easy_reset(ecfg, egeom):
    w = World(ecfg, egeom).reset(1)
    assert w.pos.shape == (5, 2) and len(w.npc_slots) == 4
    assert all(a in ("wanderer", "visitor", "follower") for a in w.archetype if a)
    oh, od = w.observations()
    assert od["hist_fine"].shape == (5, 16, 3) and od["scalars"].shape == (13,) and od["tracked"].shape == (5,)
    assert w.detector_mask().shape == (83,)


def _parked(w, positions):
    w.pos = np.array(positions, np.int64)
    w.pub.pos_hist[w.pub.t] = w.pos.copy()
    w.brain.propose = lambda st, p, t, rng: 0


def test_pull_moves_dots_closer(ecfg, egeom):
    w = World(ecfg, egeom).reset(2)
    j = 6 * 3 + 1  # center (5,10)
    c = egeom.pulse_centers[j]
    _parked(w, [(8, 10), (5, 13), (2, 7), (20, 2), (20, 16)])
    before = w.pos.copy()
    w.step(0, w.acts.encode(PULL, j))
    d = lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
    for s in range(3):  # three dots within Chebyshev 3 move closer
        assert d(w.pos[s]) < d(before[s])
    assert np.array_equal(w.pos[3:], before[3:])
    assert w.pub.charges == 2 and not w.detector_mask()[w.acts.slice(PUSH)].any()
    assert not w.detector_mask()[w.acts.slice(PULL)].any()  # shared cooldown
    assert w.events[-1]["mode"] == PULL


def test_track_window_and_cooldown(ecfg, egeom):
    w = World(ecfg, egeom).reset(3)
    sl = w.acts.slice(TRACK)
    assert w.detector_mask()[sl].all()
    w.step(0, w.acts.encode(TRACK, 2))
    for k in range(1, 26):
        _, od = w.observations()
        active = k <= 10
        assert (od["tracked"][2] == 1.0) == active, k
        assert od["tracked"].sum() == float(active)
        assert w.detector_mask()[sl].any() == (k >= 25), k
        w.step(0, 0)
    assert w.events[0] == {"t": 0, "type": "track", "slot": 2}


def test_rebuild_with_tools(ecfg, egeom):
    env = AnomalyEnv(ecfg, egeom)
    rng = np.random.default_rng(0)
    for seed in range(15):
        obs, _ = env.reset(seed)
        w = env.world
        positions, live = [w.pos.copy()], {}
        checks = set(rng.integers(0, 100, 4).tolist())
        while True:
            m = obs["detector"]["action_mask"]
            if w.t in checks:
                live[w.t] = ({k: v.copy() for k, v in obs["detector"]["observation"].items()}, m.copy())
            legal = np.flatnonzero(m)
            a_d = int(rng.choice(legal)) if rng.random() < 0.15 else 0
            obs, r, term, *_ = env.step({"hider": 0, "detector": a_d})
            positions.append(w.pos.copy())
            if term["hider"]:
                break
        plog = [(e["t"], e["center"], e.get("mode", PUSH)) for e in w.events if e["type"] == "pulse"]
        alog = [(e["t"], e["slot"]) for e in w.events if e["type"] == "accuse_wrong"]
        tlog = [(e["t"], e["slot"]) for e in w.events if e["type"] == "track"]
        for t, (o, m) in live.items():
            o2, m2 = rebuild_public_obs(ecfg, egeom, np.stack(positions), plog, alog, t, tlog)
            for k in o:
                assert np.array_equal(o[k], o2[k]), (seed, t, k)
            assert np.array_equal(m, m2)


def test_factorized_five_segments():
    torch.manual_seed(1)
    B, sizes = 32, [5, 36, 36, 5]
    tl = torch.randn(B, 5)
    tg = [torch.randn(B, z) for z in sizes]
    mask = torch.rand(B, 83) < 0.5
    mask[:, 0] = True
    mask[:10, 42:78] = False
    d = FactorizedDetectorDist(tl, tg, mask, sizes, 5)
    full = d.probs_full()
    assert torch.allclose(full.sum(-1), torch.ones(B), atol=1e-5) and (full[~mask] < 1e-6).all()
    for a in range(83):
        lp = d.log_prob(torch.full((B,), a))
        ok = mask[:, a]
        assert torch.allclose(lp[ok].exp(), full[ok, a], atol=1e-5)


def test_easy_net_equivariance_and_bias(ecfg, egeom):
    torch.manual_seed(0)
    net = make_net("detector", egeom, cfg=ecfg)
    env = AnomalyEnv(ecfg, egeom)
    obs, _ = env.reset(4)
    with torch.no_grad():
        d, _ = net(collate([obs["detector"]["observation"]], "detector"), torch.as_tensor(obs["detector"]["action_mask"])[None])
    assert abs(float(d.type.logp_all.exp()[0, 0]) - 0.98) < 1e-4
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    env.step({"hider": 0, "detector": env.world.acts.encode(TRACK, 1)})
    obs, *_ = env.step({"hider": 0, "detector": 0})
    o = obs["detector"]["observation"]
    perm = np.array([3, 0, 4, 1, 2])
    o2 = dict(o)
    for k in ["hist_fine", "hist_coarse", "slot_summary", "cleared", "last_wrong_accuse", "tracked"]:
        o2[k] = o[k][perm]
    m = obs["detector"]["action_mask"]
    m2 = m.copy()
    for kind in (ACCUSE, TRACK):
        sl = env.world.acts.slice(kind)
        m2[sl] = m[sl][perm]
    with torch.no_grad():
        d1, _ = net(collate([o], "detector"), torch.as_tensor(m)[None])
        d2, _ = net(collate([o2], "detector"), torch.as_tensor(m2)[None])
    for i in (0, 3):  # accuse and track heads are per-entity
        assert torch.allclose(d1.targets[i].logits[0][perm], d2.targets[i].logits[0], atol=1e-5)


def test_policies_respect_easy_masks(ecfg, egeom):
    env = AnomalyEnv(ecfg, egeom)
    dn = make_net("detector", egeom, cfg=ecfg)
    with torch.no_grad():
        dn.type_head.bias.copy_(torch.log(torch.tensor([0.4, 0.15, 0.15, 0.15, 0.15])))
    hp = TorchPolicy(make_net("hider", egeom, cfg=ecfg), "hider")
    dp = TorchPolicy(dn, "detector")
    for s in range(20):
        obs, _ = env.reset(s)
        hp.reset(env.world.rng.policy_H); dp.reset(env.world.rng.policy_D)
        while True:
            ah = hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"])
            ad = dp.act(obs["detector"]["observation"], obs["detector"]["action_mask"])
            assert obs["detector"]["action_mask"][ad]
            obs, r, term, *_ = env.step({"hider": ah, "detector": ad})
            if term["hider"]:
                break
