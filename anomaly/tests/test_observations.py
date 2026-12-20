"""Observation and information-boundary tests (spec §18, items 10-14)."""
import copy

import numpy as np
import torch

from anomaly.agents.baselines import make_baseline
from anomaly.agents.models import TorchPolicy, collate, make_net
from anomaly.env.game import AnomalyEnv
from anomaly.env.observations import rebuild_public_obs
from anomaly.env.world import World


def test_shapes_dtypes_ranges(cfg, geom):
    env = AnomalyEnv(cfg, geom)
    obs, _ = env.reset(1)
    od = obs["detector"]["observation"]
    oh = obs["hider"]["observation"]
    shapes = {"hist_fine": (30, 16, 3), "hist_coarse": (30, 16, 3), "slot_summary": (30, 24), "cleared": (30,),
              "last_wrong_accuse": (30,), "static_map": (7, 18, 24), "scalars": (9,)}
    for k, s in shapes.items():
        assert od[k].shape == s and od[k].dtype == np.float32, k
    priv = {"own_slot": (30,), "mission": (3, 6), "progress": (4,), "dwell_ctr": (1,), "extract_left": (1,)}
    for k, s in priv.items():
        assert oh[k].shape == s and k not in od
    assert obs["detector"]["action_mask"].shape == (67,) and obs["hider"]["action_mask"].shape == (9,)
    # padding at t=0: only the newest fine column is valid, coarse is empty
    assert (od["hist_fine"][:, :-1, 2] == 0).all() and (od["hist_fine"][:, -1, 2] == 1).all()
    assert (od["hist_coarse"] == 0).all()
    for t in range(40):
        obs, *_ = env.step({"hider": 0, "detector": 0})
        for k, v in obs["detector"]["observation"].items():
            assert v.min() >= 0 and v.max() <= 1, k
    od = obs["detector"]["observation"]
    assert od["hist_coarse"][:, -1, 2].all()  # t=40: tick 24 valid
    assert (od["hist_coarse"][:, :9, 2] == 0).all() and od["hist_coarse"][:, 9, 2].all()  # ticks -4.. invalid, 0 valid


def _play_and_check(cfg, geom, seed, check_ticks):
    env = AnomalyEnv(cfg, geom)
    hp = make_baseline("greedy", "hider", cfg, geom)
    dp = make_baseline("heuristic", "detector", cfg, geom)
    obs, _ = env.reset(seed)
    w = env.world
    hp.reset(w.rng.policy_H); dp.reset(w.rng.policy_D)
    positions = [w.pos.copy()]
    live = {}
    while True:
        if w.t in check_ticks:
            live[w.t] = (copy.deepcopy(obs["detector"]["observation"]), obs["detector"]["action_mask"].copy())
        a_h = hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"])
        a_d = dp.act(obs["detector"]["observation"], obs["detector"]["action_mask"])
        obs, r, term, *_ = env.step({"hider": a_h, "detector": a_d})
        positions.append(w.pos.copy())
        if term["hider"]:
            break
    pulse_log = [(e["t"], e["center"]) for e in w.events if e["type"] == "pulse"]
    acc_log = [(e["t"], e["slot"]) for e in w.events if e["type"] == "accuse_wrong"]
    for t, (o_live, m_live) in live.items():
        o_re, m_re = rebuild_public_obs(cfg, geom, np.stack(positions), pulse_log, acc_log, t)
        for k in o_live:
            assert np.array_equal(o_live[k], o_re[k]), (seed, t, k)
        assert np.array_equal(m_live, m_re)
    return len(live)


def test_rebuild_public_obs_bit_exact(cfg, geom):
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(50):
        checked += _play_and_check(cfg, geom, 500 + seed, set(rng.integers(0, 120, 3).tolist()) | {0})
    assert checked > 100


def test_private_swap_invariance(cfg, geom):
    w = World(cfg, geom).reset(77)
    for t in range(30):
        w.step(0, 31 if t == 5 else (1 + (w.hider_slot + 1) % 30 if t == 9 else 0))
    _, od = w.observations()
    m = w.detector_mask()
    rng = np.random.default_rng(1)
    for _ in range(10):
        w2 = copy.deepcopy(w)
        w2.hider_slot = int(rng.integers(30))
        w2.mission = [int(x) for x in rng.choice(6, 3, replace=False)]
        w2.progress = int(rng.integers(4)); w2.dwell_ctr = int(rng.integers(3)); w2.t_c = int(rng.integers(-1, 30))
        for st in w2.npcs.values():
            st.pause_p = float(rng.random()); st.archetype = str(rng.choice(["wanderer", "visitor", "follower"]))
            st.startle_remaining = int(rng.integers(5)); st.target = int(rng.integers(6))
        w2.rng.npc = [np.random.default_rng(int(rng.integers(1e9))) for _ in range(30)]
        _, od2 = w2.observations()
        for k in od:
            assert np.array_equal(od[k], od2[k]), k
        assert np.array_equal(m, w2.detector_mask())


def test_detector_permutation_equivariance(cfg, geom):
    torch.manual_seed(0)
    net = make_net("detector", geom)
    for p in net.parameters():  # non-trivial weights
        torch.nn.init.normal_(p, std=0.1)
    env = AnomalyEnv(cfg, geom)
    obs, _ = env.reset(3)
    for _ in range(25):
        obs, *_ = env.step({"hider": 0, "detector": 0})
    o = obs["detector"]["observation"]
    perm = np.random.default_rng(0).permutation(30)
    o2 = dict(o)
    for k in ["hist_fine", "hist_coarse", "slot_summary", "cleared", "last_wrong_accuse"]:
        o2[k] = o[k][perm]
    m = obs["detector"]["action_mask"]
    m2 = m.copy(); m2[1:31] = m[1:31][perm]
    with torch.no_grad():
        d1, v1 = net(collate([o], "detector"), torch.as_tensor(m).unsqueeze(0))
        d2, v2 = net(collate([o2], "detector"), torch.as_tensor(m2).unsqueeze(0))
    assert torch.allclose(d1.acc.logits[0][perm], d2.acc.logits[0], atol=1e-5)
    assert torch.allclose(d1.type.logits, d2.type.logits, atol=1e-5)
    assert torch.allclose(d1.pul.logits, d2.pul.logits, atol=1e-5)
    assert torch.allclose(v1, v2, atol=1e-5)


def test_masks_never_empty_and_policies_respect_masks(cfg, geom):
    env = AnomalyEnv(cfg, geom)
    torch.manual_seed(0)
    hn, dn = make_net("hider", geom), make_net("detector", geom)
    with torch.no_grad():  # make the detector trigger-happy so accuse/pulse masks are exercised
        dn.type_head.bias.copy_(torch.log(torch.tensor([0.4, 0.3, 0.3])))
    hp, dp = TorchPolicy(hn, "hider"), TorchPolicy(dn, "detector")
    steps, seed = 0, 0
    while steps < 10000:
        obs, _ = env.reset(9000 + seed)
        seed += 1
        hp.reset(env.world.rng.policy_H); dp.reset(env.world.rng.policy_D)
        while True:
            mh, md = obs["hider"]["action_mask"], obs["detector"]["action_mask"]
            assert mh.any() and md.any() and mh[0] and md[0]
            ah = hp.act(obs["hider"]["observation"], mh)
            ad = dp.act(obs["detector"]["observation"], md)
            assert mh[ah] and md[ad]
            obs, r, term, *_ = env.step({"hider": ah, "detector": ad})  # dev mode raises on invalid
            steps += 1
            if term["hider"]:
                break


def test_nav_feature_shortest_path_and_privacy(cfg, geom):
    from anomaly.env.geometry import MOVES
    from anomaly.env.observations import nav_feature
    for seed in range(20):
        w = World(cfg, geom).reset(seed)
        oh, od = w.observations()
        assert "nav" not in od and oh["nav"].shape == (10,)
        x, y = w.pos[w.hider_slot]
        dmap = geom.station_dist[w.mission[0]]
        flagged = np.flatnonzero(oh["nav"][:9])
        assert len(flagged) >= 1
        for a in flagged:
            assert dmap[y + MOVES[a][1], x + MOVES[a][0]] == dmap[y, x] - 1
        assert np.isclose(oh["nav"][9], min(dmap[y, x] / 40, 1))
    assert not nav_feature(geom, (3, 3), [0, 1, 2], 3).any()
    on = nav_feature(geom, geom.stations[1], [0, 1, 2], 1)
    assert on[0] == 1 and on[1:].sum() == 0
