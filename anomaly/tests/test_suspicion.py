"""Simple tool set config, suspicion-model Detector, crowd-size evaluation (log.md 2026-12-22)."""
import copy
import inspect

import numpy as np
import torch

from anomaly.config import load_config
from anomaly.env.actions import DetectorActions
from anomaly.env.crowd import config_for_dots
from anomaly.env.game import AnomalyEnv
from anomaly.env.geometry import Geometry
from anomaly.evaluation.evaluate import evaluate_crowds, make_policy, run_episode

H114 = "runs/mobile_2500k/checkpoints/iter_00114.pt"


def test_simple_config_only_removes_pull_and_track():
    a = copy.deepcopy(load_config("configs/mobile_plaza.yaml"))
    b = copy.deepcopy(load_config("configs/mobile_plaza_simple.yaml"))
    acts = DetectorActions(b)
    assert not acts.pull and not acts.track
    for c in (a, b):
        c["detector"].pop("pulse_pull"); c["detector"].pop("track")
    assert a == b  # every other rule is identical


def test_learned_hider_plays_the_simple_config_exactly():
    """With no pull / track used, a Hider trained with those tools sees zero-filled inputs: same moves."""
    import os
    if not os.path.exists(H114):
        import pytest
        pytest.skip("web Hider checkpoint not present")
    paths = []
    for name in ("configs/mobile_plaza.yaml", "configs/mobile_plaza_simple.yaml"):
        cfg = config_for_dots(load_config(name), 7)
        geom = Geometry(cfg)
        env = AnomalyEnv(cfg, geom)
        hp = make_policy(H114, "hider", cfg, geom, deterministic=True)
        dp = make_policy("passive", "detector", cfg, geom)
        obs, _ = env.reset(10003)
        hp.reset(env.world.rng.policy_H); dp.reset(env.world.rng.policy_D)
        path = []
        for _ in range(60):
            a = hp.act(obs["hider"]["observation"], obs["hider"]["action_mask"])
            obs, _, term, _, _ = env.step({"hider": a, "detector": 0})
            path.append(env.world.pos.copy())
            if term["hider"]:
                break
        paths.append(np.stack(path))
    assert paths[0].shape == paths[1].shape and (paths[0] == paths[1]).all()


def test_suspicion_detector_code_reads_public_data_only():
    from anomaly.agents import suspicion
    src = inspect.getsource(suspicion)
    for private in (".hider_slot", "hider_slot\"", ".world", ".mission", ".progress", ".archetype", ".npcs",
                    "\"mission\"", "\"progress\"", "own_slot"):
        assert private not in src, private


class _FixedNet(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.z = torch.as_tensor(np.asarray(logits, np.float32))

    def forward(self, o):
        return self.z.unsqueeze(0).expand(o["cleared"].shape[0], -1)


def _obs_and_mask(cfg, geom, seed=10000):
    env = AnomalyEnv(cfg, geom)
    obs, _ = env.reset(seed)
    return env, obs["detector"]["observation"], obs["detector"]["action_mask"]


def test_threshold_rule():
    from anomaly.agents.suspicion import ThresholdDetector
    cfg = config_for_dots(load_config("configs/mobile_plaza_simple.yaml"), 5)  # 2 guesses
    geom = Geometry(cfg)
    acts = DetectorActions(cfg)
    env, o, m = _obs_and_mask(cfg, geom)
    strong = [0, 0, 5, 0, 0]  # p(slot 2) ~ 0.97
    weak = [0, 0, 0.5, 0, 0]  # p(slot 2) ~ 0.29
    d = ThresholdDetector(_FixedNet(strong), cfg, geom, tau=0.6, tau_last=0.99, pulse_from=0)
    assert d.act(o, m) == acts.encode("accuse", 2)
    d = ThresholdDetector(_FixedNet(weak), cfg, geom, tau=0.6, tau_last=0.9, pulse_from=0)
    a = d.act(o, m)
    assert acts.decode(a)[0] == "push"  # not sure enough: pulse
    d = ThresholdDetector(_FixedNet(weak), cfg, geom, tau=0.6, tau_last=0.9, pulse_from=999)
    assert d.act(o, m) == 0  # no pulse yet, no accusation
    # last guess uses tau_last: clear slot 0 by a wrong accusation (slot 0 or 1 is not the Hider)
    w = env.world
    wrong = 0 if w.hider_slot != 0 else 1
    w.step(0, acts.encode("accuse", wrong))
    o2 = w.observations()[1]
    m2 = w.detector_mask()
    d = ThresholdDetector(_FixedNet(strong), cfg, geom, tau=0.6, tau_last=0.99, pulse_from=999)
    assert d.act(o2, m2) == 0  # 0.97 < tau_last with one guess left
    d.tau_last = 0.9
    assert d.act(o2, m2) == acts.encode("accuse", 2)


def test_evaluate_crowds_cycles_every_size():
    cfg = load_config("configs/mobile_plaza_simple.yaml")
    recs = evaluate_crowds(cfg, "greedy", "passive", range(10000, 10018), workers=1)
    sizes = sorted({r["n_dots"] for r in recs})
    assert sizes == [3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert all(r["guesses"] == max(1, min(5, (3 * r["n_dots"] + 9) // 10)) for r in recs)


def test_collect_labels_and_shapes():
    from anomaly.training.suspicion import collect
    cfg = load_config("configs/mobile_plaza_simple.yaml")
    data, info = collect(cfg, {"greedy": 1.0, "npc_clone": 1.0}, 400, seed=2, log=lambda m: None)
    assert info["ticks"] >= 400
    for n, d in data.items():
        if len(d["y"]):
            assert d["slot_summary"].shape[1] == n and (0 <= d["y"]).all() and (d["y"] < n).all()
            assert (d["cleared"] == 0).all()  # the probe Detector never accuses
    data2, _ = collect(cfg, {"greedy": 1.0, "npc_clone": 1.0}, 400, seed=2, log=lambda m: None)
    assert all(np.array_equal(data[n]["hist_fine"], data2[n]["hist_fine"]) for n in data)  # deterministic


def _rand_susp(tmp_path, cfg):
    from anomaly.agents.suspicion import make_suspicion_net
    torch.manual_seed(0)
    net = make_suspicion_net(cfg, Geometry(cfg))
    p = str(tmp_path / "susp.pt")
    torch.save({"model": net.state_dict()}, p)
    return p


def test_macro_ppo_both_roles_and_policies_load(tmp_path):
    from anomaly.agents.suspicion import load_suspicion_net
    from anomaly.training.macro_ppo import MacroPPO
    cfg = load_config("configs/mobile_plaza_simple.yaml")
    geom = Geometry(cfg)
    sp = _rand_susp(tmp_path, cfg)
    susp = load_suspicion_net(sp, cfg, geom)
    tr = MacroPPO(cfg, "detector", susp, {"greedy": 1.0, "npc_clone": 1.0}, 3, str(tmp_path / "d"), n_envs=3,
                  rollout=32, log=lambda m: None)
    w0 = {k: v.clone() for k, v in tr.net.state_dict().items()}
    dpath = tr.train(2 * 3 * 32, ckpt_every=10**9)
    assert any(not torch.equal(w0[k], v) for k, v in tr.net.state_dict().items())
    th = MacroPPO(cfg, "hider", susp, {"stop:" + dpath: 1.0, "heuristic": 1.0}, 4, str(tmp_path / "h"), n_envs=3,
                  rollout=32, log=lambda m: None)
    hpath = th.train(2 * 3 * 32, ckpt_every=10**9)
    recs = evaluate_crowds(cfg, "macro:" + hpath, "stop:" + dpath, range(10000, 10009), workers=1)
    assert len(recs) == 9 and all(r["invalid"] == 0 for r in recs)
    recs2 = evaluate_crowds(cfg, "macro:" + hpath, "stop:" + dpath, range(10000, 10009), workers=1)
    assert [r["outcome"] for r in recs] == [r["outcome"] for r in recs2]  # deterministic


def test_macro_hider_moves_are_legal_and_go_completes_mission():
    from anomaly.agents.macro_hider import MacroHiderCore
    cfg = config_for_dots(load_config("configs/mobile_plaza_simple.yaml"), 5)
    geom = Geometry(cfg)
    env = AnomalyEnv(cfg, geom)
    obs, _ = env.reset(10001)
    core = MacroHiderCore(cfg, geom)
    core.reset(np.random.default_rng(0))
    p = np.full(5, 0.2)
    for _ in range(180):
        o = obs["hider"]["observation"]
        f = core.features(o, p)
        assert f.shape == (26,) and np.isfinite(f).all()
        a = core.move(0, o, obs["hider"]["action_mask"])  # always GO
        assert obs["hider"]["action_mask"][a]
        obs, _, term, _, _ = env.step({"hider": a, "detector": 0})
        if term["hider"]:
            break
    assert env.world.outcome == "EXTRACTED"
