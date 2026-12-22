"""Web plaza rule (detector.last_miss_ends) and best-response training with a frozen role."""
import copy

import numpy as np
import torch

from anomaly.config import load_config
from anomaly.env.crowd import config_for_dots
from anomaly.env.geometry import Geometry
from anomaly.env.world import EXTRACTED, OUT_OF_GUESSES, World


def _world(path, seed):
    cfg = config_for_dots(load_config(path), 5)
    w = World(cfg, Geometry(cfg))
    w.reset(seed)
    return w


def test_last_miss_ends_before_movement():
    w = _world("configs/mobile_plaza.yaml", 7)
    assert w.pub.guesses == 2
    wrong = [s for s in range(w.n) if s != w.hider_slot]
    assert w.step(0, w.acts.encode("accuse", wrong[0])) is None and not w.done
    before, t = w.pos.copy(), w.t
    out = w.step(0, w.acts.encode("accuse", wrong[1]))
    assert out == OUT_OF_GUESSES and w.done and w.terminal_tick == t
    assert np.array_equal(w.pos, before)  # terminal in the accusation phase: no movement, pulses or dwell credit
    r = w.cfg["rewards"]["extracted"]
    assert w.payoffs() == (float(r[0]), float(r[1]))


def test_last_miss_can_still_win():
    w = _world("configs/mobile_plaza.yaml", 7)
    wrong = [s for s in range(w.n) if s != w.hider_slot]
    w.step(0, w.acts.encode("accuse", wrong[0]))
    assert w.step(0, w.acts.encode("accuse", w.hider_slot)) == "DETECTED"


def test_rule_off_by_default():
    w = _world("configs/mobile.yaml", 7)
    wrong = [s for s in range(w.n) if s != w.hider_slot]
    for s in wrong[:2]:
        w.step(0, w.acts.encode("accuse", s))
    assert not w.done and w.pub.guesses == 0  # base rules: the case goes on with no guesses left


def test_frozen_role_is_not_updated(tmp_path):
    from anomaly.training.train import Trainer
    cfg = copy.deepcopy(load_config("configs/mobile_plaza.yaml"))
    cfg["world"]["n_dots_choices"] = [5]
    cfg["train"].update(n_envs=2, rollout_len=16, minibatch=32, epochs=1)
    tr = Trainer(cfg, 3, str(tmp_path), freeze={"hider"}, log=lambda m: None)
    h0 = {k: v.clone() for k, v in tr.H.state_dict().items()}
    d0 = {k: v.clone() for k, v in tr.D.state_dict().items()}
    tr.train(2 * 16 * 2)
    assert all(torch.equal(h0[k], v) for k, v in tr.H.state_dict().items())
    assert any(not torch.equal(d0[k], v) for k, v in tr.D.state_dict().items())
    ck = torch.load(tmp_path / "checkpoints" / "final.pt", weights_only=True)
    assert ck["freeze"] == ["hider"]
    assert EXTRACTED  # imported constant still exported


def test_scripted_hiders_play_and_do_not_train_the_hider(tmp_path):
    from anomaly.training.train import SCRIPT, Trainer
    cfg = copy.deepcopy(load_config("configs/mobile_plaza_robust.yaml"))
    assert cfg["detector"]["last_miss_ends"] is True
    cfg["world"]["n_dots_choices"] = [3]
    cfg["train"].update(n_envs=4, rollout_len=64, minibatch=64, epochs=1, scripted_hiders={"greedy": 1.0})
    tr = Trainer(cfg, 5, str(tmp_path), log=lambda m: None)  # hider NOT frozen: scripted episodes alone must not train it
    h0 = {k: v.clone() for k, v in tr.H.state_dict().items()}
    buf, dones, last, outcomes = tr.collect()
    assert all(m == SCRIPT + "greedy" for m in tr.matchup)
    assert not any(b["learn"].any() for b in buf["hider"])
    assert all(b["learn"].all() for b in buf["detector"])
    assert outcomes and all(o[0] == SCRIPT + "greedy" for o in outcomes)
    tr.train(3 * 4 * 64)
    assert all(torch.equal(h0[k], v) for k, v in tr.H.state_dict().items())  # update on an empty hider batch is a no-op
