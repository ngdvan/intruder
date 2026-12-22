"""Run from the preview folder against the currently exported browser game."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "py"))
from plaza_game import PlazaGame


def game(npc):
    model = HERE / "model"
    g = PlazaGame(json.loads((model / "config.json").read_text()),
                  (model / "hider.npz").read_bytes(),
                  json.loads((HERE / "rules.json").read_text()))
    g.configure(npc)
    return g


def test_last_miss_stops_before_movement():
    g = game(4)
    for seed in range(6):
        state = json.loads(g.new(seed))
        assert "reveal" not in state
        for slot in (0, 1):
            before = state
            state = json.loads(g.step("accuse", slot))
            if state["done"]:
                break
            assert state["guesses"] == 1 and "reveal" not in state
        if state["events"][-1]["type"] == "accuse_wrong":
            assert state["done"] and state["guesses"] == 0
            assert state["reveal"]["outcome"] == "OUT_OF_GUESSES"
            assert state["positions"] == before["positions"] and state["t"] == before["t"]
            assert json.loads(g.step("observe")) == state
            return
    raise AssertionError("no last miss exercised")


def test_one_guess_can_win_or_lose():
    g = game(2)
    outcomes = set()
    for slot in range(3):
        start = json.loads(g.new(42))
        assert start["guesses"] == 1
        result = json.loads(g.step("accuse", slot))
        assert result["done"] and result["positions"] == start["positions"]
        outcomes.add(result["reveal"]["outcome"])
    assert outcomes == {"DETECTED", "OUT_OF_GUESSES"}
