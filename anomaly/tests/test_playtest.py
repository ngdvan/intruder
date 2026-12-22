"""Human playtest logs: save, replay conversion, summary (anomaly/playtest.py)."""
import json
import os

import pytest

from anomaly.playtest import load_logs, save_log, summary_rows, to_replay


def _log(id_="abc12345-0001", status="finished", role="hider"):
    pos0 = [[1, 1], [2, 2], [3, 3]]
    return {
        "schema": "anomaly.playlog/1", "id": id_, "tester": "t1", "started_at": "2026-12-22T07:08:16.932Z",
        "role": role, "map": "city", "n_dots": 3, "seed": 7,
        "rules": {"guesses": 1, "pulse_charges": 3, "pulse_cooldown": 8, "pull": True, "track": True,
                  "track_duration": 10, "track_cooldown": 25},
        "models": {"hider": {"checkpoint": "h.pt"}, "detector": {"checkpoint": "d.pt"}},
        "geometry": {"width": 10, "height": 18, "walls": [], "stations": {}, "pulse_centers": [], "pulse_radius": 2},
        "initial": {"positions": pos0},
        "ticks": [{"t": 1, "human": {"move": 1}, "ai": {"kind": "accuse", "arg": 0},
                   "positions": pos0, "events": [{"t": 1, "type": "accuse", "slot": 0, "correct": False}]}],
        "inputs": [{"t": 1, "type": "key"}],
        "result": {"status": status, "won": True, "terminal": {"tick": 1, "outcome": "OUT_OF_GUESSES", "payoff": {}},
                   "revelation": {"hider_slot": 1, "mission": [0], "progress": 0, "credit_ticks": [], "t_c": None,
                                  "path": pos0}} if status == "finished" else None,
        "duration_ms": 2000,
    }


def test_save_writes_log_and_replay(tmp_path):
    p = save_log(_log(), str(tmp_path))
    assert os.path.basename(p) == "20261222070816_abc12345-0001.json"
    assert os.path.dirname(p).endswith(os.path.join("logs", "2026-12-22"))
    rep = json.load(open(tmp_path / "replays" / "abc12345-0001.json"))
    assert rep["schema_version"] == 2
    assert rep["checkpoints"] == {"hider": "human", "detector": "d.pt"}
    assert "t" not in rep["ticks"][0]["events"][0]
    assert (tmp_path / "replays" / "index.json").exists()


def test_unfinished_case_has_no_replay(tmp_path):
    save_log(_log(status="abandoned"), str(tmp_path))
    assert to_replay(_log(status="abandoned")) is None
    assert not (tmp_path / "replays").exists()


@pytest.mark.parametrize("bad", ["../../etc", "a/b/c/d/e", "short", ""])
def test_rejects_bad_ids(tmp_path, bad):
    with pytest.raises(ValueError):
        save_log(_log(id_=bad), str(tmp_path))


def test_load_dedupes_and_summarizes(tmp_path):
    a = _log(status="abandoned")
    b = _log()  # same id, finished later: the latest copy wins
    jl = tmp_path / "dl.jsonl"
    jl.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n", encoding="utf-8")
    logs = load_logs([str(jl)])
    assert len(logs) == 1
    (row,) = summary_rows(logs)
    assert row["status"] == "finished" and row["outcome"] == "OUT_OF_GUESSES" and row["won"] is True
    assert row["human_actions"] == 1 and row["inputs"] == 1
