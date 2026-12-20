"""Replay schema v2 recorder (spec §17.1). `revelation` is attached only after termination."""
from __future__ import annotations

import json
import os


class ReplayRecorder:
    def __init__(self, cfg_hash: str, geom, seed: int, checkpoints: dict, rules: dict | None = None):
        self.data = {
            "schema_version": 2,
            "config_hash": cfg_hash,
            "geometry_hash": geom.hash(),
            "episode_seed": int(seed),
            "checkpoints": checkpoints,
            "geometry": {
                "width": geom.W, "height": geom.H,
                "walls": [[int(x), int(y)] for y in range(geom.H) for x in range(geom.W) if not geom.free[y, x]],
                "stations": {n: [int(s[0]), int(s[1])] for n, s in zip(geom.station_names, geom.stations)},
                "pulse_centers": geom.pulse_centers.tolist(),
                "pulse_radius": geom.pulse_radius,
            },
            "rules": rules or {},
            "initial_public": None,
            "ticks": [],
            "terminal": None,
        }

    def start(self, world):
        self.data["initial_public"] = {"positions": world.pos.tolist()}
        self._n_events = 0

    def tick(self, world, t, probs=None):
        ev = [dict(e) for e in world.events[self._n_events:]]
        self._n_events = len(world.events)
        for e in ev:
            e.pop("t", None)
        rec = {"t": t, "positions": world.pos.tolist(), "events": ev}
        if probs is not None:
            rec["detector_top"] = probs
        self.data["ticks"].append(rec)

    def finish(self, world):
        ph, pd = world.payoffs()
        self.data["terminal"] = {"tick": world.terminal_tick, "outcome": world.outcome,
                                 "payoff": {"hider": ph, "detector": pd}}
        self.data["revelation"] = world.revelation()
        self.data["revelation"]["t_c"] = world.t_c

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, separators=(",", ":"))


def update_index(replay_dir: str):
    files = sorted(f for f in os.listdir(replay_dir) if f.endswith(".json") and f != "index.json")
    items = []
    for f in files:
        with open(os.path.join(replay_dir, f), encoding="utf-8") as fh:
            d = json.load(fh)
        items.append({"file": f, "seed": d["episode_seed"], "outcome": d["terminal"]["outcome"],
                      "tick": d["terminal"]["tick"], "checkpoints": d["checkpoints"]})
    with open(os.path.join(replay_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(items, fh, indent=1)
