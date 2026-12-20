"""PettingZoo-style ParallelEnv (spec §10.1), without a hard pettingzoo dependency.

obs[agent] = {"observation": {...float32 arrays...}, "action_mask": bool array}
"""
from __future__ import annotations

from .geometry import Geometry
from .world import World

AGENTS = ("hider", "detector")


class AnomalyEnv:
    possible_agents = AGENTS
    metadata = {"name": "anomaly_v0.2"}

    def __init__(self, cfg: dict, geom: Geometry | None = None, robust_eval: bool = False):
        self.cfg = cfg
        self.world = World(cfg, geom, robust_eval=robust_eval)
        self.agents: list[str] = []

    @property
    def geom(self):
        return self.world.geom

    def _obs(self):
        oh, od = self.world.observations()
        return {
            "hider": {"observation": oh, "action_mask": self.world.hider_mask()},
            "detector": {"observation": od, "action_mask": self.world.detector_mask()},
        }

    def reset(self, seed: int, options=None):
        self.world.reset(seed)
        self.agents = list(AGENTS)
        return self._obs(), {a: {} for a in AGENTS}

    def step(self, actions: dict):
        w = self.world
        outcome = w.step(actions["hider"], actions["detector"])
        term = outcome is not None
        if term:
            rh, rd = w.payoffs()
            infos = {a: {"outcome": outcome, "tick": w.terminal_tick, "revelation": w.revelation()} for a in AGENTS}
            self.agents = []
        else:
            rh = rd = 0.0
            infos = {a: {} for a in AGENTS}
        rewards = {"hider": rh, "detector": rd}
        terms = {a: term for a in AGENTS}
        truncs = {a: False for a in AGENTS}
        # On terminal steps we still return the final observation (useful for replays); it is never used for bootstrap.
        return self._obs(), rewards, terms, truncs, infos
