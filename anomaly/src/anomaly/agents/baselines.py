"""Baseline controllers (spec §13.6). All use the `act(obs, mask) -> int` interface and allowed inputs only.

Hider baselines read their own observation (public + private); Detector baselines read the public observation.
Positions are decoded from the normalized `hist_fine` channel.
"""
from __future__ import annotations

import numpy as np

from ..env.geometry import MOVES, Geometry
from ..env.npc import ARCHETYPES, FOLLOWER, VISITOR, WANDERER, NPCBrain


def decode_positions(obs, geom: Geometry) -> np.ndarray:
    f = obs["hist_fine"][:, -1, :2]
    return np.stack([np.rint(f[:, 0] * (geom.W - 1)), np.rint(f[:, 1] * (geom.H - 1))], 1).astype(np.int64)


def decode_tick(obs, T: int) -> int:
    return int(round(T - obs["scalars"][0] * T))


def last_pulse(obs, geom: Geometry, T: int):
    sc = obs["scalars"]
    if sc[4] < 0.5:
        return None
    cx, cy = int(round(sc[5] * (geom.W - 1))), int(round(sc[6] * (geom.H - 1)))
    age = int(round(sc[7] * T))
    return (cx, cy), age


class Policy:
    role = "hider"

    def reset(self, rng):
        self.rng = rng

    def act(self, obs, mask) -> int:
        raise NotImplementedError


# ----------------------------------------------------------------------------- Hider baselines
class RandomHider(Policy):
    def act(self, obs, mask):
        return int(self.rng.choice(np.flatnonzero(mask)))


class _HiderBase(Policy):
    def __init__(self, cfg, geom):
        self.cfg, self.geom = cfg, geom
        self.T = int(cfg["world"]["horizon"])

    def reset(self, rng):
        self.rng = rng
        self.prev = None

    def _read(self, obs):
        self.slot = int(np.argmax(obs["own_slot"]))
        self.positions = decode_positions(obs, self.geom)
        self.pos = self.positions[self.slot]
        self.t = decode_tick(obs, self.T)
        self.progress = int(np.argmax(obs["progress"]))
        self.mission = [int(np.argmax(r)) for r in obs["mission"]]
        self.next_station = self.mission[self.progress] if self.progress < len(self.mission) else -1

    def _greedy_step(self, station) -> int:
        x, y = int(self.pos[0]), int(self.pos[1])
        sx, sy = self.geom.stations[station]
        if x == sx and y == sy:
            return 0
        acts = np.flatnonzero(self.geom.legal[y, x, 1:]) + 1
        dmap = self.geom.station_dist[station]
        vals = np.array([dmap[y + MOVES[a][1], x + MOVES[a][0]] for a in acts])
        c = acts[vals == vals.min()]
        return int(c[self.rng.integers(len(c))])


class NPCCloneHider(_HiderBase):
    """Runs the exact NPC code (mission-blind). archetype=None draws one with the crowd's archetype shares."""

    def __init__(self, cfg, geom, archetype: str | None = None, target_chooser_factory=None):
        super().__init__(cfg, geom)
        self.brain = NPCBrain(cfg, geom)
        self.fixed_arch = archetype
        self.tcf = target_chooser_factory

    def reset(self, rng):
        super().reset(rng)
        self.st = None

    def act(self, obs, mask):
        self._read(obs)
        if self.st is None:
            arch = self.fixed_arch
            if arch is None:
                c = self.cfg["npc"]["counts"]
                p = np.array([c[a] for a in ARCHETYPES], float)
                arch = ARCHETYPES[int(self.rng.choice(3, p=p / p.sum()))]
            self.st = self.brain.sample(self.slot, arch, self.rng)
            if self.tcf is not None:
                self.st.target_chooser = self.tcf(self)
                self.st.target = self.tcf(self)(self.rng, -1)
        else:
            self.brain.after_commit(self.st, self.prev, self.pos, self.rng)
            lp = last_pulse(obs, self.geom, self.T)
            if lp is not None and lp[1] == 1 and obs["slot_summary"][self.slot, 20] > 0.5:
                self.brain.on_pulse(self.st, lp[0], self.rng)
        self.prev = self.pos.copy()
        a = self.brain.propose(self.st, self.positions, self.t, self.rng)
        return a if mask[a] else 0


def VisitorCloneHider(cfg, geom):
    return NPCCloneHider(cfg, geom, archetype=VISITOR)


def BiasedVisitorHider(cfg, geom, beta: float):
    """Visitor code; each target choice picks the next required station w.p. beta + (1-beta)/5."""

    def factory(h: NPCCloneHider):
        def choose(rng, current):
            n = geom.n_stations
            req = h.next_station
            if req >= 0 and req != current and rng.random() < beta + (1 - beta) / (n - 1):
                return req
            others = [s for s in range(n) if s != current and s != req]
            return int(others[rng.integers(len(others))])
        return choose

    return NPCCloneHider(cfg, geom, archetype=VISITOR, target_chooser_factory=factory)


class GreedyHider(_HiderBase):
    """Shortest path to next required station, dwell until credited, wander during extraction."""

    def __init__(self, cfg, geom):
        super().__init__(cfg, geom)
        self.brain = NPCBrain(cfg, geom)

    def reset(self, rng):
        super().reset(rng)
        self.wst = None

    def act(self, obs, mask):
        self._read(obs)
        if self.next_station >= 0:
            a = self._greedy_step(self.next_station)
        else:
            if self.wst is None:
                self.wst = self.brain.sample(self.slot, WANDERER, self.rng)
            elif self.prev is not None:
                self.brain.after_commit(self.wst, self.prev, self.pos, self.rng)
            a = self.brain.propose(self.wst, self.positions, self.t, self.rng)
        self.prev = self.pos.copy()
        return a if mask[a] else 0


class MixedHider(_HiderBase):
    """Wanders with pauses; every U{10..25} ticks moves toward the next station for U{4..10} ticks.
    Dwells on the required station until credited (implementation choice; spec leaves dwelling unspecified)."""

    def __init__(self, cfg, geom):
        super().__init__(cfg, geom)
        self.brain = NPCBrain(cfg, geom)

    def reset(self, rng):
        super().reset(rng)
        self.wst = None
        self.next_seek = int(rng.integers(10, 26))
        self.seek_left = 0

    def act(self, obs, mask):
        self._read(obs)
        if self.wst is None:
            self.wst = self.brain.sample(self.slot, WANDERER, self.rng)
        elif self.prev is not None:
            self.brain.after_commit(self.wst, self.prev, self.pos, self.rng)
        self.prev = self.pos.copy()
        ns = self.next_station
        if ns >= 0:
            sx, sy = self.geom.stations[ns]
            if self.pos[0] == sx and self.pos[1] == sy:
                return 0
        if self.seek_left == 0 and self.t >= self.next_seek:
            self.seek_left = int(self.rng.integers(4, 11))
            self.next_seek = self.t + self.seek_left + int(self.rng.integers(10, 26))
        if self.seek_left > 0 and ns >= 0:
            self.seek_left -= 1
            a = self._greedy_step(ns)
        else:
            self.seek_left = max(0, self.seek_left - 1)
            a = self.brain.propose(self.wst, self.positions, self.t, self.rng)
        return a if mask[a] else 0


# -------------------------------------------------------------------------- Detector baselines
class PassiveDetector(Policy):
    role = "detector"

    def act(self, obs, mask):
        return 0


class RandomDetector(Policy):
    """3 distinct uniformly random accusations at sorted ticks drawn uniformly from 0..159; no pulses."""

    role = "detector"

    def __init__(self, cfg):
        self.n = int(cfg["world"]["n_dots"])
        self.k = int(cfg["detector"]["guesses"])
        self.T = int(cfg["world"]["horizon"])

    def reset(self, rng):
        self.rng = rng
        self.slots = list(rng.choice(self.n, size=self.k, replace=False))
        self.ticks = sorted(int(x) for x in rng.integers(0, 160, size=self.k))

    def act(self, obs, mask):
        t = decode_tick(obs, self.T)
        if self.ticks and t >= self.ticks[0]:
            s = int(self.slots[0])
            if mask[1 + s]:
                self.ticks.pop(0)
                self.slots.pop(0)
                return 1 + s
        return 0


class HeuristicDetector(Policy):
    role = "detector"

    def __init__(self, cfg, geom):
        self.cfg, self.geom = cfg, geom
        self.n = int(cfg["world"]["n_dots"])
        self.T = int(cfg["world"]["horizon"])
        self.p = cfg["baselines"]["heuristic_detector"]
        from ..env.actions import PUSH, DetectorActions
        self.acts = DetectorActions(cfg)
        self.push = self.acts.slice(PUSH)

    def scores(self, obs):
        s = obs["slot_summary"]
        p = self.p
        feats = [
            (s[:, 19], p["w_straightness"]),
            (-s[:, 17], p["w_low_stop"]),
            ((s[:, 0:6] > 0).sum(1).astype(np.float32), p["w_distinct_visits"]),
            (-s[:, 18], p["w_low_dirchange"]),
            (s[:, 23], p["w_pulse_return"]),
            (s[:, 16], p["w_path_length"]),
        ]
        live = obs["cleared"] < 0.5
        score = np.zeros(self.n)
        for f, w in feats:
            mu, sd = f[live].mean(), f[live].std() + 1e-6
            score += w * (f - mu) / sd
        score[~live] = -np.inf
        return score, live

    def act(self, obs, mask):
        t = decode_tick(obs, self.T)
        score, live = self.scores(obs)
        order = np.argsort(-score)
        top = int(order[0])
        if mask[1 + top]:
            sl = score[live]
            z = (score[top] - sl.mean()) / (sl.std() + 1e-6)
            if (t >= self.p["min_tick"] and z > self.p["tau"]) or t >= self.p["force_tick"]:
                return 1 + top
        o = self.push.start
        if t >= self.p["pulse_min_tick"] and mask[self.push].any():  # heuristic uses push pulses only
            pos = decode_positions(obs, self.geom)
            mid = pos[order[:2]].mean(0)
            c = self.geom.pulse_centers
            j = int(np.argmin((c[:, 0] - mid[0]) ** 2 + (c[:, 1] - mid[1]) ** 2))
            if mask[o + j]:
                return o + j
        return 0


# ------------------------------------------------------------------------------------ registry
HIDER_BASELINES = ["random", "npc_clone", "visitor_clone", "greedy", "mixed", "bv<beta>"]
DETECTOR_BASELINES = ["passive", "random", "heuristic"]


def make_baseline(name: str, role: str, cfg, geom):
    if role == "hider":
        if name == "random":
            return RandomHider()
        if name == "npc_clone":
            return NPCCloneHider(cfg, geom)
        if name == "visitor_clone":
            return VisitorCloneHider(cfg, geom)
        if name == "greedy":
            return GreedyHider(cfg, geom)
        if name == "mixed":
            return MixedHider(cfg, geom)
        if name.startswith("bv"):
            return BiasedVisitorHider(cfg, geom, float(name[2:]))
    else:
        if name == "passive":
            return PassiveDetector()
        if name == "random":
            return RandomDetector(cfg)
        if name == "heuristic":
            return HeuristicDetector(cfg, geom)
    raise ValueError(f"unknown {role} baseline {name!r}")
