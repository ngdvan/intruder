"""Scripted NPC archetypes and startle response (spec §6, §8.4).

The same `NPCBrain` code drives world NPCs and the `npc_clone` / `visitor_clone` / `biased_visitor` Hider
baselines; baselines feed it only what they can see (public positions + their own position).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import MOVES, Geometry

WANDERER, VISITOR, FOLLOWER = "wanderer", "visitor", "follower"
ARCHETYPES = [WANDERER, VISITOR, FOLLOWER]


@dataclass
class NPCState:
    slot: int
    archetype: str
    pause_p: float
    heading: tuple
    phase: int = 0
    target: int = -1
    at_station: bool = False
    dwell_left: int = 0
    leader: int = -1
    startle_remaining: int = 0
    startle_center: tuple = (0, 0)
    # biased-visitor extension (Hider baseline only): callable(rng, current_target) -> next target
    target_chooser: object = None


def flee_move(geom: Geometry, pos, center, rng) -> int:
    """Legal move (Stay included) maximizing d_euc from `center`; Stay if nothing increases it. Ties via `rng`."""
    x, y = int(pos[0]), int(pos[1])
    cx, cy = int(center[0]), int(center[1])
    cur = (x - cx) ** 2 + (y - cy) ** 2
    acts = np.flatnonzero(geom.legal[y, x])
    d2 = np.array([(x + MOVES[a][0] - cx) ** 2 + (y + MOVES[a][1] - cy) ** 2 for a in acts])
    best = d2.max()
    if best <= cur:
        return 0
    cands = acts[d2 == best]
    return int(cands[0]) if len(cands) == 1 else int(cands[rng.integers(len(cands))])


def pull_move(geom: Geometry, pos, center, rng) -> int:
    """Legal move (Stay included) minimizing d_euc to `center`; Stay if nothing decreases it. Ties via `rng`."""
    x, y = int(pos[0]), int(pos[1])
    cx, cy = int(center[0]), int(center[1])
    cur = (x - cx) ** 2 + (y - cy) ** 2
    acts = np.flatnonzero(geom.legal[y, x])
    d2 = np.array([(x + MOVES[a][0] - cx) ** 2 + (y + MOVES[a][1] - cy) ** 2 for a in acts])
    best = d2.min()
    if best >= cur:
        return 0
    cands = acts[d2 == best]
    return int(cands[0]) if len(cands) == 1 else int(cands[rng.integers(len(cands))])


def _uniform_legal_move(geom, x, y, rng) -> int:
    acts = np.flatnonzero(geom.legal[y, x, 1:]) + 1
    if len(acts) == 0:
        return 0
    return int(acts[rng.integers(len(acts))])


def _argmin_choice(acts, vals, rng) -> int:
    m = vals.min()
    c = acts[vals == m]
    return int(c[0]) if len(c) == 1 else int(c[rng.integers(len(c))])


class NPCBrain:
    def __init__(self, cfg: dict, geom: Geometry):
        n = cfg["npc"]
        self.geom = geom
        self.persist_p = float(n["persist_p"])
        self.nav_p = float(n["nav_p"])
        self.dwell = tuple(n["dwell"])
        self.follow_p = float(n["follow_p"])
        self.period = int(n["follow_period"])
        self.follow_r2 = float(n["follow_radius_euc"]) ** 2
        self.keep = int(n["follow_keep_cheb"])
        self.pause_range = tuple(n["pause_p"])
        self.startle_len = tuple(n["startle_len"])
        self.startle_flee_p = float(n["startle_flee_p"])
        self.retarget_p = float(n["startle_retarget_p"])
        self.retarget_r = int(n["startle_retarget_radius_cheb"])

    # ---------- creation ----------
    def sample(self, slot: int, archetype: str, rng) -> NPCState:
        pause_p = float(rng.uniform(*self.pause_range))
        h = MOVES[1 + int(rng.integers(8))]
        st = NPCState(slot=slot, archetype=archetype, pause_p=pause_p, heading=(int(h[0]), int(h[1])))
        if archetype == FOLLOWER:
            st.phase = int(rng.integers(self.period))
        if archetype == VISITOR:
            st.target = int(rng.integers(self.geom.n_stations))
        return st

    # ---------- per-tick proposal (spec §6.3) ----------
    def propose(self, st: NPCState, positions: np.ndarray, t: int, rng) -> int:
        geom = self.geom
        x, y = int(positions[st.slot, 0]), int(positions[st.slot, 1])
        if st.startle_remaining > 0:
            st.startle_remaining -= 1
            a = flee_move(geom, (x, y), st.startle_center, rng) if rng.random() < self.startle_flee_p else 0
            if st.startle_remaining == 0:
                self._end_startle(st, rng)
            return a
        if st.archetype == VISITOR and st.at_station and st.dwell_left > 0:
            st.dwell_left -= 1
            return 0
        if rng.random() < st.pause_p:
            return 0
        if st.archetype == WANDERER:
            return self._wander(st, x, y, rng)
        if st.archetype == VISITOR:
            if st.dwell_left == 0 and st.at_station:
                st.target = self._next_target(st, rng)
                st.at_station = False
            if rng.random() < self.nav_p:
                acts = np.flatnonzero(geom.legal[y, x, 1:]) + 1
                if len(acts) == 0:
                    return 0
                dmap = geom.station_dist[st.target]
                vals = np.array([dmap[y + MOVES[a][1], x + MOVES[a][0]] for a in acts])
                return _argmin_choice(acts, vals, rng)
            return _uniform_legal_move(geom, x, y, rng)
        # follower
        if (t + st.phase) % self.period == 0:
            st.leader = self._pick_leader(st, positions, x, y, rng)
        if st.leader < 0:
            return self._wander(st, x, y, rng)
        if rng.random() < self.follow_p:
            lx, ly = int(positions[st.leader, 0]), int(positions[st.leader, 1])
            if max(abs(lx - x), abs(ly - y)) > self.keep:
                acts = np.flatnonzero(geom.legal[y, x, 1:]) + 1
                if len(acts) == 0:
                    return 0
                vals = np.array([(x + MOVES[a][0] - lx) ** 2 + (y + MOVES[a][1] - ly) ** 2 for a in acts])
                return _argmin_choice(acts, vals, rng)
            return 0 if rng.random() < 0.5 else _uniform_legal_move(geom, x, y, rng)
        return self._wander(st, x, y, rng)

    def _next_target(self, st, rng) -> int:
        if st.target_chooser is not None:
            return int(st.target_chooser(rng, st.target))
        others = [s for s in range(self.geom.n_stations) if s != st.target]
        return int(others[rng.integers(len(others))])

    def _wander(self, st, x, y, rng) -> int:
        if rng.random() < self.persist_p:
            d = st.heading
        else:
            m = MOVES[1 + int(rng.integers(8))]
            d = (int(m[0]), int(m[1]))
        a = 1 + int(np.flatnonzero((MOVES[1:, 0] == d[0]) & (MOVES[1:, 1] == d[1]))[0])
        if self.geom.legal[y, x, a]:
            return a
        return 0 if rng.random() < 0.5 else _uniform_legal_move(self.geom, x, y, rng)

    def _pick_leader(self, st, positions, x, y, rng) -> int:
        d2 = (positions[:, 0] - x) ** 2 + (positions[:, 1] - y) ** 2
        d2 = d2.astype(np.float64)
        d2[st.slot] = np.inf
        m = d2.min()
        if m > self.follow_r2:
            return -1
        c = np.flatnonzero(d2 == m)
        return int(c[0]) if len(c) == 1 else int(c[rng.integers(len(c))])

    # ---------- events ----------
    def on_pulse(self, st: NPCState, center, rng):
        st.startle_remaining = int(rng.integers(self.startle_len[0], self.startle_len[1] + 1))
        st.startle_center = (int(center[0]), int(center[1]))

    def _end_startle(self, st, rng):
        if st.archetype == VISITOR:
            tx, ty = self.geom.stations[st.target]
            cx, cy = st.startle_center
            if max(abs(int(tx) - cx), abs(int(ty) - cy)) <= self.retarget_r and rng.random() < self.retarget_p:
                st.target = self._next_target(st, rng)
                st.at_station = False
                st.dwell_left = 0
        elif st.archetype == FOLLOWER:
            st.leader = -1

    def after_commit(self, st: NPCState, old, new, rng):
        dx, dy = int(new[0]) - int(old[0]), int(new[1]) - int(old[1])
        if dx != 0 or dy != 0:
            st.heading = (dx, dy)
        if st.archetype == VISITOR:
            tx, ty = self.geom.stations[st.target]
            on = int(new[0]) == int(tx) and int(new[1]) == int(ty)
            if on and not st.at_station:
                st.at_station = True
                st.dwell_left = int(rng.integers(self.dwell[0], self.dwell[1] + 1))
            elif not on and st.at_station:
                st.at_station = False
                st.dwell_left = 0
