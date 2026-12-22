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


# --------------------------------------------------------------- deceptive Hider baselines
# Scripted Hiders that try to look like NPCs while still finishing the mission (training opponents for a robust
# Detector, log.md 2026-12-22). Shared rules:
#   * a "cover" NPCState (the same NPCBrain the crowd uses) supplies wander moves, pause probability and heading;
#   * pulse mimicry: when the Hider was inside the last pulse, it startles exactly like an NPC (brain.on_pulse);
#   * deadline guard: if the time left minus the shortest remaining plan drops below a per-episode margin, it goes
#     greedy (so it still completes the mission instead of blending in forever);
#   * on a required station it stays until credited (dwell 3 lies inside the NPC visitor dwell range 2..6).
# Inputs: own observation only (public positions, own slot / mission / progress). Randomness: the policy RNG.
class _DeceptiveHider(_HiderBase):
    cover_archetype = WANDERER

    def __init__(self, cfg, geom):
        super().__init__(cfg, geom)
        self.brain = NPCBrain(cfg, geom)
        self.dwell_req = int(cfg["mission"]["dwell_required"])
        self.extract = int(cfg["mission"]["extraction_ticks"])

    def reset(self, rng):
        super().reset(rng)
        self.cover = None
        self.margin = int(rng.integers(8, 25))

    # ---- helpers
    def _plan_left(self) -> int:
        """Shortest ticks still needed: path to each remaining station + dwell on each + extraction."""
        if self.next_station < 0:
            return 0
        x, y = int(self.pos[0]), int(self.pos[1])
        d = int(self.geom.station_dist[self.next_station][y, x])
        rest = self.mission[self.progress:]
        for a, b in zip(rest, rest[1:]):
            sx, sy = self.geom.stations[a]
            d += int(self.geom.station_dist[b][sy, sx])
        return d + self.dwell_req * len(rest) + self.extract

    def slack(self) -> int:
        return self.T - self.t - self._plan_left()

    def _on(self, station) -> bool:
        sx, sy = self.geom.stations[station]
        return int(self.pos[0]) == sx and int(self.pos[1]) == sy

    def _cover_move(self) -> int:
        return self.brain.propose(self.cover, self.positions, self.t, self.rng)

    def _update(self, obs):
        """Read obs, advance the cover state, mimic the NPC startle. Returns True while startled."""
        self._read(obs)
        if self.cover is None:
            self.cover = self.brain.sample(self.slot, self.cover_archetype, self.rng)
            self._new_episode()
        elif self.prev is not None:
            self.brain.after_commit(self.cover, self.prev, self.pos, self.rng)
        self.prev = self.pos.copy()
        lp = last_pulse(obs, self.geom, self.T)
        if lp is not None and lp[1] == 1 and obs["slot_summary"][self.slot, 20] > 0.5:
            self.brain.on_pulse(self.cover, lp[0], self.rng)
        return self.cover.startle_remaining > 0

    def _new_episode(self):
        pass

    def act(self, obs, mask):
        startled = self._update(obs)
        ns = self.next_station
        if ns >= 0 and self._on(ns):
            a = 0                                   # stay until credited
        elif ns >= 0 and self.slack() < self.margin:
            a = self._greedy_step(ns)               # deadline guard
        elif startled:
            a = self._cover_move()                  # startle exactly like an NPC (flee or freeze)
        elif ns < 0:
            a = self._cover_move()                  # extraction: blend in
        else:
            a = self._blend(ns)
        return a if mask[a] else 0

    def _blend(self, ns) -> int:
        raise NotImplementedError


class DrifterHider(_DeceptiveHider):
    """Looks like a wanderer: persistent heading, NPC pauses, but each moving tick it steps toward the next station
    with probability `bias` (per episode U[0.3, 0.6]), otherwise takes the wanderer's move. Never a straight line."""

    def _new_episode(self):
        self.bias = float(self.rng.uniform(0.3, 0.6))

    def _blend(self, ns):
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.rng.random() < self.bias:
            return self._greedy_step(ns)
        return self.brain._wander(self.cover, int(self.pos[0]), int(self.pos[1]), self.rng)


class DecoyHider(_DeceptiveHider):
    """Looks like a visitor: walks station to station with the visitor's navigation noise (nav_p) and dwell (2..6),
    inserting 0-2 decoy (non-mission) stations before each required one while the slack allows."""

    cover_archetype = VISITOR

    def _new_episode(self):
        self.goal = -1
        self.goal_req = False
        self.dwell_left = 0
        self.decoys_left = int(self.rng.integers(0, 3))

    def _pick_goal(self, ns):
        n = self.geom.n_stations
        if self.decoys_left > 0 and self.slack() > self.margin + 25:
            self.decoys_left -= 1
            others = [s for s in range(n) if s != ns and s != self.goal and s not in self.mission[self.progress:]]
            return int(others[self.rng.integers(len(others))]) if others else ns
        self.decoys_left = int(self.rng.integers(0, 3))
        return ns

    def _blend(self, ns):
        if self.goal < 0 or (self.goal != ns and (self.goal_req or self.goal in self.mission[self.progress:])):
            self.goal = self._pick_goal(ns)  # first goal, or the required goal was credited, or a decoy became required
        self.goal_req = self.goal == ns
        if self.goal != ns and self._on(self.goal):  # dwelling on a decoy like a visitor would
            if self.dwell_left == 0:
                self.dwell_left = int(self.rng.integers(self.brain.dwell[0], self.brain.dwell[1] + 1))
            self.dwell_left -= 1
            if self.dwell_left == 0:
                self.goal = self._pick_goal(ns)
            return 0
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.rng.random() < self.brain.nav_p:
            return self._greedy_step(self.goal)
        x, y = int(self.pos[0]), int(self.pos[1])
        acts = np.flatnonzero(self.geom.legal[y, x, 1:]) + 1
        return int(acts[self.rng.integers(len(acts))]) if len(acts) else 0


class ShadowHider(_DeceptiveHider):
    """Looks like a follower: tags along behind the NPC that is closest to its next station (re-chosen every
    follow_period ticks, keep distance like followers), and breaks off to the station only when it is within
    `reach` (per episode U{2..4}) path steps of it. No good leader: drifts like DrifterHider."""

    cover_archetype = FOLLOWER

    def _new_episode(self):
        self.leader = -1
        self.reach = int(self.rng.integers(2, 5))
        self.bias = float(self.rng.uniform(0.3, 0.5))

    def _blend(self, ns):
        x, y = int(self.pos[0]), int(self.pos[1])
        dmap = self.geom.station_dist[ns]
        if int(dmap[y, x]) <= self.reach:
            return self._greedy_step(ns)
        if (self.t + self.cover.phase) % self.brain.period == 0 or self.leader < 0:
            p = self.positions
            d2 = ((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2).astype(np.float64)
            d2[self.slot] = np.inf
            near = np.flatnonzero(d2 <= self.brain.follow_r2)
            if len(near):
                cost = np.array([dmap[p[j, 1], p[j, 0]] for j in near], np.float64)
                best = near[cost == cost.min()]
                self.leader = int(best[self.rng.integers(len(best))])
                if dmap[p[self.leader, 1], p[self.leader, 0]] >= dmap[y, x]:  # leader not heading our way
                    self.leader = -1
            else:
                self.leader = -1
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.leader < 0:
            if self.rng.random() < self.bias:
                return self._greedy_step(ns)
            return self.brain._wander(self.cover, x, y, self.rng)
        lx, ly = int(self.positions[self.leader, 0]), int(self.positions[self.leader, 1])
        if self.rng.random() < self.brain.follow_p and max(abs(lx - x), abs(ly - y)) > self.brain.keep:
            acts = np.flatnonzero(self.geom.legal[y, x, 1:]) + 1
            if len(acts) == 0:
                return 0
            vals = np.array([(x + MOVES[a][0] - lx) ** 2 + (y + MOVES[a][1] - ly) ** 2 for a in acts])
            c = acts[vals == vals.min()]
            return int(c[self.rng.integers(len(c))])
        return 0 if self.rng.random() < 0.5 else self.brain._wander(self.cover, x, y, self.rng)


class LateRushHider(_DeceptiveHider):
    """Patient: behaves exactly like an NPC of a random archetype (mission-blind) while the slack is large, then
    switches to drifting toward its stations once slack <= `wake` (per episode U{margin+5 .. margin+60})."""

    def _new_episode(self):
        c = self.cfg["npc"]["counts"]
        p = np.array([c[a] for a in ARCHETYPES], float)
        self.cover = self.brain.sample(self.slot, ARCHETYPES[int(self.rng.choice(3, p=p / p.sum()))], self.rng)
        self.wake = self.margin + int(self.rng.integers(5, 61))
        self.awake = False
        self.bias = float(self.rng.uniform(0.5, 0.8))

    def _blend(self, ns):
        if not self.awake and self.slack() > self.wake:
            return self._cover_move()
        self.awake = True
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.rng.random() < self.bias:
            return self._greedy_step(ns)
        return self.brain._wander(self.cover, int(self.pos[0]), int(self.pos[1]), self.rng)


class FalseMissionHider(_DeceptiveHider):
    """Runs a fake 3-station route mixed with the real one: before each required station it may (w.p. U[0.4, 0.8]
    per episode) first visit the next station of its fake route and stand on it for the real dwell time (3 ticks),
    so a fake visit looks exactly like a real one. Visitor-like navigation noise (nav_p)."""

    cover_archetype = VISITOR

    def _new_episode(self):
        n = self.geom.n_stations
        others = [s for s in range(n) if s not in self.mission]
        pool = others + [s for s in range(n) if s in self.mission]  # prefer stations off the real mission
        k = min(3, len(others)) if len(others) >= 1 else 0
        fake = [int(x) for x in self.rng.permutation(others)[:k]] if k else []
        while len(fake) < 3:
            fake.append(int(pool[self.rng.integers(len(pool))]))
        self.fake = fake
        self.p_fake = float(self.rng.uniform(0.4, 0.8))
        self.goal, self.goal_req, self.dwell_left, self.planned_for = -1, False, 0, -1

    def _pick(self, ns):
        if self.fake and self.rng.random() < self.p_fake and self.slack() > self.margin + 20:
            g = self.fake.pop(0)
            if g != ns:
                return g
        return ns

    def _blend(self, ns):
        if self.planned_for != self.progress:  # new required station: decide whether to fake one first
            self.planned_for = self.progress
            self.goal = self._pick(ns)
        if self.goal != ns and self._on(self.goal):
            if self.dwell_left == 0:
                self.dwell_left = self.dwell_req
            self.dwell_left -= 1
            if self.dwell_left == 0:
                self.goal = ns
            return 0
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.rng.random() < self.brain.nav_p:
            return self._greedy_step(self.goal)
        x, y = int(self.pos[0]), int(self.pos[1])
        acts = np.flatnonzero(self.geom.legal[y, x, 1:]) + 1
        return int(acts[self.rng.integers(len(acts))]) if len(acts) else 0


class BacktrackerHider(_DeceptiveHider):
    """Heads for its stations (step toward w.p. U[0.55, 0.85], else wander), but every U{6..14} moving ticks it
    reverses for U{2..4} steps, walking away from the station, which breaks straight-line / net-displacement cues."""

    def _new_episode(self):
        self.bias = float(self.rng.uniform(0.55, 0.85))
        self.until_back = int(self.rng.integers(6, 15))
        self.back_left = 0

    def _away_step(self, ns) -> int:
        x, y = int(self.pos[0]), int(self.pos[1])
        acts = np.flatnonzero(self.geom.legal[y, x, 1:]) + 1
        if len(acts) == 0:
            return 0
        dm = self.geom.station_dist[ns]
        vals = np.array([dm[y + MOVES[a][1], x + MOVES[a][0]] for a in acts])
        c = acts[vals == vals.max()]
        return int(c[self.rng.integers(len(c))])

    def _blend(self, ns):
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.back_left > 0:
            self.back_left -= 1
            return self._away_step(ns)
        self.until_back -= 1
        if self.until_back <= 0:
            self.back_left = int(self.rng.integers(2, 5)) - 1
            self.until_back = int(self.rng.integers(6, 15))
            return self._away_step(ns)
        if self.rng.random() < self.bias:
            return self._greedy_step(ns)
        return self.brain._wander(self.cover, int(self.pos[0]), int(self.pos[1]), self.rng)


class AdaptiveHider(_DeceptiveHider):
    """Works on the mission like a drifter (bias U[0.5, 0.8]) until the Detector intervenes nearby: a pulse whose
    centre is within Chebyshev 4 of it, or any wrong accusation. Then it goes NPC-quiet for U{10..30} ticks, moving
    exactly like an NPC of a random archetype (deadline guard still applies)."""

    def _new_episode(self):
        self.bias = float(self.rng.uniform(0.5, 0.8))
        self.quiet_left = 0
        c = self.cfg["npc"]["counts"]
        p = np.array([c[a] for a in ARCHETYPES], float)
        self.npc = self.brain.sample(self.slot, ARCHETYPES[int(self.rng.choice(3, p=p / p.sum()))], self.rng)

    def reset(self, rng):
        super().reset(rng)
        self.npc_prev = None

    def _update(self, obs):
        startled = super()._update(obs)
        if self.npc_prev is not None:
            self.brain.after_commit(self.npc, self.npc_prev, self.pos, self.rng)
        self.npc_prev = self.pos.copy()
        lp = last_pulse(obs, self.geom, self.T)
        near = lp is not None and lp[1] == 1 and max(abs(int(self.pos[0]) - lp[0][0]),
                                                      abs(int(self.pos[1]) - lp[0][1])) <= 4
        if near or obs["last_wrong_accuse"].any():
            self.quiet_left = max(self.quiet_left, int(self.rng.integers(10, 31)))
        return startled

    def _blend(self, ns):
        if self.quiet_left > 0:
            self.quiet_left -= 1
            return self.brain.propose(self.npc, self.positions, self.t, self.rng)
        if self.rng.random() < self.cover.pause_p:
            return 0
        if self.rng.random() < self.bias:
            return self._greedy_step(ns)
        return self.brain._wander(self.cover, int(self.pos[0]), int(self.pos[1]), self.rng)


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
HIDER_BASELINES = ["random", "npc_clone", "visitor_clone", "greedy", "mixed", "bv<beta>",
                   "drifter", "decoy", "shadow", "late_rush", "false_mission", "backtracker", "adaptive"]
DECEPTIVE_HIDERS = {"drifter": DrifterHider, "decoy": DecoyHider, "shadow": ShadowHider, "late_rush": LateRushHider,
                    "false_mission": FalseMissionHider, "backtracker": BacktrackerHider, "adaptive": AdaptiveHider}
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
        if name in DECEPTIVE_HIDERS:
            return DECEPTIVE_HIDERS[name](cfg, geom)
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
