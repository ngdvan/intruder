"""World state and the exact tick transition (spec §4, §7, §8, §9)."""
from __future__ import annotations

import numpy as np

from .geometry import MOVES, Geometry
from .actions import ACCUSE, PULL, PUSH, TRACK, DetectorActions
from .npc import ARCHETYPES, NPCBrain, flee_move, pull_move
from .observations import PublicState, private_hider_obs
from .rng import RNGStreams

DETECTED = "DETECTED"
EXTRACTED = "EXTRACTED"
DEADLINE = "DEADLINE_MISSION_FAILED"
OUT_OF_GUESSES = "OUT_OF_GUESSES"  # detector.last_miss_ends: a wrong last accusation ends the episode (web rule)
OBSERVE = 0


class InvalidActionError(ValueError):
    pass


def decode_detector_action(a: int, n: int = 30):
    """Legacy helper for the spec v0.2 layout; prefer World.acts.decode."""
    if a == 0:
        return ("observe", None)
    if 1 <= a <= n:
        return ("accuse", a - 1)
    return ("pulse", a - 1 - n)


class World:
    def __init__(self, cfg: dict, geom: Geometry | None = None, robust_eval: bool = False):
        self.cfg = cfg
        self.geom = geom or Geometry(cfg)
        self.brain = NPCBrain(cfg, self.geom)
        self.n = int(cfg["world"]["n_dots"])
        self.T = int(cfg["world"]["horizon"])
        self.dwell_req = int(cfg["mission"]["dwell_required"])
        self.extract_ticks = int(cfg["mission"]["extraction_ticks"])
        self.mission_len = int(cfg["mission"]["length"])
        self.robust_eval = robust_eval
        self.acts = DetectorActions(cfg)
        self.invalid_action_count = 0
        excl = int(cfg["world"]["spawn_exclusion_cheb"])
        self.spawn_cells = [
            c for c in self.geom.free_cells
            if all(max(abs(c[0] - int(s[0])), abs(c[1] - int(s[1]))) > excl for s in self.geom.stations)
        ]

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int):
        cfg, g, n = self.cfg, self.geom, self.n
        self.seed = int(seed)
        self.rng = RNGStreams(seed, n)
        idx = self.rng.spawn.choice(len(self.spawn_cells), size=n, replace=False)
        self.pos = np.array([self.spawn_cells[i] for i in idx], dtype=np.int64)
        self.hider_slot = int(self.rng.slots.integers(n))
        npc_slots = [s for s in range(n) if s != self.hider_slot]
        npc_cfg = cfg["npc"]
        if npc_cfg["archetype_sampling"] == "fixed_counts":
            multiset = [a for a in ARCHETYPES for _ in range(int(npc_cfg["counts"][a]))]
            assert len(multiset) == n - 1
            perm = self.rng.archetype.permutation(len(multiset))
            archs = [multiset[i] for i in perm]
        else:
            p = np.array([npc_cfg["binomial_p"][a] for a in ARCHETYPES], dtype=float)
            archs = [ARCHETYPES[i] for i in self.rng.archetype.choice(3, size=n - 1, p=p / p.sum())]
        self.archetype = [None] * n
        self.npcs = {}
        for s, a in zip(npc_slots, archs):
            self.archetype[s] = a
            self.npcs[s] = self.brain.sample(s, a, self.rng.npc[s])
        self.npc_slots = npc_slots
        self.mission = [int(x) for x in self.rng.mission.choice(g.n_stations, size=self.mission_len, replace=False)]
        self.progress = 0
        self.dwell_ctr = 0
        self.t_c = -1
        self.credit_ticks: list[int] = []
        self.t = 0
        self.done = False
        self.outcome = None
        self.terminal_tick = None
        self.pub = PublicState(cfg, g, self.pos.copy())
        self.events: list[dict] = []  # public event log [{t, type, ...}]
        self.invalid_action_count = 0
        self.n_accusations = 0
        self.correct_accusation = False
        self.pulse_hider_affected: list[bool] = []
        return self

    # ------------------------------------------------------------- masks/obs
    def hider_mask(self) -> np.ndarray:
        x, y = self.pos[self.hider_slot]
        return self.geom.legal[y, x].copy()

    def detector_mask(self) -> np.ndarray:
        return self.pub.detector_mask()

    def extract_left(self) -> int:
        if self.t_c < 0:
            return 0
        return max(0, self.t_c + self.extract_ticks - self.t + 1)

    def observations(self):
        pub = self.pub.build()
        priv = private_hider_obs(self.cfg, self.hider_slot, self.mission, self.progress, self.dwell_ctr,
                                 self.extract_left(), self.geom, self.pos[self.hider_slot])
        obs_h = dict(pub)
        obs_h.update(priv)
        return obs_h, pub

    # ------------------------------------------------------------------ step
    def _check(self, a, mask, who):
        if 0 <= a < len(mask) and mask[a]:
            return a
        if self.robust_eval:
            self.invalid_action_count += 1
            return 0
        raise InvalidActionError(f"{who} action {a} illegal at t={self.t} (mask={np.flatnonzero(mask).tolist()})")

    def step(self, a_h: int, a_d: int):
        """One tick (spec §9.1). Returns outcome string or None."""
        assert not self.done, "no tick after terminal"
        g, n, t = self.geom, self.n, self.t
        a_h = self._check(int(a_h), self.hider_mask(), "hider")
        a_d = self._check(int(a_d), self.detector_mask(), "detector")

        # 2. proposals
        prop = np.zeros(n, np.int64)
        prop[self.hider_slot] = a_h
        for s in self.npc_slots:
            prop[s] = self.brain.propose(self.npcs[s], self.pos, t, self.rng.npc[s])

        kind, arg = self.acts.decode(a_d)
        # 3. accusation
        if kind == ACCUSE:
            self.n_accusations += 1
            if arg == self.hider_slot:
                self.correct_accusation = True
                self.events.append({"t": t, "type": "accuse_correct", "slot": arg})
                return self._terminate(DETECTED)
            self.pub.record_accuse_wrong(t, arg)
            self.events.append({"t": t, "type": "accuse_wrong", "slot": arg})
            if self.cfg["detector"].get("last_miss_ends", False) and self.pub.guesses <= 0:
                return self._terminate(OUT_OF_GUESSES)  # before pulses, movement and dwell credit
        # 4. pulse
        pulsed = None
        if kind in (PUSH, PULL):
            c = g.pulse_centers[arg]
            self.pub.record_pulse(t, arg, kind)
            pulsed = np.flatnonzero(np.max(np.abs(self.pos - c), axis=1) <= g.pulse_radius)
            force = flee_move if kind == PUSH else pull_move
            for s in pulsed:  # sorted slot order, same rule for every dot -> role-neutral
                prop[s] = force(g, self.pos[s], c, self.rng.pulse)
            self.pulse_hider_affected.append(bool(self.hider_slot in set(pulsed.tolist())))
            ev = {"t": t, "type": "pulse", "center": int(arg)}
            if self.acts.pull:
                ev["mode"] = kind
            self.events.append(ev)
        # 4b. track (public, no effect on movement)
        if kind == TRACK:
            self.pub.record_track(t, arg)
            self.events.append({"t": t, "type": "track", "slot": int(arg)})

        # 5. movement
        new = self.resolve(self.pos, prop)
        old = self.pos
        self.pos = new
        # 6. updates
        for s in self.npc_slots:
            self.brain.after_commit(self.npcs[s], old[s], new[s], self.rng.npc[s])
        if pulsed is not None:
            c = g.pulse_centers[arg]
            for s in pulsed:
                if s != self.hider_slot:
                    self.brain.on_pulse(self.npcs[s], c, self.rng.npc[s])
        self.pub.advance(new.copy())
        self._credit(t)
        # 7/8. terminal checks
        if self.t_c >= 0 and t >= self.t_c + self.extract_ticks:
            return self._terminate(EXTRACTED)
        if t >= self.T - 1:
            return self._terminate(DEADLINE)
        self.t = t + 1
        return None

    def resolve(self, P: np.ndarray, prop: np.ndarray) -> np.ndarray:
        """Simultaneous move resolution, spec §4.2."""
        g = self.geom
        W = g.W
        tgt = P.copy()
        for i in range(len(P)):
            a = int(prop[i])
            x, y = int(P[i, 0]), int(P[i, 1])
            if a != 0 and g.legal[y, x, a]:
                tgt[i, 0] = x + MOVES[a][0]
                tgt[i, 1] = y + MOVES[a][1]
        cell0 = P[:, 1] * W + P[:, 0]
        cellt = tgt[:, 1] * W + tgt[:, 0]
        occ0 = np.zeros(W * g.H, bool)
        occ0[cell0] = True
        moving = cellt != cell0
        blocked = moving & occ0[cellt]
        tgt[blocked] = P[blocked]
        moving &= ~blocked
        movers = np.flatnonzero(moving)
        if len(movers) > 1:
            cells = cellt[movers]
            uniq, counts = np.unique(cells, return_counts=True)
            for c in uniq[counts > 1]:  # sorted target cells
                grp = movers[cells == c]  # sorted by slot
                w = grp[int(self.rng.collision.integers(len(grp)))]
                for i in grp:
                    if i != w:
                        tgt[i] = P[i]
        return tgt

    def _credit(self, t):
        if self.progress >= self.mission_len:
            return
        hx, hy = self.pos[self.hider_slot]
        sx, sy = self.geom.stations[self.mission[self.progress]]
        if hx == sx and hy == sy:
            self.dwell_ctr += 1
        else:
            self.dwell_ctr = 0
        if self.dwell_ctr >= self.dwell_req:
            self.progress += 1
            self.dwell_ctr = 0
            self.credit_ticks.append(t)
            if self.progress == self.mission_len:
                self.t_c = t

    def _terminate(self, outcome):
        self.done = True
        self.outcome = outcome
        self.terminal_tick = self.t
        return outcome

    def payoffs(self) -> tuple[float, float]:
        r = self.cfg["rewards"]
        key = {DETECTED: "detected", EXTRACTED: "extracted", DEADLINE: "mission_failed",
               OUT_OF_GUESSES: "extracted"}[self.outcome]  # a lost last guess pays like an escape
        return float(r[key][0]), float(r[key][1])

    def revelation(self) -> dict:
        assert self.done, "revelation only after termination"
        names = self.geom.station_names
        return {
            "hider_slot": self.hider_slot,
            "mission": [names[m] for m in self.mission],
            "progress": self.progress,
            "credit_ticks": self.credit_ticks,
            "npc_archetypes": [a if a is not None else "HIDER" for a in self.archetype],
        }
