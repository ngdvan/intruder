"""Browser game controller: human Detector vs trained Hider (runs in Pyodide and CPython).

Only NumPy + the env package are needed (no torch). The Hider network forward pass is reimplemented in NumPy from
exported weights (see scripts/export_web.py, which verifies it against PyTorch).

Information boundary: `state()` returns only public data until the episode terminates; the Hider's slot, mission and
progress are added in the terminal `reveal` block only.
"""
from __future__ import annotations

import copy
import io
import json

import numpy as np

from .actions import ACCUSE, OBSERVE, PULL, PUSH, TRACK
from .geometry import Geometry
from .world import World


def _relu(x):
    return np.maximum(x, 0.0)


class NumpyHider:
    """NumPy port of HiderNet (nav + track variant) actor head."""

    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, np.float32) for k, v in w.items()}

    def _lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def logits(self, o: dict) -> np.ndarray:
        n = o["cleared"].shape[0]
        parts = [o["hist_fine"].reshape(n, -1), o["hist_coarse"].reshape(n, -1), o["slot_summary"],
                 o["cleared"][:, None], o["last_wrong_accuse"][:, None]]
        if "tracked" in o:
            parts.append(o["tracked"][:, None])
        x = np.concatenate(parts, 1).astype(np.float32)
        h = _relu(self._lin(x, "enc.ent.0"))
        h = _relu(self._lin(h, "enc.ent.2"))
        mu = h.mean(-1, keepdims=True)
        var = ((h - mu) ** 2).mean(-1, keepdims=True)
        e = (h - mu) / np.sqrt(var + 1e-5) * self.w["enc.ent.4.weight"] + self.w["enc.ent.4.bias"]
        sc = _relu(self._lin(o["scalars"], "enc.sc.0"))
        g = np.concatenate([e.mean(0), e.max(0), self.w["conv_m"], sc])
        own = (e * o["own_slot"][:, None]).sum(0)
        pv = [o["mission"].reshape(-1), o["progress"], o["dwell_ctr"], o["extract_left"]]
        if self.w["priv.0.weight"].shape[1] == 34:
            pv.append(o["nav"])
        p = _relu(self._lin(np.concatenate(pv).astype(np.float32), "priv.0"))
        hh = np.concatenate([own, g, p])
        return self._lin(_relu(self._lin(hh, "pi.0")), "pi.2")

    def probs(self, o, mask) -> np.ndarray:
        z = np.where(mask, self.logits(o), -1e9)
        z = z - z.max()
        p = np.exp(z) * mask
        return p / p.sum()


def guesses_for(n_dots: int) -> int:
    """Accusations allowed in the web game: 30% of all dots, rounded up, clamped to 1..5.
    Integer form of ceil(0.3 * n) (0.3 * 10 is 3.0000000000000004 in floating point)."""
    return max(1, min(5, (3 * int(n_dots) + 9) // 10))


class Game:
    def __init__(self, cfg: dict, weights_npz: bytes):
        self.base_cfg = cfg
        self.geom = Geometry(cfg)
        self.hider = NumpyHider(dict(np.load(io.BytesIO(bytes(weights_npz)))))
        self._build(cfg)

    def _build(self, cfg):
        self.cfg = cfg
        self.world = World(cfg, self.geom, robust_eval=True)
        self.acts = self.world.acts
        self.history = []

    def configure(self, n_npc: int) -> str:
        """Change the crowd size (n_npc NPCs + 1 Hider). The Hider net is permutation-equivariant over dots, so the
        same weights run for any count; NPC archetypes are sampled independently (binomial), keeping dots exchangeable."""
        n_npc = int(max(1, min(int(n_npc), 20)))
        cfg = copy.deepcopy(self.base_cfg)
        cfg["world"]["n_dots"] = n_npc + 1
        cfg["npc"]["archetype_sampling"] = "binomial"
        cfg["detector"]["guesses"] = guesses_for(n_npc + 1)
        self._build(cfg)
        return self.geometry_json()

    # ---------------------------------------------------------------- api (JSON strings for JS)
    def geometry_json(self) -> str:
        g = self.geom
        d = self.cfg["detector"]
        return json.dumps({
            "width": g.W, "height": g.H,
            "walls": [[int(x), int(y)] for y in range(g.H) for x in range(g.W) if not g.free[y, x]],
            "stations": {n: [int(s[0]), int(s[1])] for n, s in zip(g.station_names, g.stations)},
            "pulse_centers": g.pulse_centers.tolist(), "pulse_radius": g.pulse_radius,
            "pulse_grid": d["pulse_grid"], "n_dots": int(self.cfg["world"]["n_dots"]),
            "rules": {"guesses": d["guesses"], "pulse_charges": d["pulse_charges"], "pulse_cooldown": d["pulse_cooldown"],
                      "pull": self.acts.pull, "track": self.acts.track, "track_duration": self.acts.track_duration,
                      "track_cooldown": self.acts.track_cooldown, "horizon": int(self.cfg["world"]["horizon"]),
                      "extraction_ticks": int(self.cfg["mission"]["extraction_ticks"]),
                      "dwell_required": int(self.cfg["mission"]["dwell_required"])},
        })

    def new(self, seed: int) -> str:
        self.world.reset(int(seed))
        self.history = [self.world.pos.tolist()]
        return self.state()

    def step(self, kind: str, arg: int = -1) -> str:
        w = self.world
        if w.done:
            return self.state()
        a_d = 0 if kind == OBSERVE else self.acts.encode(kind, int(arg))
        if not w.detector_mask()[a_d]:
            a_d = 0  # UI only offers legal actions; be safe anyway
        oh, _ = w.observations()
        p = self.hider.probs(oh, w.hider_mask())
        a_h = int(w.rng.policy_H.choice(9, p=p))
        w.step(a_h, a_d)
        self.history.append(w.pos.tolist())
        return self.state()

    def peek(self) -> int:
        """Practice mode only: the Hider's slot (the UI marks such games as unscored)."""
        return int(self.world.hider_slot)

    def state(self) -> str:
        w = self.world
        pub = w.pub
        m = w.detector_mask()
        s = {
            "t": int(w.t if not w.done else w.terminal_tick),
            "positions": w.pos.tolist(),
            "cleared": [int(i) for i in np.flatnonzero(pub.cleared)],
            "events": w.events,
            "guesses": int(pub.guesses), "charges": int(pub.charges),
            "pulse_cd": max(0, pub.next_pulse - pub.t), "track_cd": max(0, pub.next_track - pub.t),
            "tracked": int(pub.tracked_slot()),
            "can": {"accuse": bool(m[self.acts.slice(ACCUSE)].any()), "pulse": bool(m[self.acts.slice(PUSH)].any()),
                    "track": bool(self.acts.track and m[self.acts.slice(TRACK)].any())},
            "done": bool(w.done),
        }
        if w.done:  # revelation only after termination
            ph, pd = w.payoffs()
            s["reveal"] = {"outcome": w.outcome, "tick": int(w.terminal_tick), "hider_slot": int(w.hider_slot),
                           "mission": [self.geom.station_names[i] for i in w.mission], "progress": int(w.progress),
                           "credit_ticks": [int(x) for x in w.credit_ticks], "t_c": int(w.t_c),
                           "payoff": {"hider": ph, "detector": pd}, "path": [h[w.hider_slot] for h in self.history]}
        return json.dumps(s)
