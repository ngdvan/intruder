"""Browser game controller (runs in Pyodide and CPython). Two roles for the human:

  role "detector": human Detector vs trained Hider (NumpyHider)
  role "hider":    human Hider vs trained Detector (NumpyDetector)

Only NumPy + the env package are needed (no torch). Both network forward passes are reimplemented in NumPy from
exported weights (scripts/export_web.py verifies them against PyTorch).

Information boundary: the AI Detector is fed `World.observations()[1]`, the public observation only. `state()` returns
only public data until the episode terminates, except in role "hider", where the human IS the Hider and gets a `me`
block with their own slot, mission and progress (never in role "detector"). The Hider's identity, mission and
progress for the other role are added in the terminal `reveal` block only.
"""
from __future__ import annotations

import io
import json

import numpy as np

from .actions import ACCUSE, OBSERVE, PULL, PUSH, TRACK
from .crowd import config_for_dots, guesses_for  # noqa: F401  (guesses_for re-exported for old callers)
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


def _masked_softmax(z, m):
    z = np.where(m, z, -1e9)
    z = z - z.max()
    p = np.exp(z) * m
    return p / p.sum()


class NumpyDetector:
    """NumPy port of DetectorNet (factorized: type -> target within the segment, spec §11.3)."""

    def __init__(self, w: dict, acts):
        self.w = {k: np.asarray(v, np.float32) for k, v in w.items()}
        self.acts = acts

    def _lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _encode(self, o):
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
        return e, g

    def dist(self, o, mask):
        """(type probs over [observe, *segments], [target probs per segment]) with the env's masks applied."""
        e, g = self._encode(o)
        n = e.shape[0]
        type_m = [bool(mask[0])]
        targets = []
        for kind, _ in self.acts.segments:
            seg = mask[self.acts.slice(kind)]
            type_m.append(bool(seg.any()))
            if kind in (ACCUSE, TRACK):
                eg = np.concatenate([e, np.broadcast_to(g, (n, g.shape[0]))], 1)
                z = self._lin(_relu(self._lin(eg, f"heads.{kind}.0")), f"heads.{kind}.2")[:, 0]
            else:
                z = self._lin(_relu(self._lin(g, f"heads.{kind}.0")), f"heads.{kind}.2")
            targets.append(_masked_softmax(z, seg) if seg.any() else np.zeros_like(z))
        pt = _masked_softmax(self._lin(g, "type_head"), np.array(type_m))
        return pt, targets

    def probs_full(self, o, mask) -> np.ndarray:
        pt, targets = self.dist(o, mask)
        return np.concatenate([pt[:1]] + [pt[i + 1] * t for i, t in enumerate(targets)])

    def sample(self, o, mask, rng) -> int:
        pt, targets = self.dist(o, mask)
        ty = int(rng.choice(len(pt), p=pt))
        if ty == 0:
            return 0
        kind, _ = self.acts.segments[ty - 1]
        return self.acts.encode(kind, int(rng.choice(len(targets[ty - 1]), p=targets[ty - 1])))


class Game:
    def __init__(self, cfg: dict, weights_npz: bytes, detector_npz: bytes | None = None):
        self.base_cfg = cfg
        self.geom = Geometry(cfg)
        self.hider = NumpyHider(dict(np.load(io.BytesIO(bytes(weights_npz)))))
        self.det_w = dict(np.load(io.BytesIO(bytes(detector_npz)))) if detector_npz is not None else None
        self.role = "detector"
        self._build(cfg)

    def _build(self, cfg):
        self.cfg = cfg
        self.world = World(cfg, self.geom, robust_eval=True)
        self.acts = self.world.acts
        self.detector = NumpyDetector(self.det_w, self.acts) if self.det_w is not None else None
        self.history = []
        self.last_ai = None

    def set_role(self, role: str) -> str:
        """Which side the human plays: "detector" (default) or "hider" (needs exported detector weights)."""
        if role == "hider" and self.detector is None:
            raise ValueError("no detector weights exported")
        self.role = "hider" if role == "hider" else "detector"
        return self.role

    def configure(self, n_npc: int) -> str:
        """Change the crowd size (n_npc NPCs + 1 Hider). The Hider net is permutation-equivariant over dots, so the
        same weights run for any count; NPC archetypes are sampled independently (binomial), keeping dots exchangeable."""
        n_npc = int(max(1, min(int(n_npc), 20)))
        cfg = config_for_dots(self.base_cfg, n_npc + 1)
        cfg["detector"]["guesses"] = guesses_for(n_npc + 1)  # web rule, whatever the exported config says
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
        self.last_ai = None
        return self.state()

    def move(self, a_h: int) -> str:
        """Role "hider": the human Hider's move (0 = stay, 1..8 = MOVES); the AI Detector answers in the same tick."""
        w = self.world
        if w.done or self.role != "hider":
            return self.state()
        a_h = int(a_h)
        if not (0 <= a_h < 9) or not w.hider_mask()[a_h]:
            a_h = 0  # blocked direction: stay (the UI only offers legal moves; be safe anyway)
        _, od = w.observations()  # public observation only
        a_d = self.detector.sample(od, w.detector_mask(), w.rng.policy_D)
        self.last_ai = self.acts.decode(a_d)
        w.step(a_h, a_d)
        self.history.append(w.pos.tolist())
        return self.state()

    def step(self, kind: str, arg: int = -1) -> str:
        w = self.world
        if w.done or self.role != "detector":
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
            "role": self.role,
        }
        if self.role == "hider":  # the human is the Hider: their own private view (never sent in role "detector")
            s["me"] = {"slot": int(w.hider_slot), "mission": [self.geom.station_names[i] for i in w.mission],
                       "progress": int(w.progress), "dwell": int(w.dwell_ctr), "extract_left": int(w.extract_left()),
                       "legal": [bool(b) for b in w.hider_mask()]}
            if self.last_ai is not None:  # the AI Detector's last action (public: it shows up as an event anyway)
                s["ai"] = {"kind": self.last_ai[0], "arg": -1 if self.last_ai[1] is None else int(self.last_ai[1])}
        if w.done:  # revelation only after termination
            ph, pd = w.payoffs()
            s["reveal"] = {"outcome": w.outcome, "tick": int(w.terminal_tick), "hider_slot": int(w.hider_slot),
                           "mission": [self.geom.station_names[i] for i in w.mission], "progress": int(w.progress),
                           "credit_ticks": [int(x) for x in w.credit_ticks], "t_c": int(w.t_c),
                           "payoff": {"hider": ph, "detector": pd}, "path": [h[w.hider_slot] for h in self.history]}
        return json.dumps(s)
