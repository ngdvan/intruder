"""Detector action layout, derived from config.

Spec v0.2 (default): [observe | accuse n | push 36]                       -> 1 + n + 36 actions
Easy/tools variant : [observe | accuse n | push 36 | pull 36 | track n]   (pull / track each optional)

The env always receives one integer; `decode` maps it back to (kind, arg).
"""
from __future__ import annotations

OBSERVE, ACCUSE, PUSH, PULL, TRACK = "observe", "accuse", "push", "pull", "track"


class DetectorActions:
    def __init__(self, cfg: dict):
        d = cfg["detector"]
        gc, gr = d["pulse_grid"]
        self.n = int(cfg["world"]["n_dots"])
        self.n_pulse = int(gc) * int(gr)
        self.pull = bool(d.get("pulse_pull", False))
        tr = d.get("track") or {}
        self.track = bool(tr.get("enabled", False))
        self.track_duration = int(tr.get("duration", 10))
        self.track_cooldown = int(tr.get("cooldown", 25))
        # ordered segments after Observe: (kind, size)
        self.segments = [(ACCUSE, self.n), (PUSH, self.n_pulse)]
        if self.pull:
            self.segments.append((PULL, self.n_pulse))
        if self.track:
            self.segments.append((TRACK, self.n))
        self.offset = {}
        o = 1
        for kind, size in self.segments:
            self.offset[kind] = o
            o += size
        self.size = o
        self.kinds = [OBSERVE] + [k for k, _ in self.segments]

    def slice(self, kind) -> slice:
        o = self.offset[kind]
        return slice(o, o + dict(self.segments)[kind])

    def encode(self, kind, arg=None) -> int:
        return 0 if kind == OBSERVE else self.offset[kind] + int(arg)

    def decode(self, a: int):
        a = int(a)
        if a == 0:
            return OBSERVE, None
        for kind, size in self.segments:
            o = self.offset[kind]
            if o <= a < o + size:
                return kind, a - o
        raise ValueError(f"detector action {a} out of range (size {self.size})")
