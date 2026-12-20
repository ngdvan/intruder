"""Named RNG streams spawned from one SeedSequence (spec §15.3).

Per-dot streams are indexed by *slot* (30 of them); the Hider's slot stream is simply unused, so NPC randomness
does not depend on which slot is the Hider.
"""
from __future__ import annotations

import numpy as np

NAMED = ["spawn", "slots", "archetype", "mission", "collision", "pulse", "policy_H", "policy_D", "matchup", "npc_params"]


class RNGStreams:
    def __init__(self, seed: int, n_dots: int = 30):
        ss = np.random.SeedSequence(int(seed))
        children = ss.spawn(len(NAMED) + n_dots)
        for name, child in zip(NAMED, children[: len(NAMED)]):
            setattr(self, name, np.random.Generator(np.random.PCG64(child)))
        self.npc = [np.random.Generator(np.random.PCG64(c)) for c in children[len(NAMED):]]

    def state(self) -> dict:
        d = {n: getattr(self, n).bit_generator.state for n in NAMED}
        d["npc"] = [g.bit_generator.state for g in self.npc]
        return d
