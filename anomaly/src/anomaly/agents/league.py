"""Historical opponent pool with the spec §13.4 retention rule."""
from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch


def weights_hash(net) -> str:
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


class Pool:
    def __init__(self, size: int, keep_recent: int = 5):
        self.size, self.keep_recent = size, keep_recent
        self.entries: list[dict] = []  # {"id", "tick", "net"}
        self._next_id = 0

    def __len__(self):
        return len(self.entries)

    def push(self, net, tick: int):
        frozen = copy.deepcopy(net).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        self.entries.append({"id": self._next_id, "tick": int(tick), "net": frozen})
        self._next_id += 1
        while len(self.entries) > self.size:
            self._evict()

    def _evict(self):
        n = len(self.entries)
        cands = list(range(1, n - self.keep_recent))  # never the first, never the most recent 5
        ticks = np.array([e["tick"] for e in self.entries], float)
        best, best_var = cands[0], np.inf
        for c in cands:
            gaps = np.diff(np.delete(ticks, c))
            v = gaps.var()
            if v < best_var:
                best, best_var = c, v
        self.entries.pop(best)

    def sample(self, rng) -> int:
        return int(rng.integers(len(self.entries)))

    def state(self):
        return {"next_id": self._next_id,
                "entries": [{"id": e["id"], "tick": e["tick"], "weights": e["net"].state_dict()} for e in self.entries]}

    def load(self, state, make_net):
        self._next_id = state["next_id"]
        self.entries = []
        for e in state["entries"]:
            net = make_net()
            from .models import upgrade_state_dict
            net.load_state_dict(upgrade_state_dict(e["weights"]))
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.entries.append({"id": e["id"], "tick": e["tick"], "net": net})

    def hashes(self):
        return [weights_hash(e["net"]) for e in self.entries]


torch_no_grad = torch.no_grad
