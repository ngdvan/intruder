"""Masked categorical and the factorized Detector distribution (spec §11.3)."""
from __future__ import annotations

import torch

NEG = -1e9


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, logits, torch.full_like(logits, NEG))


class MaskedCategorical:
    def __init__(self, logits, mask):
        self.logits = masked_logits(logits, mask)
        self.logp_all = torch.log_softmax(self.logits, -1)
        self.mask = mask

    def sample(self, generator=None):
        p = self.logp_all.exp()
        return torch.multinomial(p, 1, generator=generator).squeeze(-1)

    def mode(self):
        return self.logits.argmax(-1)

    def log_prob(self, a):
        return self.logp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)

    def entropy(self):
        p = self.logp_all.exp()
        return -(torch.where(self.mask, p * self.logp_all, torch.zeros_like(p))).sum(-1)


class FactorizedDetectorDist:
    """type in {observe, <segment kinds...>} then target within the segment.

    Spec v0.2 layout: segments = [accuse(n), push(36)] -> env action 0 | 1+slot | 1+n+center.
    `target_logits` is one tensor per segment, in layout order; `sizes` their widths.
    """

    def __init__(self, type_logits, target_logits, mask, sizes=None, n: int = 30):
        if not isinstance(target_logits, (list, tuple)):  # legacy call: (type, acc, pulse, mask)
            target_logits, mask = [target_logits, mask], sizes
            sizes = None
        sizes = sizes or [t.shape[-1] for t in target_logits]
        self.sizes = list(sizes)
        self.offsets = [1]
        for z in self.sizes[:-1]:
            self.offsets.append(self.offsets[-1] + z)
        seg_m = [mask[:, o : o + z] for o, z in zip(self.offsets, self.sizes)]
        type_m = torch.stack([mask[:, 0]] + [m.any(-1) for m in seg_m], -1)
        self.type = MaskedCategorical(type_logits, type_m)
        # a fully masked segment gets a dummy all-true target mask so it stays finite (its type prob is ~0)
        self.targets = [MaskedCategorical(tl, torch.where(type_m[:, i + 1 : i + 2], m, torch.ones_like(m)))
                        for i, (tl, m) in enumerate(zip(target_logits, seg_m))]
        self.type_mask = type_m
        self.n = n

    @property
    def acc(self):
        return self.targets[0]

    @property
    def pul(self):
        return self.targets[1]

    def _compose(self, ty, tg):
        a = torch.zeros_like(ty)
        for i, (o, t) in enumerate(zip(self.offsets, tg)):
            a = torch.where(ty == i + 1, o + t, a)
        return a

    def sample(self, generator=None):
        return self._compose(self.type.sample(generator), [t.sample(generator) for t in self.targets])

    def mode(self):
        """Deterministic: argmax type, then argmax target."""
        return self._compose(self.type.mode(), [t.mode() for t in self.targets])

    def _split(self, a):
        ty = torch.zeros_like(a)
        for i, o in enumerate(self.offsets):
            ty = torch.where(a >= o, i + 1, ty)
        return ty

    def log_prob(self, a):
        ty = self._split(a)
        lp = self.type.log_prob(ty)
        lp_t = torch.zeros_like(lp)
        for i, (o, z, t) in enumerate(zip(self.offsets, self.sizes, self.targets)):
            lp_t = torch.where(ty == i + 1, t.log_prob((a - o).clamp(0, z - 1)), lp_t)
        return lp + lp_t

    def entropy_parts(self):
        pt = self.type.logp_all.exp()
        h_type = self.type.entropy()
        h_target = sum(pt[:, i + 1] * t.entropy() for i, t in enumerate(self.targets))
        return h_type, h_target

    def probs_full(self):
        """Full action distribution in env order (for display / brute-force tests)."""
        pt = self.type.logp_all.exp()
        return torch.cat([pt[:, :1]] + [t.logp_all.exp() * pt[:, i + 1 : i + 2] for i, t in enumerate(self.targets)], -1)
