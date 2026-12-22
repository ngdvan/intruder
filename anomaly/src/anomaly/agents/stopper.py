"""PPO stopping policy on top of the suspicion model ("when" learned, "who" supervised; log.md 2026-12-22).

Four macro actions (crowd-size independent):
  0 OBSERVE | 1 ACCUSE the top live suspect | 2 PUSH at the centre nearest the top two live suspects |
  3 PUSH at the centre nearest the top suspect
Features: a fixed-size vector built from the suspicion probabilities (public) and public resources only.
Everything here reads public observations only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..env.actions import PUSH, DetectorActions
from .baselines import Policy, decode_positions, decode_tick

N_MACRO = 4
N_FEAT = 20
OBSERVE_BIAS = [0.91, 0.03, 0.03, 0.03]  # init: accuse w.p. 0.03 per tick (first accusation ~ tick 30 on average)


class StopperFeatures:
    """Per-episode feature builder. update(obs, p) must be called once per tick, in order."""

    def __init__(self, cfg, geom):
        self.T = int(cfg["world"]["horizon"])
        self.max_guesses = int(cfg["detector"]["guesses"])
        self.max_charges = int(cfg["detector"]["pulse_charges"])
        self.geom = geom
        self.push = DetectorActions(cfg).slice(PUSH)

    def reset(self):
        self.p1_hist = []
        self.top_prev, self.streak = -1, 0

    def update(self, obs, p: np.ndarray, mask: np.ndarray) -> np.ndarray:
        live = obs["cleared"] < 0.5
        n, nl = len(p), int(live.sum())
        order = np.argsort(-p, kind="stable")
        top = int(order[0])
        ps = np.sort(p[live])[::-1]
        p1 = float(ps[0]); p2 = float(ps[1]) if nl > 1 else 0.0; p3 = float(ps[2]) if nl > 2 else 0.0
        self.streak = self.streak + 1 if top == self.top_prev else 1
        self.top_prev = top
        self.p1_hist.append(p1)
        h = self.p1_hist
        q = p[live]
        ent = float(-(q * np.log(np.maximum(q, 1e-12))).sum() / np.log(max(nl, 2)))
        sc = obs["scalars"]
        t = decode_tick(obs, self.T)
        guesses = int(round(sc[1] * self.max_guesses))
        s = obs["slot_summary"][top]
        f = np.array([
            p1, p2, p3, p1 - p2, ent, nl / 11.0, 1.0 / max(nl, 1),
            t / self.T, guesses / 5.0, float(guesses <= 1), sc[2], float(mask[self.push].any()),
            min(sc[7], 1.0) if sc[4] > 0.5 else 1.0,          # age of the last pulse (1 = never)
            min(self.streak / 30.0, 1.0),
            p1 - (h[-6] if len(h) >= 6 else h[0]), p1 - (h[-11] if len(h) >= 11 else h[0]),
            s[25] if len(s) > 25 else 0.0, s[24] if len(s) > 24 else 0.0,  # top suspect: distinct / total visits
            s[20], n / 11.0,                                   # top suspect inside the last pulse; crowd size
        ], np.float32)
        return f

    def env_action(self, macro: int, obs, p: np.ndarray, mask: np.ndarray) -> int:
        order = np.argsort(-p, kind="stable")
        top = int(order[0])
        if macro == 1 and mask[1 + top]:
            return 1 + top
        if macro in (2, 3) and mask[self.push].any():
            pos = decode_positions(obs, self.geom)
            live = obs["cleared"] < 0.5
            sel = [int(i) for i in order if live[i]][: (2 if macro == 2 else 1)]
            mid = pos[sel].mean(0)
            c = self.geom.pulse_centers
            j = int(np.argmin((c[:, 0] - mid[0]) ** 2 + (c[:, 1] - mid[1]) ** 2))
            if mask[self.push.start + j]:
                return self.push.start + j
        return 0

    def macro_mask(self, mask: np.ndarray) -> np.ndarray:
        pa = bool(mask[self.push].any())
        return np.array([True, True, pa, pa])


class StopperNet(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N_FEAT, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh())
        self.pi = nn.Linear(d, N_MACRO)
        self.v = nn.Sequential(nn.Linear(N_FEAT, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        nn.init.zeros_(self.pi.weight)
        with torch.no_grad():
            self.pi.bias.copy_(torch.log(torch.tensor(OBSERVE_BIAS)))

    def forward(self, f, mmask):
        z = self.pi(self.body(f)).masked_fill(~mmask, -1e9)
        return torch.distributions.Categorical(logits=z), self.v(f).squeeze(-1)


class StopperDetector(Policy):
    """Plays a trained stopper (stochastic by default, like the other learned policies)."""

    role = "detector"

    def __init__(self, susp_net, stop_net, cfg, geom, deterministic=False):
        from .suspicion import ThresholdDetector
        self.prob = ThresholdDetector(susp_net, cfg, geom)  # reused only for its probs()
        self.net, self.feat, self.det = stop_net.eval(), StopperFeatures(cfg, geom), deterministic
        self.gen = torch.Generator()

    def reset(self, rng):
        self.feat.reset()
        self.gen.manual_seed(int(rng.integers(2**62)))

    @torch.no_grad()
    def act(self, obs, mask):
        p = self.prob.probs(obs)
        f = self.feat.update(obs, p, mask)
        dist, _ = self.net(torch.as_tensor(f)[None], torch.as_tensor(self.feat.macro_mask(mask))[None])
        m = int(dist.probs.argmax(1)[0]) if self.det else int(torch.multinomial(dist.probs, 1, generator=self.gen)[0, 0])
        return self.feat.env_action(m, obs, p, mask)


def make_stopper_detector(spec: str, cfg, geom, deterministic=False) -> StopperDetector:
    """"stop:PATH" -> StopperDetector (the checkpoint embeds both the suspicion and the stopper weights)."""
    from .suspicion import make_suspicion_net
    ck = torch.load(spec[len("stop:"):], map_location="cpu", weights_only=True)
    sn = make_suspicion_net(cfg, geom)
    sn.load_state_dict(ck["suspicion"])
    st = StopperNet()
    st.load_state_dict(ck["stopper"])
    return StopperDetector(sn.eval(), st, cfg, geom, deterministic)
