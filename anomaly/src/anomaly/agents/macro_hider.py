"""Macro-action Hider (log.md 2026-12-22): the policy picks a behaviour each tick instead of a raw move.

Macros (each maps to one legal move; NPC code supplies the motion so the Hider can look like the crowd):
  0 GO      shortest-path step to the next required station (stay on it until credited; after the mission: wander)
  1 WANDER  the wanderer move of an NPC brain (persistent heading)
  2 FOLLOW  follower-like: approach the nearest dot until 2 cells away, then idle or shuffle
  3 STAY
  4 STARTLE the NPC startle response to the last pulse (flee its centre w.p. 0.5, else freeze)
Features: own mission state (private, allowed for the Hider) + how suspicious the Hider looks to the public
suspicion model (public data) + public resources.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..env.geometry import MOVES
from ..env.npc import WANDERER, NPCBrain, flee_move
from .baselines import Policy, decode_positions, decode_tick, last_pulse

N_HMACRO = 5
N_HFEAT = 26
PUBLIC = ["hist_fine", "hist_coarse", "slot_summary", "cleared", "last_wrong_accuse", "scalars"]


@torch.no_grad()
def live_probs(susp_net, obs) -> np.ndarray:
    """Public suspicion p(dot is the Hider) renormalized over live (not cleared) dots."""
    z = susp_net({k: torch.as_tensor(obs[k][None]) for k in PUBLIC})[0].numpy().astype(np.float64)
    live = obs["cleared"] < 0.5
    z = np.where(live, z, -np.inf)
    q = np.exp(z - z[live].max())
    return q / q.sum()


class MacroHiderCore:
    """Per-episode state + feature builder + macro -> move."""

    def __init__(self, cfg, geom):
        self.cfg, self.geom = cfg, geom
        self.T = int(cfg["world"]["horizon"])
        self.brain = NPCBrain(cfg, geom)
        self.dwell_req = int(cfg["mission"]["dwell_required"])
        self.extract = int(cfg["mission"]["extraction_ticks"])
        self.max_guesses = int(cfg["detector"]["guesses"])

    def reset(self, rng):
        self.rng = rng
        self.cover = None
        self.prev = None

    def _read(self, obs):
        self.slot = int(np.argmax(obs["own_slot"]))
        self.positions = decode_positions(obs, self.geom)
        self.pos = self.positions[self.slot]
        self.t = decode_tick(obs, self.T)
        self.progress = int(np.argmax(obs["progress"]))
        self.mission = [int(np.argmax(r)) for r in obs["mission"]]
        self.ns = self.mission[self.progress] if self.progress < len(self.mission) else -1
        if self.cover is None:
            self.cover = self.brain.sample(self.slot, WANDERER, self.rng)
        elif self.prev is not None:
            self.brain.after_commit(self.cover, self.prev, self.pos, self.rng)
        self.prev = self.pos.copy()

    def _plan_left(self):
        if self.ns < 0:
            return 0
        x, y = int(self.pos[0]), int(self.pos[1])
        d = int(self.geom.station_dist[self.ns][y, x])
        rest = self.mission[self.progress:]
        for a, b in zip(rest, rest[1:]):
            sx, sy = self.geom.stations[a]
            d += int(self.geom.station_dist[b][sy, sx])
        return d + self.dwell_req * len(rest) + self.extract

    def features(self, obs, p: np.ndarray) -> np.ndarray:
        self._read(obs)
        own = float(p[self.slot])
        rank = int((p > own).sum())
        sc = obs["scalars"]
        s = obs["slot_summary"][self.slot]
        pr = np.zeros(4, np.float32); pr[self.progress] = 1.0
        x, y = int(self.pos[0]), int(self.pos[1])
        dnext = float(self.geom.station_dist[self.ns][y, x]) if self.ns >= 0 else 0.0
        age = float(sc[7]) if sc[4] > 0.5 else 1.0
        n = len(p)
        f = np.concatenate([[
            own, rank / max(n - 1, 1), float(p.max()), float(rank == 0), own * n, n / 11.0, self.t / self.T,
            float(obs["dwell_ctr"][0]), float(obs["extract_left"][0]),
            np.clip((self.T - self.t - self._plan_left()) / self.T, -1, 1), min(dnext / 20.0, 1.0), float(dnext == 0),
            float(s[20]), min(age, 1.0), float(sc[4] > 0.5 and age * self.T <= 4),
            round(float(sc[1]) * self.max_guesses) / 5.0, float(sc[2]), float(obs["cleared"].mean()),
            float(s[25]) if len(s) > 25 else 0.0, float(s[24]) if len(s) > 24 else 0.0, float(s[19]), float(s[17]),
        ], pr]).astype(np.float32)
        return f

    def move(self, macro: int, obs, mask) -> int:
        g = self.geom
        x, y = int(self.pos[0]), int(self.pos[1])
        a = 0
        if macro == 0:
            if self.ns >= 0:
                sx, sy = g.stations[self.ns]
                if not (x == sx and y == sy):
                    acts = np.flatnonzero(g.legal[y, x, 1:]) + 1
                    dm = g.station_dist[self.ns]
                    vals = np.array([dm[y + MOVES[k][1], x + MOVES[k][0]] for k in acts])
                    c = acts[vals == vals.min()]
                    a = int(c[self.rng.integers(len(c))])
            else:
                a = self.brain._wander(self.cover, x, y, self.rng)
        elif macro == 1:
            a = self.brain._wander(self.cover, x, y, self.rng)
        elif macro == 2:
            P = self.positions
            d2 = ((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2).astype(np.float64)
            d2[self.slot] = np.inf
            c = np.flatnonzero(d2 == d2.min())
            j = int(c[self.rng.integers(len(c))])
            lx, ly = int(P[j, 0]), int(P[j, 1])
            if max(abs(lx - x), abs(ly - y)) > 2:
                acts = np.flatnonzero(g.legal[y, x, 1:]) + 1
                vals = np.array([(x + MOVES[k][0] - lx) ** 2 + (y + MOVES[k][1] - ly) ** 2 for k in acts])
                cc = acts[vals == vals.min()]
                a = int(cc[self.rng.integers(len(cc))])
            elif self.rng.random() < 0.5:
                acts = np.flatnonzero(g.legal[y, x, 1:]) + 1
                a = int(acts[self.rng.integers(len(acts))]) if len(acts) else 0
        elif macro == 4:
            lp = last_pulse(obs, g, self.T)
            if lp is not None and self.rng.random() < 0.5:
                a = flee_move(g, (x, y), lp[0], self.rng)
        return a if mask[a] else 0


class MacroHiderNet(nn.Module):
    def __init__(self, d=64, go_bias: float | None = None):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N_HFEAT, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh())
        self.pi = nn.Linear(d, N_HMACRO)
        self.v = nn.Sequential(nn.Linear(N_HFEAT, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        nn.init.zeros_(self.pi.weight); nn.init.zeros_(self.pi.bias)
        if go_bias is not None:  # init p(GO) = go_bias, rest uniform: exploration that completes missions (log.md)
            rest = (1.0 - go_bias) / (N_HMACRO - 1)
            with torch.no_grad():
                self.pi.bias.copy_(torch.log(torch.tensor([go_bias] + [rest] * (N_HMACRO - 1))))

    def forward(self, f, mmask=None):
        z = self.pi(self.body(f))
        return torch.distributions.Categorical(logits=z), self.v(f).squeeze(-1)


class MacroHider(Policy):
    role = "hider"

    def __init__(self, susp_net, net, cfg, geom, deterministic=False):
        self.susp, self.net, self.core, self.det = susp_net.eval(), net.eval(), MacroHiderCore(cfg, geom), deterministic
        self.gen = torch.Generator()

    def reset(self, rng):
        self.core.reset(rng)
        self.gen.manual_seed(int(rng.integers(2**62)))

    @torch.no_grad()
    def act(self, obs, mask):
        f = self.core.features(obs, live_probs(self.susp, obs))
        dist, _ = self.net(torch.as_tensor(f)[None])
        m = int(dist.probs.argmax(1)[0]) if self.det else int(torch.multinomial(dist.probs, 1, generator=self.gen)[0, 0])
        return self.core.move(m, obs, mask)


def make_macro_hider(spec: str, cfg, geom, deterministic=False) -> MacroHider:
    """"macro:PATH" (checkpoint embeds the suspicion net the Hider uses to judge how suspicious it looks)."""
    from .suspicion import make_suspicion_net
    ck = torch.load(spec[len("macro:"):], map_location="cpu", weights_only=True)
    sn = make_suspicion_net(cfg, geom)
    sn.load_state_dict(ck["suspicion"])
    hn = MacroHiderNet()
    hn.load_state_dict(ck["hider"])
    return MacroHider(sn, hn, cfg, geom, deterministic)
