"""Suspicion-model Detector ("who" by supervised learning, "when" by a threshold rule; log.md 2026-12-22).

SuspicionNet maps the PUBLIC Detector observation to one logit per dot: p(dot is the Hider | public history).
It is trained by supervised learning (training/suspicion.py); the true Hider slot is used only as the training
label there, never as an input. Everything in this file reads public observations only.

ThresholdDetector plays with it:
  * accuse the top live suspect when its probability >= tau (>= tau_last when only one guess is left);
  * otherwise, from tick `pulse_from` on, push-pulse at the centre nearest the top two live suspects whenever a pulse
    is allowed (charges and cooldown come from the action mask);
  * otherwise observe. It never accuses just because time runs out (waiting until the deadline beats guessing
    against a Hider that does not finish its mission).
Cleared dots are removed and the remaining probabilities renormalized; the net always sees cleared = 0 and
last_wrong_accuse = 0, as in its training data (a wrong accusation carries no information beyond elimination).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..env.actions import PUSH, DetectorActions
from .baselines import Policy, decode_positions, decode_tick
from .models import Encoder, collate


class SuspicionNet(nn.Module):
    def __init__(self, static_map, n_scalars: int, n_summary: int, d_ent: int = 128):
        super().__init__()
        self.enc = Encoder(static_map, d_ent=d_ent, n_scalars=n_scalars, track=False, n_summary=n_summary)
        self.head = nn.Sequential(nn.Linear(self.enc.d_ent + self.enc.d_g, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, o):
        o = dict(o, cleared=torch.zeros_like(o["cleared"]), last_wrong_accuse=torch.zeros_like(o["last_wrong_accuse"]))
        e, g = self.enc(o)
        x = torch.cat([e, g.unsqueeze(1).expand(-1, e.shape[1], -1)], -1)
        return self.head(x).squeeze(-1)  # (B, N) logits


def make_suspicion_net(cfg, geom) -> SuspicionNet:
    from ..env.observations import summary_width
    from .models import n_scalars
    a = DetectorActions(cfg)
    assert not a.track and not a.pull, "suspicion Detector is built for the simple tool set (push pulses only)"
    return SuspicionNet(geom.static_map, n_scalars=n_scalars(cfg), n_summary=summary_width(cfg))


def load_suspicion_net(path, cfg, geom) -> SuspicionNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = make_suspicion_net(cfg, geom)
    net.load_state_dict(ck["model"])
    return net.eval()


class ThresholdDetector(Policy):
    role = "detector"

    def __init__(self, net: SuspicionNet, cfg, geom, tau: float = 0.6, tau_last: float = 0.8, pulse_from: int = 0):
        self.net, self.cfg, self.geom = net, cfg, geom
        self.tau, self.tau_last, self.pulse_from = float(tau), float(tau_last), int(pulse_from)
        self.T = int(cfg["world"]["horizon"])
        self.max_guesses = int(cfg["detector"]["guesses"])
        self.acts = DetectorActions(cfg)
        self.push = self.acts.slice(PUSH)

    def reset(self, rng):
        self.rng = rng

    @torch.no_grad()
    def probs(self, obs) -> np.ndarray:
        """p(dot is the Hider) over live (not cleared) dots; cleared dots get 0."""
        logit = self.net(collate([obs], "detector"))[0].numpy().astype(np.float64)
        live = obs["cleared"] < 0.5
        z = np.where(live, logit, -np.inf)
        p = np.exp(z - z[live].max())
        return p / p.sum()

    def act(self, obs, mask):
        p = self.probs(obs)
        order = np.argsort(-p, kind="stable")  # ties -> lowest slot index (independent of which slot is the Hider)
        top = int(order[0])
        guesses = int(round(obs["scalars"][1] * self.max_guesses))
        tau = self.tau_last if guesses <= 1 else self.tau
        if p[top] >= tau and mask[1 + top]:
            return 1 + top
        t = decode_tick(obs, self.T)
        if t >= self.pulse_from and mask[self.push].any():
            pos = decode_positions(obs, self.geom)
            live = np.flatnonzero(obs["cleared"] < 0.5)
            two = [int(i) for i in order if i in set(live.tolist())][:2]
            mid = pos[two].mean(0)
            c = self.geom.pulse_centers
            j = int(np.argmin((c[:, 0] - mid[0]) ** 2 + (c[:, 1] - mid[1]) ** 2))
            if mask[self.push.start + j]:
                return self.push.start + j
        return 0


def parse_spec(spec: str):
    """"susp:PATH?tau=0.6&tau_last=0.8&pulse_from=10" -> (PATH, {tau: .., ...})."""
    body = spec[len("susp:"):]
    path, _, q = body.partition("?")
    kw = {}
    for part in filter(None, q.split("&")):
        k, _, v = part.partition("=")
        kw[k] = float(v) if k != "pulse_from" else int(float(v))
    return path, kw


def make_threshold_detector(spec: str, cfg, geom) -> ThresholdDetector:
    path, kw = parse_spec(spec)
    return ThresholdDetector(load_suspicion_net(path, cfg, geom), cfg, geom, **kw)
