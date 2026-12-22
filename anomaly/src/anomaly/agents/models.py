"""Permutation-equivariant entity policies (spec §11)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .distributions import FactorizedDetectorDist, MaskedCategorical

PUBLIC_KEYS = ["hist_fine", "hist_coarse", "slot_summary", "cleared", "last_wrong_accuse", "scalars"]
PRIVATE_KEYS = ["own_slot", "mission", "progress", "dwell_ctr", "extract_left", "nav"]
ROLE_KEYS = {"detector": PUBLIC_KEYS, "hider": PUBLIC_KEYS + PRIVATE_KEYS}


OPTIONAL_KEYS = ["tracked"]  # present only when the track tool is enabled


def _keys(obs, role):
    return ROLE_KEYS[role] + [k for k in OPTIONAL_KEYS if k in obs]


def collate(obs_list, role: str, device="cpu") -> dict:
    """Stack observation dicts into tensors. `static_map` is constant and held by the model, so it is skipped."""
    return {k: torch.as_tensor(np.stack([o[k] for o in obs_list]), device=device) for k in _keys(obs_list[0], role)}


def stack_np(obs_list, role: str) -> dict:
    return {k: np.stack([o[k] for o in obs_list]) for k in _keys(obs_list[0], role)}


class Encoder(nn.Module):
    N_BASE_SUMMARY = 24  # spec slot_summary width; extra summary columns are appended after it

    def __init__(self, static_map: np.ndarray, d_ent=128, n_scalars: int = 9, track: bool = False,
                 n_summary: int = 24):
        super().__init__()
        self.track = track
        self.n_summary = n_summary
        self.register_buffer("static_map", torch.as_tensor(static_map).unsqueeze(0))
        self.ent = nn.Sequential(nn.Linear(98 + n_summary + int(track), d_ent), nn.ReLU(), nn.Linear(d_ent, d_ent), nn.ReLU(),
                                 nn.LayerNorm(d_ent))
        c = static_map.shape[0]
        self.conv = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1),
                                  nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.sc = nn.Sequential(nn.Linear(n_scalars, 32), nn.ReLU())
        self.d_ent = d_ent
        self.d_g = 2 * d_ent + 48

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The map comes from the config the net was built for, not from the checkpoint: weights carry over between
        # maps (the conv ends in adaptive pooling, so its parameters do not depend on map size).
        state_dict[prefix + "static_map"] = self.static_map
        # Net surgery for added summary features: a checkpoint with a narrower slot_summary gets zero input columns
        # for the new features (inserted after the old summary), so the loaded net computes exactly the old function.
        k = prefix + "ent.0.weight"
        w = state_dict.get(k)
        if w is not None and w.shape[1] < self.ent[0].in_features:
            extra = self.ent[0].in_features - w.shape[1]
            at = 96 + self.N_BASE_SUMMARY
            state_dict[k] = torch.cat([w[:, :at], w.new_zeros(w.shape[0], extra), w[:, at:]], 1)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, o):
        B, N = o["cleared"].shape
        parts = [o["hist_fine"].reshape(B, N, -1), o["hist_coarse"].reshape(B, N, -1), o["slot_summary"],
                 o["cleared"].unsqueeze(-1), o["last_wrong_accuse"].unsqueeze(-1)]
        if self.track:
            parts.append(o["tracked"].unsqueeze(-1))
        x = torch.cat(parts, -1)
        e = self.ent(x)  # (B, N, d)
        # static map is identical for every sample: encode once and broadcast (same result as per-sample conv)
        m = self.conv(self.static_map).expand(B, -1)
        ctx = torch.cat([m, self.sc(o["scalars"])], -1)
        g = torch.cat([e.mean(1), e.max(1).values, ctx], -1)
        return e, g


class HiderNet(nn.Module):
    role = "hider"

    def __init__(self, static_map, nav: bool = False, n_scalars: int = 9, track: bool = False, n_summary: int = 24):
        super().__init__()
        self.nav = nav  # labelled variant: consume the private `nav` hint (log.md 2026-12-20)
        self.enc = Encoder(static_map, n_scalars=n_scalars, track=track, n_summary=n_summary)
        self.priv = nn.Sequential(nn.Linear(18 + 4 + 1 + 1 + (10 if nav else 0), 32), nn.ReLU())
        d = self.enc.d_ent + self.enc.d_g + 32
        self.pi = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 9))
        self.v = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 1))
        nn.init.zeros_(self.pi[-1].weight); nn.init.zeros_(self.pi[-1].bias)

    def forward(self, o, mask):
        e, g = self.enc(o)
        own = (e * o["own_slot"].unsqueeze(-1)).sum(1)
        B = own.shape[0]
        parts = [o["mission"].reshape(B, -1), o["progress"], o["dwell_ctr"], o["extract_left"]]
        if self.nav:
            parts.append(o["nav"])
        p = self.priv(torch.cat(parts, -1))
        h = torch.cat([own, g, p], -1)
        return MaskedCategorical(self.pi(h), mask), self.v(h).squeeze(-1)


class DetectorNet(nn.Module):
    role = "detector"

    def __init__(self, static_map, layout=None, n_scalars: int = 9, n_summary: int = 24):
        super().__init__()
        from ..env.actions import ACCUSE, TRACK
        if layout is None:  # spec v0.2 default layout
            from ..config import load_config
            from ..env.actions import DetectorActions
            layout = DetectorActions(load_config())
        self.layout = layout
        self.n = layout.n
        self.kinds = [k for k, _ in layout.segments]
        self.sizes = [z for _, z in layout.segments]
        self.enc = Encoder(static_map, n_scalars=n_scalars, track=layout.track, n_summary=n_summary)
        dg, de = self.enc.d_g, self.enc.d_ent
        self.type_head = nn.Linear(dg, 1 + len(self.kinds))
        heads = {}
        for k, z in layout.segments:
            if k in (ACCUSE, TRACK):  # per-entity scores -> permutation-equivariant
                heads[k] = nn.Sequential(nn.Linear(de + dg, 128), nn.ReLU(), nn.Linear(128, 1))
            else:                     # push / pull centers
                heads[k] = nn.Sequential(nn.Linear(dg, 128), nn.ReLU(), nn.Linear(128, z))
        self.heads = nn.ModuleDict(heads)
        self.v = nn.Sequential(nn.Linear(dg, 256), nn.ReLU(), nn.Linear(256, 1))
        # observe-biased init (spec §11.3 MUST): p(observe)=0.98 split evenly over the other types
        k = len(self.kinds)
        p = torch.tensor([0.98] + [0.02 / k] * k)
        nn.init.zeros_(self.type_head.weight)
        with torch.no_grad():
            self.type_head.bias.copy_(torch.log(p))
        for h in self.heads.values():
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
        self._entity_kinds = {ACCUSE, TRACK}

    def forward(self, o, mask):
        e, g = self.enc(o)
        B, N, _ = e.shape  # N may differ from layout.n: every per-dot segment is sized by the observation
        eg = None
        logits = []
        for k in self.kinds:
            if k in self._entity_kinds:
                if eg is None:
                    eg = torch.cat([e, g.unsqueeze(1).expand(B, N, -1)], -1)
                logits.append(self.heads[k](eg).squeeze(-1))
            else:
                logits.append(self.heads[k](g))
        sizes = [N if k in self._entity_kinds else z for k, z in zip(self.kinds, self.sizes)]
        dist = FactorizedDetectorDist(self.type_head(g), logits, mask, sizes, N)
        return dist, self.v(g).squeeze(-1)


def nav_enabled(cfg) -> bool:
    return bool((cfg.get("model") or {}).get("hider_nav", False))


def upgrade_state_dict(sd: dict) -> dict:
    """Map pre-tools Detector checkpoints (acc_head / pulse_head) onto the generic `heads.<kind>` names."""
    out = {}
    for k, v in sd.items():
        k = k.replace("acc_head.", "heads.accuse.", 1) if k.startswith("acc_head.") else k
        k = k.replace("pulse_head.", "heads.push.", 1) if k.startswith("pulse_head.") else k
        out[k] = v
    return out


def n_scalars(cfg) -> int:
    from ..env.actions import DetectorActions
    a = DetectorActions(cfg)
    return 9 + int(a.pull) + 3 * int(a.track)


def make_net(role: str, geom, nav: bool | None = None, cfg: dict | None = None):
    """Build a policy net for `role`. `cfg` decides n_dots / tools (default: spec v0.2 default.yaml)."""
    from ..env.actions import DetectorActions
    if cfg is None:
        from ..config import load_config
        cfg = load_config()
    if nav is None:
        nav = nav_enabled(cfg)
    from ..env.observations import summary_width
    layout = DetectorActions(cfg)
    if role == "hider":
        return HiderNet(geom.static_map, nav=nav, n_scalars=n_scalars(cfg), track=layout.track, n_summary=summary_width(cfg))
    return DetectorNet(geom.static_map, layout, n_scalars=n_scalars(cfg), n_summary=summary_width(cfg))


class TorchPolicy:
    """Wraps a net as an `act(obs, mask) -> int` controller (evaluation / replays / human-swappable API)."""

    def __init__(self, net, role, deterministic=False):
        self.net, self.role, self.det = net.eval(), role, deterministic
        self.gen = torch.Generator()

    @classmethod
    def from_checkpoint(cls, path, role, cfg, deterministic=False):
        from ..env.geometry import Geometry
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sd = upgrade_state_dict(ck["models"][role])
        geom = Geometry(cfg)  # the map of the config being played
        arch = cfg
        if ck.get("config_yaml"):  # architecture (tools / scalars) follows the config the checkpoint was trained with
            import yaml
            arch = yaml.safe_load(ck["config_yaml"])
        nav = role == "hider" and sd["priv.0.weight"].shape[1] == 34  # architecture variant inferred from weights
        net = make_net(role, geom, nav=nav, cfg=arch)
        net.load_state_dict(sd)
        pol = cls(net, role, deterministic)
        # A Hider trained with more Detector tools (pull / track) can play a config without them: the missing inputs
        # are exactly what it would see if the Detector never used those tools (pull flag 0, no track, cooldown 0).
        pol.n_scalars = net.enc.sc[0].in_features
        pol.needs_tracked = net.enc.track
        if role == "detector" and (pol.n_scalars != n_scalars(cfg)):
            raise ValueError("detector checkpoint was trained with a different tool set than this config")
        return pol

    def reset(self, rng):
        self.gen.manual_seed(int(rng.integers(2**62)))

    def _adapt(self, obs):
        ns = getattr(self, "n_scalars", None)
        if ns is not None and obs["scalars"].shape[0] < ns:
            obs = dict(obs, scalars=np.concatenate([obs["scalars"], np.zeros(ns - obs["scalars"].shape[0], np.float32)]))
        if getattr(self, "needs_tracked", False) and "tracked" not in obs:
            obs = dict(obs, tracked=np.zeros(obs["cleared"].shape[0], np.float32))
        return obs

    @torch.no_grad()
    def act(self, obs, mask):
        o = collate([self._adapt(obs)], self.role)
        m = torch.as_tensor(mask).unsqueeze(0)
        dist, _ = self.net(o, m)
        a = dist.mode() if self.det else dist.sample(self.gen)
        return int(a[0])
