"""Config loading with `inherit:` deep-merge and a stable hash."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(PKG_ROOT, "configs", "default.yaml")


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None = None) -> dict:
    path = path or DEFAULT_CONFIG
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(PKG_ROOT, path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        parent_path = os.path.join(os.path.dirname(os.path.abspath(path)), parent)
        cfg = _deep_merge(load_config(parent_path), cfg)
    return cfg


def config_hash(cfg: dict, keys=("world", "mission", "npc", "detector", "rewards")) -> str:
    sub = {k: cfg.get(k) for k in keys}
    blob = json.dumps(sub, sort_keys=True).encode()
    return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]


def override(cfg: dict, **kw: Any) -> dict:
    """Return a copy with dotted-key overrides, e.g. override(cfg, **{"detector.pulse_charges": 0})."""
    out = copy.deepcopy(cfg)
    for dotted, v in kw.items():
        node = out
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out
