"""Checkpoint save/load (spec §15.4). Loaded with torch.load(weights_only=True); safetensors is not a dependency,
so weights are plain tensors inside a dict of primitives."""
from __future__ import annotations

import os
import platform
import sys

import numpy as np
import torch


def _ser_rng(g: np.random.Generator):
    s = g.bit_generator.state
    return {"bit_generator": s["bit_generator"], "state": str(s["state"]["state"]), "inc": str(s["state"]["inc"]),
            "has_uint32": s["has_uint32"], "uinteger": s["uinteger"]}


def _de_rng(d) -> np.random.Generator:
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = {"bit_generator": d["bit_generator"],
                             "state": {"state": int(d["state"]), "inc": int(d["inc"])},
                             "has_uint32": d["has_uint32"], "uinteger": d["uinteger"]}
    return g


def save_checkpoint(path, trainer):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ck = {
        "models": {"hider": trainer.H.state_dict(), "detector": trainer.D.state_dict()},
        "optims": {"hider": trainer.opt_h.state_dict(), "detector": trainer.opt_d.state_dict()},
        "iteration": trainer.iteration,
        "ticks": trainer.ticks,
        "episodes": trainer.ep_counter,
        "last_snapshot_tick": trainer.last_snapshot_tick,
        "pools": {"hider": trainer.pool_h.state(), "detector": trainer.pool_d.state()},
        "rng": _ser_rng(trainer.rng),
        "torch_gen": trainer.gen.get_state(),
        "seed": trainer.seed,
        "freeze": sorted(getattr(trainer, "freeze", ())),
        "config_yaml": __import__("yaml").safe_dump(trainer.cfg),
        "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": str(np.__version__),
                     "platform": platform.platform()},
    }
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore_rng(d):
    return _de_rng(d)
