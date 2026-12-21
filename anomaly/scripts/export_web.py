"""Export a trained Hider + the env package to the static GitHub Pages site (docs/).

    python scripts/export_web.py --ckpt runs/easy_t1_700k/checkpoints/final.pt --out ../docs

Writes docs/model/hider.npz (exact float32 weights + the constant map embedding), docs/model/config.json,
docs/model/meta.json and docs/py/anomaly_env/*.py, then verifies:
  1. NumPy forward == PyTorch forward (max |logit diff|) over real observations;
  2. the browser Game controller (CPython) vs a passive Detector reproduces the trained Hider's success rate.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from anomaly.agents.models import TorchPolicy, collate  # noqa: E402
from anomaly.env.crowd import config_for_dots, crowd_sizes  # noqa: E402
from anomaly.env.game import AnomalyEnv  # noqa: E402
from anomaly.env.geometry import Geometry  # noqa: E402
from anomaly.env.webgame import Game, NumpyHider  # noqa: E402

ENV_FILES = ["__init__.py", "actions.py", "crowd.py", "geometry.py", "npc.py", "observations.py", "rng.py", "world.py", "webgame.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "docs"))
    ap.add_argument("--verify-episodes", type=int, default=30)
    ap.add_argument("--play-episodes", type=int, default=100)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load(ck["config_yaml"])
    pol = TorchPolicy.from_checkpoint(a.ckpt, "hider", cfg)
    net = pol.net
    with torch.no_grad():
        conv_m = net.enc.conv(net.enc.static_map)[0].numpy()
    weights = {k: v.numpy() for k, v in net.state_dict().items() if k != "enc.static_map" and not k.startswith("enc.conv")}
    weights["conv_m"] = conv_m

    # 1. numpy vs torch (at every trained crowd size, cycling)
    geom = Geometry(cfg)
    sizes = crowd_sizes(cfg)
    envs = {n: AnomalyEnv(config_for_dots(cfg, n) if len(sizes) > 1 else cfg, geom, robust_eval=True) for n in sizes}
    nh = NumpyHider(weights)
    rng = np.random.default_rng(0)
    max_diff, n = 0.0, 0
    for s in range(a.verify_episodes):
        env = envs[sizes[s % len(sizes)]]
        obs, _ = env.reset(70000 + s)
        while True:
            o, m = obs["hider"]["observation"], obs["hider"]["action_mask"]
            with torch.no_grad():
                d, _ = net(collate([o], "hider"), torch.as_tensor(m)[None])
            lt = d.logits[0].numpy()
            ln = np.where(m, nh.logits(o), -1e9)
            max_diff = max(max_diff, float(np.abs(lt[m] - ln[m]).max()))
            n += 1
            md = obs["detector"]["action_mask"]
            a_d = int(rng.choice(np.flatnonzero(md))) if rng.random() < 0.1 else 0
            obs, r, term, *_ = env.step({"hider": int(d.sample()[0]), "detector": a_d})
            if term["hider"]:
                break
    print(f"numpy vs torch: max |logit diff| = {max_diff:.2e} over {n} observations")
    assert max_diff < 1e-3, "NumPy port does not match PyTorch"

    # write files
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "model"), exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **weights)
    with open(os.path.join(out, "model", "hider.npz"), "wb") as f:
        f.write(buf.getvalue())
    with open(os.path.join(out, "model", "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    pdir = os.path.join(out, "py", "anomaly_env")
    os.makedirs(pdir, exist_ok=True)
    src = os.path.join(HERE, "..", "src", "anomaly", "env")
    for fn in ENV_FILES:
        shutil.copy(os.path.join(src, fn), os.path.join(pdir, fn))

    # 2. browser controller in CPython vs passive human (default crowd: 4 NPCs, plus the smallest / largest trained)
    g = Game(cfg, buf.getvalue())
    ext_by = {}
    for nd in sorted({5, sizes[0], sizes[-1]}):
        g.configure(nd - 1)
        outcomes = []
        for s in range(a.play_episodes):
            g.new(10000 + s)
            while True:
                st = json.loads(g.step("observe"))
                if st["done"]:
                    outcomes.append(st["reveal"]["outcome"])
                    break
        ext_by[str(nd)] = sum(o == "EXTRACTED" for o in outcomes) / len(outcomes)
        print(f"Game controller vs passive human, {nd} runners: EXTRACTED {ext_by[str(nd)]:.3f} over {len(outcomes)} episodes")
    ext = ext_by["5"]

    meta = {"checkpoint": os.path.relpath(a.ckpt).replace("\\", "/"), "ticks": int(ck.get("ticks", 0)),
            "iteration": int(ck.get("iteration", 0)), "params": int(sum(v.size for v in weights.values())),
            "verify_max_logit_diff": max_diff, "controller_extracted_vs_passive": ext,
            "controller_extracted_vs_passive_by_dots": ext_by, "trained_dots": sizes,
            "map": [int(geom.W), int(geom.H)],
            "files": ENV_FILES}
    with open(os.path.join(out, "model", "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("exported ->", out, json.dumps(meta))


if __name__ == "__main__":
    main()
