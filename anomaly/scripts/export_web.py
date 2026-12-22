"""Export a trained Hider + the env package to the static GitHub Pages site (docs/).

    python scripts/export_web.py --ckpt runs/easy_t1_700k/checkpoints/final.pt --out ../docs
    python scripts/export_web.py --ckpt HIDER.pt --detector DETECTOR.pt --out ../docs   # + AI Detector ("play as Hider")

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
from anomaly.env.webgame import Game, NumpyDetector, NumpyHider  # noqa: E402

ENV_FILES = ["__init__.py", "actions.py", "crowd.py", "geometry.py", "npc.py", "observations.py", "rng.py", "world.py", "webgame.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "docs"))
    ap.add_argument("--verify-episodes", type=int, default=30)
    ap.add_argument("--play-episodes", type=int, default=100)
    ap.add_argument("--detector", default=None, help="checkpoint whose Detector becomes the AI opponent of a human Hider")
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

    # 1b. optional AI Detector: numpy vs torch over the full factorized action distribution
    det_buf, det_meta = None, None
    if a.detector:
        dck = torch.load(a.detector, map_location="cpu", weights_only=True)
        dpol = TorchPolicy.from_checkpoint(a.detector, "detector", cfg)
        dnet = dpol.net
        with torch.no_grad():
            dconv = dnet.enc.conv(dnet.enc.static_map)[0].numpy()
        dw = {k: v.numpy() for k, v in dnet.state_dict().items() if k != "enc.static_map" and not k.startswith("enc.conv")}
        dw["conv_m"] = dconv
        dmax, dn = 0.0, 0
        for s in range(a.verify_episodes):
            env = envs[sizes[s % len(sizes)]]
            nd = NumpyDetector(dw, env.world.acts)
            obs, _ = env.reset(71000 + s)
            while True:
                o, m = obs["detector"]["observation"], obs["detector"]["action_mask"]
                with torch.no_grad():
                    d, _ = dnet(collate([o], "detector"), torch.as_tensor(m)[None])
                pt = d.probs_full()[0].numpy()
                pn = nd.probs_full(o, m)
                dmax = max(dmax, float(np.abs(pt - pn).max()))
                dn += 1
                oh, mh = obs["hider"]["observation"], obs["hider"]["action_mask"]
                a_h = int(rng.choice(9, p=nh.probs(oh, mh)))
                obs, r, term, *_ = env.step({"hider": a_h, "detector": int(d.sample()[0])})
                if term["hider"]:
                    break
        print(f"detector numpy vs torch: max |prob diff| = {dmax:.2e} over {dn} observations")
        assert dmax < 1e-4, "NumPy Detector port does not match PyTorch"
        det_buf = io.BytesIO()
        np.savez(det_buf, **dw)
        det_meta = {"checkpoint": os.path.relpath(a.detector).replace("\\", "/"), "ticks": int(dck.get("ticks", 0)),
                    "iteration": int(dck.get("iteration", 0)), "params": int(sum(v.size for v in dw.values())),
                    "verify_max_prob_diff": dmax, "frozen": dck.get("freeze", []),
                    "rules": {"last_miss_ends": bool(yaml.safe_load(dck["config_yaml"])["detector"].get("last_miss_ends", False))}}

    # write files
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "model"), exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **weights)
    with open(os.path.join(out, "model", "hider.npz"), "wb") as f:
        f.write(buf.getvalue())
    if det_buf is not None:
        with open(os.path.join(out, "model", "detector.npz"), "wb") as f:
            f.write(det_buf.getvalue())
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
    if det_buf is not None:  # 2b. role "hider": the trained Hider stands in for the human, the AI Detector answers
        gd = Game(cfg, buf.getvalue(), det_buf.getvalue())
        gd.set_role("hider")
        det_meta["controller_detected_vs_trained_hider_by_dots"] = {}
        for nd in sorted({5, sizes[0], sizes[-1]}):
            gd.configure(nd - 1)
            gd.cfg["detector"]["last_miss_ends"] = det_meta["rules"]["last_miss_ends"]
            gd._build(gd.cfg)
            gd.set_role("hider")
            outcomes = []
            for s in range(a.play_episodes):
                gd.new(10000 + s)
                while True:
                    oh, _ = gd.world.observations()
                    a_h = int(rng.choice(9, p=gd.hider.probs(oh, gd.world.hider_mask())))
                    st = json.loads(gd.move(a_h))
                    if st["done"]:
                        outcomes.append(st["reveal"]["outcome"])
                        break
            det_meta["controller_detected_vs_trained_hider_by_dots"][str(nd)] = sum(o == "DETECTED" for o in outcomes) / len(outcomes)
            print(f"Game controller, role hider (trained Hider as the human), {nd} runners: DETECTED "
                  f"{det_meta['controller_detected_vs_trained_hider_by_dots'][str(nd)]:.3f} over {len(outcomes)} episodes")

    meta = {"checkpoint": os.path.relpath(a.ckpt).replace("\\", "/"), "ticks": int(ck.get("ticks", 0)),
            "iteration": int(ck.get("iteration", 0)), "params": int(sum(v.size for v in weights.values())),
            "verify_max_logit_diff": max_diff, "controller_extracted_vs_passive": ext,
            "controller_extracted_vs_passive_by_dots": ext_by, "trained_dots": sizes,
            "map": [int(geom.W), int(geom.H)],
            "files": ENV_FILES, "detector": det_meta}
    with open(os.path.join(out, "model", "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("exported ->", out, json.dumps(meta))


if __name__ == "__main__":
    main()
