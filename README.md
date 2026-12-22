# ANOMALY — find the intruder

An adversarial reinforcement-learning game: one of the dots is a trained **Hider** on a secret mission (visit 3 stations
in a secret order, then escape). The **Detector** watches the crowd and has to catch it with accusations, push/pull
pulses and tracking.

- **Play it in the browser:** https://ngdvan.github.io/intruder/ (you are the Detector, the Hider is the trained agent).
- Spec: [ANOMALY_RL_SPEC_v0.2.md](ANOMALY_RL_SPEC_v0.2.md) · experiment log: [log.md](log.md) · agent rules: [agents.md](agents.md)
- Code: [anomaly/](anomaly/) (simulator, baselines, gates, IPPO + league, BC warm start, evaluation, replay viewer)

The web version runs the exact Python simulator in the browser with [Pyodide](https://pyodide.org); the Hider network
is a NumPy port of the PyTorch policy, verified against it by `anomaly/scripts/export_web.py`.

The game is a 3D city plaza rendered with Three.js ([docs/game.js](docs/game.js), [docs/plaza.js](docs/plaza.js)), using
Kenney CC0 models (sources in [docs/README.md](docs/README.md)). In this plaza variant your last wrong guess ends the case
([docs/plaza_game.py](docs/plaza_game.py)). Sound (footsteps, music that speeds up as the clock runs down, effects) is
synthesized with the Web Audio API in [docs/sound.js](docs/sound.js), released as CC0.

Current web opponent: the **mobile** variant (`anomaly/configs/mobile.yaml`). It is a 10×18 portrait plaza for phone screens, with
2–10 NPCs plus the Hider (trained on every crowd size) and guesses = 30% of the runners (rounded up). The Detector has push/pull
pulses and tracking. Every runner's station-visit counts are public inputs, and the Hider escapes 5 ticks after its third station.
The full spec v0.2 benchmark (30 dots) is trained with `configs/default.yaml` / `configs/nav_t1.yaml`.

```bash
cd anomaly && python -m pip install -e ".[dev]" && python -m pytest -q
python -m anomaly.cli serve          # local replay viewer + training dashboard: http://127.0.0.1:8000/web/
python scripts/export_web.py --ckpt runs/<run>/checkpoints/final.pt --out ../docs   # rebuild the web opponent
```
