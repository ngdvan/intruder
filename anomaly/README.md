# ANOMALY v0.2 — adversarial hider/detector MARL

Implementation of [ANOMALY_RL_SPEC_v0.2.md](../ANOMALY_RL_SPEC_v0.2.md). Experiment history lives in
[../log.md](../log.md); agent working rules in [../agents.md](../agents.md).

## Quick start

```bash
python -m pip install -e ".[dev]"
python -m pytest -q                                   # 33 tests, ~3 min on CPU
python -m anomaly.cli gates --episodes 1000 --seed 10000 --run gates_v02_default
python -m anomaly.cli evaluate --hider greedy --detector heuristic --episodes 200 --run baselines --replays 5
python -m anomaly.cli warmstart --config configs/smoke.yaml --seed 11 --run ws_smoke
python -m anomaly.cli train --config configs/smoke.yaml --steps 50000 --seed 11 --run t1_smoke \
       --init runs/ws_smoke/checkpoints/warmstart.pt
python -m anomaly.cli serve                           # open http://127.0.0.1:8000/web/
```

Policy specs accepted by `evaluate` / `replay` / `probe`: `random`, `npc_clone`, `visitor_clone`, `greedy`, `mixed`,
`bv<beta>` (e.g. `bv0.6`) for the Hider; `passive`, `random`, `heuristic` for the Detector; or a path to a `.pt`
checkpoint for either role.

## What is implemented

| Spec area                                                                                                               | Status                                 |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| §3–§9 rules (geometry, collisions, NPC archetypes + startle, mission dwell/extraction, pulses, accusations, payoffs) | done, tested                           |
| §10 observations (fine + coarse history, 24 public slot summaries, private Hider obs), `rebuild_public_obs`          | done, bit-exact rebuild test           |
| §11 permutation-equivariant entity nets, factorized Detector head with observe-biased init                             | done                                   |
| §12 gates G1–G5                                                                                                       | done (`cli gates`)                   |
| §13 IPPO, league pool (cadence in ticks, retention rule), T1 warm start (BC)                                           | done; see deviations                   |
| §14.4 stealth probe, §14.5 frontier                                                                                   | done (`cli probe`, `cli frontier`) |
| §14.3 best response, cross-play matrices                                                                               | **not implemented yet**          |
| §17 replay schema v2 + viewer (HTML/Canvas, blind play, reveal after end)                                              | done (`web/`)                        |
| §17.3 human play                                                                                                       | not implemented                        |

## Deviations / implementation choices (documented per spec §0 "SHOULD")

- **Checkpoints** are `torch.save` dicts of tensors/primitives loaded with `weights_only=True` (safetensors is not a
  dependency). Resume restores models, optimizers, counters, pools and the trainer RNG, but in-flight episodes restart,
  so resumed training is not bit-identical to an uninterrupted run (test 18 checks state restoration only).
- **T1 warm start** does BC for the Hider only, then goes directly to league training; the "PPO vs baseline
  opponents ≤ 500k ticks" stage of §13.5 is not implemented.
- `mixed` Hider dwells on the required station until credited (the spec leaves dwelling unspecified).
- Per-dot RNG streams are indexed by slot (30 streams); the Hider's slot stream is unused (role-neutral).
- `static_map` is in the observation as specified; the network encodes it once per batch since it is constant.
- Probe training episodes use seeds 30000+, BC data seeds 40000+, training episodes `seed*1e6 + k`, so none overlap
  validation (10000–10999) or final test (20000–21999mp).
- `v01_rules.yaml` ablation is not provided.
