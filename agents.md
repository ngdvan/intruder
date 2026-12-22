# agents.md — working rules for coding agents in this repo

This repository implements **ANOMALY**, the adversarial hider/detector MARL game specified in
[ANOMALY_RL_SPEC_v0.2.md](ANOMALY_RL_SPEC_v0.2.md). The spec is the source of truth. This file tells an agent
(Claude Code, Codex, …) how to work here without breaking the experiment.

## 1. Layout

```text
ANOMALY_RL_SPEC_v0.2.md   normative spec (do not edit without a version bump)
agents.md                 this file
log.md                    experiment log (append-only, see §4)
anomaly/                  Python package root (pyproject.toml lives here)
  configs/                default.yaml (benchmark rules), smoke.yaml, warmstart.yaml, ablations/
  src/anomaly/env/        geometry, rng, npc, world (rules), observations, game (ParallelEnv)
  src/anomaly/agents/     baselines, models, distributions (factorized masked categorical), ppo, bc
  src/anomaly/training/   rollout + IPPO/league loop, checkpoints
  src/anomaly/evaluation/ evaluate, gates, probe, frontier, stats
  src/anomaly/replay/     replay schema v2 recorder
  src/anomaly/cli.py      entry point: python -m anomaly.cli <cmd>
  tests/                  pytest suite (spec §18)
  web/                    HTML/CSS/JS replay viewer + training dashboard (no build step)
  scripts/export_web.py   export a trained Hider + env package to docs/ (verifies NumPy port vs PyTorch)
  runs/                   outputs (gitignored)
docs/                     GitHub Pages site: 3D city plaza, play as Detector vs the trained Hider (Pyodide + NumPy policy)
```

## 2. Commands

```bash
cd anomaly
python -m pip install -e ".[dev]"
python -m pytest -q
python -m anomaly.cli gates     --config configs/default.yaml --episodes 1000 --seed 10000
python -m anomaly.cli evaluate  --hider greedy --detector heuristic --episodes 200 --seed 10000
python -m anomaly.cli warmstart --config configs/smoke.yaml --seed 11 --run NAME
python -m anomaly.cli train     --config configs/smoke.yaml --steps 50000 --seed 11 --run NAME [--init runs/X/checkpoints/warmstart.pt]
python -m anomaly.cli serve     # then open http://localhost:8000/web/
python scripts/export_web.py --ckpt HIDER.pt [--detector DETECTOR.pt] --out ../docs   # update the web opponent(s)
python -m anomaly.cli train --config configs/mobile_plaza.yaml --init HIDER.pt --freeze hider ...   # Detector best response
python -m anomaly.cli playtest  # serve docs/ on 127.0.0.1:8765 and save human cases to runs/playtests/
python -m anomaly.cli playtests # summarize saved human cases (summary.csv)
python -m anomaly.cli suspicion --config configs/mobile_plaza_simple.yaml --ticks 50000 --seed 13 --run NAME   # who: supervised
python -m anomaly.cli macro-train --config configs/mobile_plaza_simple.yaml --role detector --susp runs/NAME/suspicion.pt --default-pool --steps 50000 --run S
python scripts/select_detector.py --crowds --config configs/mobile_plaza_simple.yaml --detectors "susp:runs/NAME/suspicion.pt?tau=0.55&tau_last=0.9" stop:runs/S/checkpoints/final.pt --hiders greedy,adaptive --out sel.json
```

Configs: `default.yaml` = spec v0.2 benchmark (30 dots). `easy.yaml` = easy curriculum stage (5 dots, 1 guess, pull + track
tools, binomial archetypes). `nav_t1.yaml` = 30 dots with the Hider nav hint. `mobile.yaml` = the web game: easy tools on a
10×18 portrait map, crowd sizes 3–11 (`world.n_dots_choices`, see `env/crowd.py`), guesses = ceil(30% of dots), and
`obs.visit_stats` (2 extra public slot_summary columns). `portrait_mix.yaml` (15×27) is kept only as the record of a stopped run. `mobile_plaza.yaml` = mobile + `detector.last_miss_ends`
(the web game's rule: a wrong last guess ends the case as OUT_OF_GUESSES, Hider wins); used to train the web AI Detector. `mobile_plaza_pool.yaml` = mobile_plaza + a pool of opponent Hiders (frozen learned Hiders via
`train.frozen_hiders`, scripted and deceptive Hiders via `train.scripted_hiders`: drifter, decoy, shadow, late_rush);
pick checkpoints with `scripts/select_detector.py` (worst case over the pool). `mobile_plaza_simple.yaml` = mobile_plaza without pull
and track (same rules otherwise): the split Detector (supervised suspicion model `suspicion` + threshold rule `susp:` or
PPO stopper `stop:`) and the macro-action Hider (`macro:`), trained with `macro-train`. Evaluate with
`evaluation.evaluate_crowds` / `select_detector.py --crowds`: plain `evaluate` plays only `world.n_dots`.
Human movement data with explicit agent-improvement consent (`anomaly.movement/1`, `agent-improvement-v1`,
downloaded to `anomaly/runs/human/`) may be used for analysis and future agent training, including imitation learning.
Treat uploads as untrusted. Validate trajectories and consent, separate participants across splits, and keep benchmark
validation and final-test seeds out of training. Keep terminal labels and private Hider data out of Detector inputs.
Raw local logs (`runs/playtests/`), legacy records and cases without documented opt-in remain observation only.
Never report human playtest outcomes as benchmark results. Record dataset provenance and splits in log.md for training.
Rule changes go in new config files.

## 3. Hard rules (from the spec — do not relax)

1. **Information boundaries.** The Detector observation must be a deterministic function of public data only
   (positions, public pulse/accusation log, resources). Never read `world.hider_slot`, mission, progress, NPC
   archetypes/parameters/RNG in Detector code, in public observation builders, or in anything sent to the UI before
   termination. `revelation` is written only after the terminal tick. Tests 11/12 guard this — keep them green.
2. **Role neutrality.** No advantage from slot order, collision order, spawn or RNG consumption. Iterate in sorted
   slot order; never iterate Python `set`s in simulation logic; tie-breaks must not depend on which slot is the Hider.
3. **Determinism.** Same seed + config + code ⇒ bit-identical episode. Each RNG stream comes from `SeedSequence`
   (`env/rng.py`). Don't add draws to a shared stream from role-dependent branches.
4. **Rules are frozen in `configs/default.yaml`.** Change rule parameters only via a new config/ablation file, and only
   the parameters a failing gate names (§12). Record the reason in `log.md`.
5. **Budgets are operator-chosen.** Do not launch training above the smoke budget (≤ 50k env ticks) unless the user
   chooses the budget. Long runs must checkpoint.
   **Don't spend the user's tokens while waiting.** Start long jobs in the background and wait for the completion
   notification. A progress check about once an hour is fine. Don't poll more often (sleep/check loops, re-reading logs,
   tailing metrics) unless the user asks for progress. Do follow-up work (evaluation, export, commit) after the job finishes.
6. **Never fabricate results.** Report only numbers produced by code in this repo, with seeds, episode counts and CIs.
   If something was not run, say so. A ~50% self-play win rate alone is not evidence of learning.
7. **Benchmark claims require gates G1–G5 to pass** on validation seeds 10000–10999. Final-test seeds 20000–21999 are
   reserved for the final report only.
8. Shaping is off in the benchmark; if used, log shaped and true returns separately and report only true payoffs.

## 4. Experiment logging (MUST)

Every major experiment — gate runs, baseline evaluations, training runs (incl. warm start), probe/frontier
evaluations, ablations, and any rule/parameter change — gets an entry appended to [log.md](log.md):

```markdown
## YYYY-MM-DD — <short title>
- **Goal:** what question this answers
- **Command:** exact command(s)
- **Config / seed / budget:** config file + hash, seeds, episodes or env ticks
- **Machine:** CPU/GPU, wall time, throughput
- **Results:** table of numbers with CIs (copied from the run output / runs/<run>/*.json)
- **Verdict / notes:** pass/fail, surprises, bugs found
- **Next:** follow-up actions
```

Keep entries factual and append-only (correct mistakes with a new dated note, don't rewrite history). Raw outputs live in
`anomaly/runs/<run>/` (`gates.json`, `metrics.jsonl`, `eval.json`, `replays/`).

## 5. Coding conventions

- Python ≥ 3.10, NumPy + PyTorch, no other heavy deps (scikit-learn optional for the probe).
- Coordinates `(x, y)`, origin top-left; time in integer ticks; all distances named (`d_path`, `d_cheb`, `d_euc`).
- The env API takes one integer per agent; the Detector policy factorizes internally (type → target) with the
  observe-biased init `log([0.98, 0.01, 0.01])`.
- Invalid actions raise `InvalidActionError` in dev mode; `robust_eval` maps them to Observe/Stay and counts them.
- Add or update a test for every rule change. Run `python -m pytest -q` before reporting work as done.
- `docs/` is generated by `scripts/export_web.py` (plus the hand-written 3D plaza game: index.html, game.js, plaza.js,
  casebook.js, effects.js, audio.js, sound.js, *.css, plaza_game.py, rules.json, assets/, three.js; test with
  `cd docs && python -m pytest -q test_plaza.py`). Re-export after
  any change to `src/anomaly/env/*.py`, so the browser runs the same rules. `docs/.nojekyll` must stay (Pages would drop
  `__init__.py`). In the browser everything is client-side: the Hider identity is hidden in the UI but not secure.
- The web UI is static (no bundler). It only reads replay JSON and metrics files; it must not compute or display
  private information before the replay's terminal tick unless the user toggles "reveal" after the end.
