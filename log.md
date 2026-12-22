# ANOMALY experiment log

Append-only. Format and rules: [agents.md §4](agents.md). Raw outputs: `anomaly/runs/<run>/`.
Machine for all entries below unless noted: Intel i5-9400 (6 cores), Windows 10, Python 3.13.2, torch 2.12.1 (CPU used;
RTX 3060 present but unused), numpy 2.3.0. Rules config hash `sha256:5e475417ad8dbf96` (configs/default.yaml, spec v0.2).

---

## 2026-12-20 — Test suite (spec §18)
- **Goal:** verify rules, information boundaries and learning plumbing.
- **Command:** `cd anomaly && python -m pytest -q`
- **Results:** 33 passed (~140 s). Covers items 1–17 and 20 (G4 with 2,000 episodes), item 18 partially (state
  restoration, not bit-exact continuation; see README deviations). Item 19 is covered by the smoke runs below, not by pytest.
- **Notes:** Station shortest-path distances match spec App. B exactly. Simulator speed ≈1.7k ticks/s (sim only),
  ≈1.2k ticks/s with observations, single core.

## 2026-12-20 — Calibration gates G1–G5 (benchmark config)
- **Goal:** spec §12 gates on validation seeds before any training claim.
- **Command:** `python -m anomaly.cli gates --config configs/default.yaml --episodes 1000 --seed 10000 --run gates_v02_default`
- **Config / seed / budget:** default.yaml; val seeds 10000–10999; probe train seeds 30000–34999 (5,000 eps).
- **Machine:** 6 worker processes, wall 369 s.
- **Results:**

| Gate | Matchup | Measured (Wilson / bootstrap 95% CI) | Criterion | Verdict |
|---|---|---|---|---|
| G1 leakage | npc_clone vs passive, HistGB probe | AUROC 0.510 [0.492, 0.527] | CI ∋ 0.5, within [0.45, 0.55] | PASS |
| G2 free ride | visitor_clone vs passive | P(EXTRACTED) 0.062 [0.049, 0.079] | ≤ 0.20 | PASS |
| G3 feasibility | greedy vs passive | P(EXTRACTED) 0.998 [0.993, 0.999]; mean t_c 56.8 | ≥ 0.90 | PASS |
| G4 chance | npc_clone vs random D | P(DETECTED) 0.095 [0.078, 0.115] | CI ∋ 0.10 | PASS |
| G5 detectability | greedy vs heuristic, clone vs heuristic | 0.357 [0.328, 0.387] vs 0.100 [0.083, 0.120]; z = 13.7, p = 6e-43 | diff > 0, p < 0.01 | PASS |

- **Verdict / notes:** All gates pass, so the default rules can be frozen per §12. The free-ride rate with the full crowd (6.2%) is below the
  single-agent App. A estimate (11.1%), as the spec predicted (contention lowers it). Top probe KS features for the clone
  (path_len 0.042, mean_speed 0.040) are all tiny.
- **Next:** baselines table; warm start; smoke training.

## 2026-12-20 — Baseline matchups vs heuristic Detector
- **Command:** `python -m anomaly.cli evaluate --hider {greedy,bv0.6,mixed} --detector heuristic --episodes 200 --run baselines [--replays N]`
- **Results (200 val eps, seeds 10000–10199):**

| Hider | EXTRACTED | DETECTED | MISSION_FAILED | Hider payoff | acc/ep | pulses/ep |
|---|---|---|---|---|---|---|
| greedy | 0.685 [0.618, 0.745] | 0.315 [0.255, 0.382] | 0.000 | +0.370 [0.240, 0.500] | 1.07 | 2.86 |
| bv0.6 | 0.665 [0.597, 0.727] | 0.150 [0.107, 0.206] | 0.185 | +0.422 [0.315, 0.537] | 1.83 | 2.95 |
| mixed | 0.310 [0.250, 0.377] | 0.175 [0.129, 0.234] | 0.515 | −0.122 [−0.225, −0.013] | 2.57 | 2.98 |

- **Notes:** The stealth/success trade-off is visible: bv0.6 is caught half as often as greedy and has the best payoff
  of the three against this heuristic. Replays are in `runs/baselines/replays/`.

## 2026-12-20 — T1 warm start: Hider behavior cloning (3 runs)
- **Goal:** spec §13.5 T1 stage 1, BC of the Hider from heuristic trajectories.
- **Commands:**
  - `warmstart --config configs/smoke.yaml --run ws_smoke` (20k ticks, 3 epochs, sources mixed/bv0.3/bv0.6/bv1.0)
  - `warmstart --config configs/warmstart.yaml --run ws_100k` (100k ticks, 10 epochs, same sources)
  - DIAGNOSTIC `warmstart --config configs/warmstart_greedy_diag.yaml --run ws_diag_greedy` (100k ticks, 10 epochs, sources greedy/bv1.0)
- **Data seeds:** 40000+. **Eval:** 200 val eps each.
- **Results:**

| Run | val NLL | val acc | vs passive: EXTRACTED | vs heuristic: EXTRACTED / DETECTED |
|---|---|---|---|---|
| ws_smoke | 1.846 | 0.303 | 0.000 [0, 0.019] | 0.000 / 0.000 |
| ws_100k | 1.666 | 0.376 | 0.005 [0.001, 0.028] | 0.000 / 0.030 |
| ws_diag_greedy | 1.363 | 0.491 | 0.040 [0.020, 0.077] | 0.040 / 0.005 |

  The source policies themselves extract at 0.36 to 1.00 against the passive Detector.
- **Verdict / notes:** **BC fails to produce a mission-capable Hider.** Even on near-deterministic greedy targets, the
  §11.2 network reaches only 49% action accuracy (greedy has uniform ties, so the ceiling is below 100%) and 4% extraction. So the cause is not
  only imitation noise. The architecture gives the actor its own position only as normalized x/y scalars inside a
  shared entity MLP, and the static map is globally pooled. Learning the obstacle-aware "step toward station s" field
  from that input is hard at this data scale. This is a finding about the spec's network, not a code bug: the BC loss decreases normally.
- **Next (needs a decision; this changes the spec):** options are (a) a larger BC budget (spec default 200k ticks, more epochs),
  (b) an allowed-input engineered feature for the Hider, such as the d_path gradient toward the next required station (computable
  from public geometry plus its own private mission, so no information-boundary issue), or (c) a spatial (conv) own-position
  channel. Any of these must be a labelled architecture variant.

## 2026-12-20 — T1 smoke: league IPPO from BC warm start (50k ticks)
- **Goal:** spec phase 3/4 acceptance, i.e. both policies update with finite losses, the pool fills, evals run.
- **Command:** `python -m anomaly.cli train --config configs/smoke.yaml --steps 50000 --seed 11 --run t1_smoke_league --init runs/ws_100k/checkpoints/warmstart.pt --eval-episodes 100 --replays 5`
- **Config / budget:** smoke.yaml (N_env 8, L 128, mb 256, league 60/20/20, snapshot every 8,192 ticks); 50,176 env ticks;
  49 iterations; pool 6/6. **Wall:** 356 s (≈400 ticks/s incl. updates; evals extra).
- **Results (final checkpoint, 100 val eps, stochastic):**

| Matchup | EXTRACTED | DETECTED | MISSION_FAILED | acc/ep | pulses/ep |
|---|---|---|---|---|---|
| H vs passive | 0.00 [0, 0.04] | 0.00 | 1.00 | 0 | 0 |
| H vs heuristic | 0.00 [0, 0.04] | 0.00 | 1.00 | 3.00 | 3.00 |
| greedy vs D | 0.90 [0.83, 0.94] | 0.10 [0.06, 0.17] | 0.00 | 2.86 | 2.77 |
| mixed vs D | 0.37 [0.28, 0.47] | 0.10 [0.06, 0.17] | 0.53 | 2.86 | 2.77 |
| npc_clone vs D | 0.00 | 0.10 [0.06, 0.17] | 0.90 | 2.86 | 2.77 |
| H vs D | 0.00 | 0.10 [0.06, 0.17] | 0.90 | 2.86 | 2.77 |

- **Verdict / notes:** Plumbing works: losses and gradients are finite, both nets change, snapshots go into the pools, the eval loop and replays work.
  **No evidence of learning:**
  - The Hider never completes a mission. Its entropy fell from 2.0 to 1.3 without a gain in progress.
  - The Detector identifies at chance (10% against every Hider) and is *worse* than the heuristic against greedy (10% vs 32%).
  - Degenerate Detector strategy: the training curves and replay `ep_10000_final_vs_final.json` show all 3 guesses spent by
    t≈7–9 and all 3 pulses on the same tile at the cooldown boundary. This is the F4 "accuse at t≈0" regime re-learned
    within about 5k ticks despite the observe-biased init. With the Hider never extracting, early random accusations cost
    nothing, since the payoff floor is +0.5 from mission failure anyway, so the learned behaviour is rational against this Hider.
  - Identical Detector numbers across Hiders come from common random numbers (paired seeds) plus near-uniform accusation
    logits. They are not a bug.
- **Next:** fix the Hider warm start first (see the BC entry). Until a Hider extracts, Detector training has no signal. Then run a
  T1 run at an operator-chosen budget (> 50k ticks requires `--i-chose-this-budget`).

## 2026-12-20 — Web UI check
- `python -m anomaly.cli serve` → `http://127.0.0.1:8000/web/`. Headless-Edge screenshots confirmed:
  - The Replay tab renders the arena, stations, identical dots, HUD and event log; reveal is locked until the terminal tick.
  - The Training tab shows charts from `metrics.jsonl` and the eval table.
  - The Gates tab shows `gates.json`.

## 2026-12-20 — Labelled variant `model.hider_nav`: private shortest-path hint for the Hider
- **Decision (user-approved):** add a Hider-private input `nav` (10,): 9 flags for the legal moves that strictly decrease
  d_path to the next required station (Stay flagged when on it), plus d_path/40; all zeros once the mission is done.
  It is computed from public geometry, the Hider's own position and its own mission only, and it is absent from the
  Detector observation (test `test_nav_feature_shortest_path_and_privacy`). It is a labelled architecture variant: default.yaml keeps
  `model.hider_nav: false`; the variant configs are `warmstart_nav.yaml` and `nav_t1.yaml`. Rules hash unchanged (`sha256:5e475417ad8dbf96`).
- **Tests:** 34 passed.

## 2026-12-20 — T1 warm start, NAV variant (BC)
- **Command:** `python -m anomaly.cli warmstart --config configs/warmstart_nav.yaml --seed 11 --run ws_nav_100k --eval-episodes 200`
- **Budget:** 100k BC ticks (seeds 40000+), 10 epochs, spec sources mixed/bv0.3/bv0.6/bv1.0.
- **Results (200 val eps):** val NLL 1.587, acc 0.403.
  - vs passive: EXTRACTED **0.475 [0.407, 0.544]**. Without nav (ws_100k): 0.005.
  - vs heuristic: EXTRACTED 0.465 [0.397, 0.534], DETECTED 0.045 [0.024, 0.083].
- **Verdict:** the nav hint resolves the warm-start blocker noted earlier; the cloned Hider now completes missions.

## 2026-12-20 — T1 league training, NAV variant, 200k ticks (operator budget)
- **Command:** `python -m anomaly.cli train --config configs/nav_t1.yaml --steps 200000 --i-chose-this-budget --seed 11 --run t1_nav_200k --init runs/ws_nav_100k/checkpoints/warmstart.pt --replays 8`
- **Config:** default rollout (N_env 32 × L 256 = 8,192 ticks/iter), league 60/20/20, snapshots every 40k ticks (pool 4/4 at
  end), eval every 50k ticks on 100 val eps. **Budget used:** 204,800 env ticks, 25 iterations. **Wall:** 667 s (≈550 ticks/s
  during collection) plus evals. The live viewer (live.json written per finished env-0 episode) caused no measurable slowdown.
- **Results (100 val eps, stochastic, Wilson 95% CI):**

| Matchup | 57k ticks | 106k | 156k | final 205k |
|---|---|---|---|---|
| H vs passive: EXTRACTED | 0.98 | 1.00 | 1.00 | 0.98 [0.93, 0.99] |
| H vs heuristic: EXTRACTED / DETECTED | 0.87 / 0.11 | 0.83 / 0.17 | 0.92 / 0.08 | 0.87 / 0.11 [0.06, 0.19] |
| greedy vs D: DETECTED | 0.06 | 0.09 | 0.10 | 0.11 [0.06, 0.19] |
| npc_clone vs D: DETECTED | 0.08 | 0.03 | 0.06 | 0.03 [0.01, 0.08] |
| H vs D: EXTRACTED / DETECTED | 0.94 / 0.06 | 0.93 / 0.07 | 0.90 / 0.10 | 0.87 / 0.12 [0.07, 0.20] |

  Training curve (current vs current, per iteration): EXTRACTED 0.55 at 8k ticks → 0.85–0.96 from 57k ticks onwards. Detector accusations
  per episode fell from about 2.7 to 2.0, and its pulse use stayed at about 2.3–2.7.
- **Stealth probe** (`cli probe --episodes 1000 --train-episodes 2000`, vs passive, HistGB; train seeds 30000+, test 10000–10999):

| Hider | probe AUROC | top KS features |
|---|---|---|
| trained H (final) | 0.999 | station_entropy 0.79, since_visit 0.77, prev3_station 0.76 |
| BC warm start (nav) | 0.997 | dirchange_frac 0.60, mean_dwell 0.58, last_visit_len 0.57 |
| greedy | 1.000 | station_entropy 0.91, prev3_station 0.89, total_visits 0.89 |
| bv0.6 | 0.976 | station_entropy 0.73, prev3_station 0.72, since_visit 0.71 |

- **Verdict / notes:**
  - **The Hider learned:** extraction vs the passive Detector rose from 0.475 (BC) to 0.98; vs the heuristic Detector from 0.465 to 0.87.
  - **It did not learn to hide.** The probe still separates it almost perfectly (0.999), and its KS profile moved from
    BC-like toward greedy-like (station-tour features). It wins mainly because the learned Detector is weak, not because it is stealthy.
  - **The learned Detector is the weak side.** Against greedy it catches 0.11, while the hand-written heuristic catches 0.315
    (baselines entry). Against npc_clone it catches 0.03, below the 0.10 chance level, because it accuses less often.
    It no longer spends all its guesses at t≈7–9 as in the smoke run, but it has not learned to use the evidence that the probe and
    the heuristic both exploit.
  - Seed 11 only. These are not benchmark claims: one seed, and validation seeds are used for checkpoint monitoring.
- **Next:**
  - Detector warm start (T1 also prescribes Detector PPO vs {greedy, mixed, biased_visitor} before the league; not implemented yet).
  - A longer budget.
  - ≥5 seeds for any claim.
  - Frontier comparison (RQ1) once the Hider's stealth is worth comparing.

## 2026-12-20 — EASY curriculum config + new Detector tools (rules variant)
- **Decision (user):** start easy, make it harder later. A new `configs/easy.yaml` (rules hash `sha256:e3438bdf0477baf7`); the
  spec v0.2 default.yaml is unchanged.
  - **5 dots** (1 Hider + 4 NPCs).
  - **1 guess:** with 3 guesses, random guessing would win about 60%.
  - Heuristic τ 1.5: the max z-score among 5 dots is 1.79.
  - Hider nav hint on.
- **New Detector tools** (config `detector.pulse_pull`, `detector.track`; action layout in `env/actions.py`):
  - **Pull pulse:** the mirror of push. Affected dots are forced to the legal neighbour minimising d_euc to the centre. It shares
    charges (3) and the cooldown (8) with push. The NPC startle response is the same as for push.
  - **Track:** marks one slot for 10 ticks (ticks ts+1…ts+10). Cooldown is 25 ticks from the track start, so at most 40% of the time
    is under tracking. Public event; the observation gains `tracked` (n,) plus scalars (active, remaining, cooldown).
    **Caveat:** all trajectories are already public in the Detector observation, so tracking adds no information to the
    RL Detector. It is currently a UI/visual tool and a learnable no-op. Making it informative needs reduced default visibility (open).
  - Easy action space = 1 + 5 accuse + 36 push + 36 pull + 5 track = 83. The Detector net factorises into 5 types with
    observe-biased init p(observe) = 0.98.
- **UI:** fixed public per-slot colours (validated categorical palette, ≤ 8 dots) plus slot numbers; a "Show Hider" toggle (spoiler,
  any tick); push/pull rings labelled; tracked path and countdown drawn; HUD reads guesses/charges/track cooldown from replay rules.
- **Tests:** 42 passed (8 new in tests/test_tools.py: layout, pull geometry, track window/cooldown, rebuild bit-exact with
  tools, 5-segment factorised distribution, equivariance of accuse/track heads, masks).

## 2026-12-20 — Gates on easy config
- **Command:** `python -m anomaly.cli gates --config configs/easy.yaml --episodes 1000 --seed 10000 --run gates_easy[...]`
- **First attempt (fixed archetype counts 2/1/1):** G1 **FAIL** AUROC 0.573 [0.555, 0.592]; G4 FAIL 0.173 [0.151, 0.198] vs chance 0.20.
  - Diagnosis G1: a composition artefact, not a code leak. With only 4 NPCs in a fixed multiset, a follower-type clone always has exactly
    one fellow follower, while an NPC follower has one only 25% of the time. Clone-follower stop fraction 0.381 vs NPC follower 0.346
    (wanderer 0.258 vs 0.255; visitor 0.315 vs 0.313). Excluding extracted episodes did not change the AUROC (0.569), so this is not an
    extraction-timing effect.
  - Fix: `npc.archetype_sampling: binomial` (p = 0.5/0.25/0.25) in easy.yaml, so every dot is exchangeable.
- **Second attempt (binomial):**

| Gate | Result | Criterion | Verdict |
|---|---|---|---|
| G1 | AUROC 0.521 [0.499, 0.543] | ∋ 0.5, within [0.45, 0.55] | PASS |
| G2 | visitor_clone EXTRACTED 0.108 [0.090, 0.129] | ≤ 0.20 | PASS |
| G3 | greedy EXTRACTED 1.000 [0.996, 1.000] | ≥ 0.90 | PASS |
| G4 | 0.175 [0.153, 0.200] on seeds 10000–10999; **0.201 [0.187, 0.216] on 3,000 fresh seeds 11000–13999** | ∋ guesses/n = 0.20 | borderline on the val block; passes on the larger check |
| G5 | heuristic id(greedy) 0.903 vs id(clone) 0.193, p ≈ 1e-223 | p < 0.01 | PASS |

  G4's chance level is now `guesses / n_dots` (0.10 in spec v0.2). The val-block G4 result is the same draw in both attempts, because
  the slot and Detector RNG streams don't depend on archetypes. The random Detector accused in 995/1000 episodes.

## 2026-12-20 — Easy warm start (BC) + 200k-tick league training
- **Commands:**
  - `python -m anomaly.cli warmstart --config configs/warmstart_easy.yaml --seed 11 --run ws_easy --eval-episodes 200`
  - `python -m anomaly.cli train --config configs/easy.yaml --steps 200000 --i-chose-this-budget --seed 11 --run easy_t1_200k --init runs/ws_easy/checkpoints/warmstart.pt --replays 10`
- **Bug found and fixed:** BC data collection dropped the optional `tracked` key (KeyError). Fixed in agents/bc.py.
- **BC:** val acc 0.426. vs passive EXTRACTED 0.540 [0.471, 0.608]; vs heuristic EXTRACTED 0.350, DETECTED 0.190.
- **Training:** 204,800 ticks, 593 s (≈1,050 ticks/s, about 2× the 30-dot run). Evals on 200 val eps, stochastic, Wilson CI:

| Matchup | 57k | 106k | 156k | final 205k |
|---|---|---|---|---|
| H vs passive: EXTRACTED | 0.995 | 1.000 | 0.995 | 0.995 [0.97, 1.00] |
| H vs heuristic: DETECTED | 0.395 | 0.385 | 0.305 | 0.275 [0.22, 0.34] |
| greedy vs D: DETECTED | 0.190 | 0.475 | 0.540 | 0.505 [0.44, 0.57] |
| mixed vs D: DETECTED | 0.235 | 0.175 | 0.150 | 0.075 [0.05, 0.12] |
| npc_clone vs D: DETECTED (chance 0.20) | 0.175 | 0.205 | 0.190 | 0.160 [0.12, 0.22] |
| H vs D: EXTRACTED / DETECTED | 0.77 / 0.215 | 0.555 / 0.435 | 0.52 / 0.475 | 0.58 / 0.42 [0.35, 0.49] |

  Final Detector tool use per episode against the trained H: 1.0 accusation, 2.27 pulses (1.01 pull), 1.30 tracks. Against
  npc_clone it tracks more (3.40/ep). Against greedy it tracks less (0.72/ep).
- **Stealth probe** (easy config, train 2,000 / test 1,000 eps vs passive): trained H AUROC 0.9997; greedy 1.0000; bv0.6 0.989.
- **Verdict / notes:**
  - **First evidence of a learning Detector.** Against greedy, identification rose from 0.19 to 0.505 (chance 0.20), and against the
    trained Hider it is 0.42. It does not fire at shadows: against npc_clone it stays at chance (0.16). It is still well below the
    heuristic (0.90 vs greedy).
  - **The Hider adapted.** Against the heuristic it is caught 0.275 (greedy: 0.90) while extracting 0.705. Against the
    co-trained Detector the outcome is roughly balanced (0.58 extracted / 0.42 detected).
  - **The Hider is still not stealthy in the probe sense** (AUROC 0.9997): its station-tour features (station_entropy, since_visit,
    prev3_station) separate it from the crowd offline. It beats the heuristic by sidestepping specific heuristic features, not by
    looking like an NPC.
  - The Detector catches `mixed` less over time (0.235 → 0.075): it specialised toward the co-trained Hider's style.
  - Single seed (11), validation seeds used for monitoring, so no benchmark claims.
- **Next:**
  - Make track informative (fog / limited history for untracked dots).
  - Detector warm start vs baselines.
  - More seeds.
  - Then step the curriculum up (10 dots, 2 guesses, …, back to the 30-dot spec).

## 2026-12-20 — Easy stage: +500k ticks (resume), checkpoint selection, web export
- **Command:** `python -m anomaly.cli train --config configs/easy.yaml --steps 704800 --i-chose-this-budget --seed 11 --run easy_t1_700k --init runs/easy_t1_200k/checkpoints/final.pt --replays 10`
  - The resume restores optimizers, pools and counters. The LR schedule is recomputed for the new total, so LR rose from 0.1× back to about 0.74×.
- **Crash found and fixed:** at 671,744 ticks the run died with `PermissionError` from `os.replace(live.json.tmp → live.json)`.
  On Windows the replace fails while the viewer's HTTP server has live.json open. `_write_live` now retries and then skips;
  live output is best-effort. The run was resumed from `latest.pt` (iteration 80, 655,360 ticks) and finished at **712,704 ticks**
  (wall ≈ 18 min total, ≈ 550–700 ticks/s).
- **Eval history** (200 val eps; DETECTED rate of the Hider):

| iter | ticks | vs heuristic | vs co-trained D | greedy vs D |
|---|---|---|---|---|
| 31 | 254k | 0.200 | 0.420 | 0.465 |
| 43 | 352k | 0.215 | 0.260 | 0.400 |
| 49 | 401k | 0.150 | 0.225 | 0.350 |
| 55 | 451k | 0.160 | 0.300 | 0.295 |
| 62 | 508k | 0.305 | 0.305 | 0.285 |
| 68 | 557k | 0.345 | 0.165 | 0.275 |
| 80 | 655k | 0.535 | 0.195 | 0.325 |

  After about 450k ticks the Hider kept improving against its co-trained Detector but became much easier for the heuristic to catch.
  It is **overfitting to its training partner**. The learned Detector also got weaker against greedy (0.465 → 0.325).
- **Checkpoint check on fresh seeds 12000–12399** (400 eps, stochastic):

| Hider | caught by heuristic | caught by final D | vs passive EXTRACTED |
|---|---|---|---|
| final (712,704 ticks) | 0.505 [0.456, 0.554] | 0.235 [0.196, 0.279] | 1.000 |
| iter_00049 (401,408 ticks) | **0.190 [0.155, 0.231]** | 0.278 [0.236, 0.323] | 0.990 |
| easy_t1_200k final | 0.255 [0.215, 0.300] | 0.417 [0.370, 0.466] | 0.988 |

- **Decision:** the web opponent is **iter_00049** (best worst-case detection rate). It was picked on val evals and confirmed on fresh seeds. This is a
  game-opponent choice, not a benchmark claim (single seed).
- **Web export:** `python scripts/export_web.py --ckpt runs/easy_t1_700k/checkpoints/iter_00049.pt --out ../docs`.
  - NumPy port vs PyTorch: max |logit diff| 2.0e-6 over 2,673 observations.
  - Browser controller (CPython) vs passive: EXTRACTED 1.00 over 100 episodes.
  - Headless-Edge (CDP) autotest of docs/: Pyodide boot ≈ 5 s; a full game played and revealed.
- **Tests:** 42 passed.

## 2026-12-20 — Web game: selectable crowd size (2–10 NPCs + Hider)
- **Change:** a crowd selector on the play page. `Game.configure(n_npc)` rebuilds the world with n_npc+1 dots and binomial
  NPC archetypes, so dots stay exchangeable. The same Hider weights are reused: the net is permutation-equivariant over dots
  (a shared entity encoder with mean/max pooling), so it runs for any count. Score is kept per crowd size. Dots 8+ are grey and identified by their number.
- **Check** (`webgame.Game` in CPython, Hider iter_00049 trained at 5 dots, 150 eps per size vs passive Detector, seeds 10000+):

| NPCs | dots | NumPy vs PyTorch max logit diff | Hider EXTRACTED vs passive |
|---|---|---|---|
| 2 | 3 | 1.3e-6 | 1.000 |
| 4 | 5 | 9.5e-7 | 1.000 |
| 6 | 7 | 9.5e-7 | 0.993 |
| 8 | 9 | 1.2e-6 | 1.000 |
| 10 | 11 | 7.2e-7 | 1.000 |

  The Hider still completes its mission at every size. How stealthy it is at untrained crowd sizes was **not** measured; it was trained at 5 dots only.
  Guesses stay at 1 for every size.
- Headless-Edge test: crowd 10 and crowd 2 games start and render, and a full 10-NPC autotest game plays to EXTRACTED.

## 2026-12-20 — Web game: guesses scale with crowd size
- **Rule (user):** guesses = ceil(30% × dots), clamped to [1, 5]. Implemented as the integer `(3n + 9) // 10`, because 0.3 × 10 is
  3.0000000000000004 in floating point. Dots 3/4/5/6/7/8/9/10/11 → guesses 1/2/2/2/3/3/3/3/4. Random-guess win chance ≈ guesses/dots
  (33–40%). Web game only (`webgame.guesses_for`); configs/easy.yaml keeps 1 guess.
- **Note:** the shipped Hider was trained with 1 guess. It sees the Detector's guesses as a normalized scalar (guesses / max), so
  this is a mild distribution shift for the agent. Not retrained.
- **Check:** headless Edge, 10 NPCs: 4 guesses shown; 3 wrong accusations leave 1 guess with accuse still enabled; the 4th, on the
  Hider, ends DETECTED.

## 2026-12-21 — Web game: pixel-art runners, plaza and planters
- **Change (user request):** dots → top-down pixel-art runners, drawn by me in code (`docs/pixelart.js`, CC0; no downloaded assets):
  - Runners: an 8×8 sprite with outline; shirt in the slot colour; hair and skin varied per slot; 4-way facing; idle plus 2 run frames;
    they glide between ticks with requestAnimationFrame. Number badges are kept for identification.
  - Scene: a stone-paved plaza; hedge planters with stone rims, flowers and drop shadows replace the walls; glowing amber pads mark the stations.
  - Drawn at 10 art px per cell into 240×180 and scaled ×4 with smoothing off. Text, trails and menus stay crisp on top.
- UI wording changed from "dots" to "runners". Rules and simulator are unchanged.
- **Check:** headless Edge: renders at 5 and 11 runners; the click menu works (track applied); a full autotest game plays to the end.

## 2026-12-21 — Mobile rules variant: portrait map, mixed crowd sizes, visit stats, 5-tick extraction (code + config)
- **Goal (user requests, in order):** train the Hider 500k more ticks over varying crowd sizes; portrait map for vertical
  phone screens; then a smaller map with bigger cells; agents told how many stations every runner has visited; the Hider
  only has to survive 5 ticks after its mission (the 15-tick run-out made it obvious).
- **Config:** `configs/mobile.yaml` (inherits easy.yaml). It is a web-game variant, **not** the benchmark; default.yaml is unchanged.
  - Map 10×18 (180 cells; was 24×18). Point-symmetric under (x, y) → (9−x, 17−y): stations A↔F, B↔E, C↔D, and the planters.
  - Pulse grid 4×9: origin (0,1), step (3,2), so still 36 centers and the Detector's push/pull heads keep their shape. Radius 2 instead of 3:
    a 7×7 pulse would cover 70% of the map's width.
  - `world.n_dots_choices: [3..11]`. Guesses = ceil(30% of dots) clamped to 1–5 (`detector.guesses_rule: ceil30`), the web-game rule.
  - `mission.extraction_ticks: 5` (default 15).
  - `obs.visit_stats: true`: slot_summary gets 2 columns for every dot, built from public positions only and seen by both roles:
    total station visits / 12 (clipped) and distinct stations visited / 6.
- **Code:**
  - `geometry.py`: optional `detector.pulse_origin` / `pulse_step`. The defaults reproduce the spec §8.4 formula; a test checks this.
  - `env/crowd.py`: `config_for_dots` and `guesses_for`, shared by the trainer and the web game (shipped to docs/).
  - `train.py`: env i plays size `sizes[i % 9]` (36 envs = 4 per size). Envs of one size form a group (their observations stack).
  - `ppo.py`: grouped update. Every minibatch takes a proportional share of every group, and the loss is the size-weighted mean.
    Single-size configs are unchanged: a tiny run at HEAD vs the new code gives **bit-identical weights** (default.yaml and
    easy.yaml, 4 iterations).
  - `models.py`:
    - DetectorNet sizes the accuse/track segments from the observation, so one net plays any crowd size.
    - `static_map` is taken from the config, not the checkpoint, so weights carry across maps (the conv ends in adaptive pooling).
    - Net surgery: a checkpoint with the 24-column summary loads into the 26-column net with zero columns for the new inputs, giving the
      same policy (test). When shapes change, the trainer resets Adam state and resumes everything else.
    - `TorchPolicy.from_checkpoint` builds geometry from the eval config and architecture from the checkpoint config.
  - `cli.py`: with several sizes, evals run at `train.eval_dots` (3, 7, 11), with keys suffixed `@n`.
  - `export_web.py`: verifies NumPy against torch over all trained sizes; `meta.json` gains `trained_dots` and `map`.
  - Note: `config_hash` covers world/mission/npc/detector/rewards, not `obs`, so the hash does not change when visit_stats is toggled.
- **Heuristic baseline caveat:** `tau: 1.5` was tuned for 5 dots. With 3 dots the largest possible z-score is 2/√3 = 1.15, so the heuristic
  only accuses at its forced tick 150. At 3 dots it is not a meaningful opponent.
- **Before training, 15×27 portrait map (portrait_mix.yaml), Hider = easy_t1_700k iter_00049 unchanged, seeds 12000–12399 (400 eps):**

| matchup | 3 dots EXTRACTED | 3 dots DETECTED | 7 dots EXTRACTED | 7 dots DETECTED | 11 dots EXTRACTED | 11 dots DETECTED |
|---|---|---|---|---|---|---|
| greedy vs passive | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| H vs passive | 0.960 [0.936, 0.975] | 0.000 | 0.943 [0.915, 0.961] | 0.000 | 0.945 [0.918, 0.963] | 0.000 |
| H vs heuristic | 0.925 | 0.068 [0.047, 0.096] | 0.568 | 0.420 [0.373, 0.469] | 0.583 | 0.390 [0.343, 0.439] |
| greedy vs heuristic | 1.000 | 0.000 | 0.022 | 0.978 | 0.025 | 0.975 |

  (`runs/portrait_before/eval.json`)
- **Stopped runs** (each superseded by a rule change the user asked for; all start from easy_t1_700k iter_00049, seed 11):

| run | config | ticks reached | why stopped |
|---|---|---|---|
| portrait_mix_500k | portrait_mix.yaml, 15×27 (sha256:7321030d35ea8725) | 512,000 | map changed to 10×18 |
| mobile_mix_500k | mobile.yaml without visit stats (sha256:ed81bedb41c80c7d) | 456,704 | visit-stats features added |
| mobile_visits_500k | mobile.yaml + visit stats, extraction 15 | ≈512k | extraction changed to 5 ticks |

  portrait_mix_500k, first eval (512k ticks, 100 val eps per size), for the record only. Detected rate of the Hider:
  heuristic 0.06 / 0.50 / 0.37 and co-trained D 0.32 / 0.45 / 0.42 at 3 / 7 / 11 dots.
- **Throughput:** 36 envs at 3–11 dots ran at ≈270–380 ticks/s on this machine (4 torch threads). One eval round (3 sizes × 6 matchups × 100 eps)
  took ≈10 min, so mobile.yaml evaluates every 125k ticks.
- **Tests:** 52 passed (new tests/test_crowd_portrait.py: map symmetry and pulse coverage, config_for_dots, any-size Detector,
  cross-map loading, net surgery equivalence, grouped-PPO identity, mixed-crowd training determinism, visit stats, 5-tick extraction).

## 2026-12-21 — Web game: sound, station landmarks, runner names, phone layout
- **Sound** (`docs/sound.js`, Web Audio, synthesized, CC0, no audio files): footsteps (2 noise taps per moving runner per tick,
  panned by x); a 16-step A-minor music loop; effects for pulses, track, wrong accusation and win/lose.
  - As the clock runs down, the tempo goes from 84 to 148 BPM and the filters open. Kick, snare, hats, arpeggio and a ticking clock
    join in, and a heartbeat plays after 85% of the horizon.
  - Intensity uses **public state only** (tick / horizon, guesses used), so the audio carries no Hider information.
  - Toggle with the Sound button or M (saved). Music ducks while paused.
- **Stations:** named landmarks with their own pixel art: Fountain (A), Café (B), Newsstand (C), Statue (D), Bus Stop (E),
  Ice Cream (F). The env still uses keys A–F; names are display only. Pulse events read "near the <station>" (nearest station: public).
- **Runner names** are fixed per slot (Ada, Ben, Cleo, Dev, Eli, Fay, Gus, Hana, Ivo, Juno, Kai, …). Initials are unique and used as badges.
  The Hider's slot is random each game, so names carry no information. The practice/reveal Hider marker is now ★ (it was "H", which clashed with Hana).
- **Layout:** the canvas is sized from the map (40 px per cell = 4× the pixel art). CSS fits it to the viewport, width-limited on phones and height-limited on
  desktop. On phones (≤600 px): HUD above the board, one-row scrolling toolbar. Scores are keyed by map size; the 24×18 keys are unchanged.
  Rules text (stations, dwell, extraction, pulse radius) now comes from the config.
- **Check** (headless Edge via Playwright, 390×844 phone and 1366×768 desktop; scratch preview with mobile.yaml and the old weights):
  a 10-NPC game plays, the menu shows names, and the reveal shows the mission as station names. No JS errors; two 404s for favicon.

## 2026-12-21 — mobile_500k: +500k ticks on mobile.yaml (all crowd sizes), interim web export
- **Command:** `python -m anomaly.cli train --config configs/mobile.yaml --steps 901408 --i-chose-this-budget --seed 11 --run mobile_500k --init runs/easy_t1_700k/checkpoints/iter_00049.pt --replays 10 --threads 4`
  - Full resume of iter_00049 (pools, counters, RNG), except Adam state, which was reset by the net surgery (visit-stats inputs).
    The LR schedule is recomputed for the new total.
- **Config / seed / budget:** mobile.yaml sha256:210db1ee1a05e8ab (obs.visit_stats on; not part of the hash). Seed 11. 401,408 → **908,288** ticks
  (+506,880 = 55 iterations × 36 envs × 256). Budget chosen by the user.
- **Machine:** this Windows PC, CPU, 4 torch threads. 2,302 s wall including 4 eval rounds; ≈300–335 ticks/s while training.
- **Results** (val seeds 10000–10099, 100 eps per size, stochastic; DETECTED rate of the Hider; chance = guesses/dots = 0.33 / 0.43 / 0.36):

| ticks | H vs heuristic 3 / 7 / 11 | H vs co-trained D 3 / 7 / 11 | greedy vs D 3 / 7 / 11 |
|---|---|---|---|
| 502,784 | 0.00 / 0.58 / 0.46 | 0.39 / 0.46 / 0.41 | 0.50 / 0.62 / 0.61 |
| 631,808 | 0.00 / 0.66 / 0.56 | 0.38 / 0.42 / 0.37 | 0.61 / 0.70 / 0.70 |
| 751,616 | 0.00 / 0.62 / 0.45 | 0.41 / 0.48 / 0.51 | 0.58 / 0.59 / 0.68 |
| 880,640 | 0.01 / 0.57 / 0.46 | 0.36 / 0.57 / 0.52 | 0.57 / 0.64 / 0.69 |
| 908,288 (final) | 0.01 / 0.57 / 0.47 | 0.41 / 0.63 / 0.44 | 0.56 / 0.60 / 0.64 |

  Final, with Wilson CIs (`runs/mobile_500k/final_eval.json`):
  - H vs D: 0.41 [0.32, 0.51] / 0.63 [0.53, 0.72] / 0.44 [0.35, 0.54].
  - npc_clone vs D: 0.34 [0.26, 0.44] / 0.43 [0.34, 0.53] / 0.35 [0.26, 0.45].
  - H vs passive: EXTRACTED 0.99 / 1.00 / 1.00.
- **Verdict / notes:**
  - The learned Detector catches an NPC-behaving "Hider" (npc_clone) at chance level, so it does not flag NPC behaviour as anomalous.
  - The trained Hider is caught above chance by both the co-trained D and the heuristic (0.57 at 7 dots), so it is not yet indistinguishable from NPCs.
  - The heuristic at 3 dots is degenerate (tau caveat above).
  - Single seed, 100 eps per size: wide CIs. No benchmark claim (not the benchmark rules; gates not run on this variant).
- **Web export (interim):** `python scripts/export_web.py --ckpt runs/mobile_500k/checkpoints/final.pt --out ../docs`.
  - NumPy vs torch: max |logit diff| 1.9e-6 over 1,736 observations (sizes 3–11).
  - Controller vs passive: EXTRACTED 1.000 at 3 / 5 / 11 runners (100 eps each).
  - Headless Edge: phone and desktop games play, autotest OK, no JS errors.
- **Tests:** 52 passed.
- **Next:** the user-chosen +2M ticks continue from this checkpoint (run mobile_2500k, configs/mobile_long.yaml: same rules,
  evals every 250k). It started automatically after this run (target 2,901,408 ticks). Then select a checkpoint on fresh
  seeds 12000+ and re-export.

## 2026-12-21 — City Plaza preview final accusation rule
- **Goal:** End the local 3D case immediately on the last wrong guess, at the user's request. Keep training, benchmark rules and the main web export unchanged.
- **Command:** `cd docs/preview3d` then `python -m pytest -q test_plaza.py`
- **Config / seed / budget:** `docs/preview3d/rules.json` SHA256 7A18BCA4F1A9404D9D62482FED7CE33B1F8F8943D764D1E410017A1BACB8C3AE over `docs/model/config.json` SHA256 5557410DE0D3E6D87DBE16226F70B92F786504597FF3030F9761E0CFFA2E79C0. Unit tests use seeds in 0–5 and seed 42. No training or evaluation budget.
- **Machine:** Windows CPU, pytest reported 0.24 s. Throughput and confidence intervals do not apply to these assertions.
- **Results:** 2 preview tests passed. Final misses terminate in the accusation phase without movement or further steps. A correct last accusation still wins.
- **Verdict / notes:** Preview only. OUT_OF_GUESSES uses the escape loss payoff. The terminal report and full route replay are available only after termination. Notebook, predictions and 15-tick review use public observations.
- **Next:** Rerun preview tests when updating the exported game.

## 2026-12-22 — mobile_2500k (+2M ticks) and checkpoint selection
- **Goal:** Continue the mobile-rules Hider/Detector league by the user-chosen +2M ticks, then pick the web opponent on fresh seeds.
- **Command:** `python -m anomaly.cli train --config configs/mobile_long.yaml --steps 2901408 --seed 11 --run mobile_2500k --init runs/mobile_500k/checkpoints/final.pt --i-chose-this-budget`; then `python scripts/select_checkpoint.py --config configs/mobile.yaml --detector runs/mobile_2500k/checkpoints/final.pt --ckpts "runs/mobile_2500k/checkpoints/iter_*.pt" runs/mobile_2500k/checkpoints/final.pt runs/mobile_500k/checkpoints/final.pt --seed 12000 --episodes 400 --out runs/mobile_2500k/selection.json`; then `python scripts/export_web.py --ckpt runs/mobile_2500k/checkpoints/iter_00114.pt --out ../docs`
- **Config / seed / budget:** mobile_long.yaml (same rule hash as mobile.yaml, sha256:210db1ee1a05e8ab), seed 11, 908,288 → 2,908,160 ticks. Selection seeds 12000–12399, 400 episodes per cell.
- **Machine:** Windows CPU; about 2 h wall for 2.0M ticks (~280 ticks/s), from checkpoint timestamps.
- **Results (selection, Hider detected rate, lower = better Hider; reference D = mobile_2500k final; 95% CIs are in selection.json):**

| Hider ckpt | ticks | D@3 | D@7 | D@11 | heur@7 | heur@11 | passive ext@7 | score |
|---|---|---|---|---|---|---|---|---|
| mobile_500k final | 908k | 0.432 | 0.565 | 0.472 | 0.590 | 0.510 | 1.000 | 0.514 |
| **iter_00114** | 1.00M | 0.412 | 0.500 | 0.422 | 0.610 | 0.522 | 1.000 | **0.493** |
| iter_00142 | | 0.525 | 0.685 | 0.618 | 0.530 | 0.485 | 1.000 | 0.569 |
| iter_00169 | | 0.475 | 0.588 | 0.540 | 0.672 | 0.570 | 1.000 | 0.569 |
| iter_00196 | | 0.440 | 0.580 | 0.495 | 0.618 | 0.600 | 1.000 | 0.546 |
| iter_00223 | | 0.460 | 0.535 | 0.487 | 0.562 | 0.557 | 1.000 | 0.520 |
| iter_00250 | | 0.460 | 0.555 | 0.560 | 0.613 | 0.520 | 0.983 | 0.541 |
| iter_00277 | | 0.432 | 0.482 | 0.500 | 0.718 | 0.652 | 1.000 | 0.557 |
| iter_00304 | | 0.400 | 0.507 | 0.453 | 0.665 | 0.623 | 1.000 | 0.529 |
| mobile_2500k final | 2.91M | 0.352 | 0.458 | 0.393 | 0.785 | 0.743 | 1.000 | 0.546 |

  Export of iter_00114: NumPy vs PyTorch max |logit diff| 2.38e-6 over 1880 obs; web controller vs passive EXTRACTED 1.00 / 1.00 / 0.99 at 3 / 5 / 11 runners (100 episodes each). Headless Edge phone + desktop tests: no page errors, autotest OK. pytest: 52 passed. preview3d test_plaza.py: 2 passed.
- **Verdict / notes:** The extra 2M ticks did not give a clearly better Hider. The final Hider beats its own league Detector best (it is the D it trained against), but the fixed heuristic catches it far more often (0.785 at 7 dots), so it overfit to the learned Detector. Selection picked iter_00114 (~1.0M ticks); differences against the 500k final are within the CIs. The reference D is the final D, which favours Hiders it has not seen recently; treat the ranking as indicative only. No G1–G5 benchmark claim (mobile is a non-benchmark variant). docs/model/config.json now has SHA256 A8A557C7…CFDC, so the hash recorded in the preview3d entry above is stale; its tests still pass.
- **Next:** If more training is wanted, add the heuristic Detector to the league opponents to stop overfitting to the learned D.

## 2026-12-22 — 3D City Plaza becomes the only web game
- **Goal:** Replace the 2D pixel-art play page with the 3D plaza (user request). The 2D version is removed, not kept as an option.
- **Command:** moved `docs/preview3d/*` to `docs/`; removed `docs/play.js`, `docs/pixelart.js` and the old `docs/index.html`; fixed `../model`, `../py`, `../play.css`, `../sound.js` paths; asset version tag v=12. Then `cd docs && python -m pytest -q test_plaza.py`; Playwright (Edge, SwiftShader) `/?autotest` at 1400×1000 and 390×844.
- **Config / seed / budget:** model unchanged (mobile_2500k iter_00114, docs/model/config.json SHA256 A8A557C7…CFDC); rules.json unchanged. Autotest seed 12345 with random legal Detector actions. No training budget.
- **Machine:** Windows CPU, local `http.server`.
- **Results:** test_plaza.py 2 passed. Autotest OK at both viewports (EXTRACTED t=70 desktop, EXTRACTED t=90 phone; random-action Detector, not a performance measure). No page or console errors.
- **Verdict / notes:** The live game now uses the plaza rule variant: a last wrong guess ends the case as OUT_OF_GUESSES (escape-loss payoff). Exported simulator, training and benchmark unchanged.
- **Next:** none.

## 2026-12-22 — Rule flag `detector.last_miss_ends` + config mobile_plaza.yaml
- **Goal:** Let training use the web game's plaza rule (a wrong last guess ends the case as OUT_OF_GUESSES, Hider wins with the escape payoff), so an AI Detector can be trained for the new "play as Hider" role.
- **Command:** code change in `env/world.py` (flag, default off), `configs/mobile_plaza.yaml` (`inherit: mobile.yaml`, `detector.last_miss_ends: true`, `train.mode: pure`, eval every 250k). docs/plaza_game.py now sets the flag instead of overriding the step. Tests: `tests/test_plaza_rule.py` (4), `tests/test_playtest.py` (7).
- **Config / seed / budget:** mobile_plaza.yaml sha256:9408c24b8354fa2f. default.yaml / mobile.yaml unchanged (flag absent = off; test checks mobile.yaml keeps it off).
- **Verdict / notes:** Non-benchmark web variant; no G1–G5 claim. Also added `train --freeze {hider,detector}` (frozen role gets no PPO update; resume only from a checkpoint with the same freeze set) and `P_out_of_guesses` in evaluation output.

## 2026-12-22 — Detector best response vs frozen web Hider (mobile_plaza_dbr_1m)
- **Goal:** Train an AI Detector for the web game's Hider role, against the current web Hider (mobile_2500k iter_00114), under the plaza rule.
- **Command:** `python -m anomaly.cli train --config configs/mobile_plaza.yaml --steps 1000000 --seed 11 --run mobile_plaza_dbr_1m --init runs/mobile_2500k/checkpoints/iter_00114.pt --freeze hider --i-chose-this-budget` (budget chosen by the user: 1M ticks). Evaluation: `python -m anomaly.cli evaluate --config configs/mobile_plaza.yaml --hider H --detector D --episodes 1000 --seed 10000 --workers 6 --run eval_mobile_plaza_dbr` for each pair below.
- **Config / seed / budget:** mobile_plaza.yaml sha256:9408c24b8354fa2f, seed 11, 1,004,544 ticks (pure self-play vs frozen Hider, N=36 envs × L=256). Both nets initialized from iter_00114 (weights only). Eval seeds 10000–10999 (validation), 1000 episodes per cell, crowd sizes 3–11 per config, stochastic policies.
- **Machine:** Windows, CPU training (`device: cpu`), 3,943.5 s wall, ~255 ticks/s.
- **Results (rate, 95% CI; H = iter_00114 Hider, D_old = iter_00114 Detector, D_new = mobile_plaza_dbr_1m final):**

| Hider | Detector | DETECTED | OUT_OF_GUESSES (Hider wins) | EXTRACTED | Hider payoff |
|---|---|---|---|---|---|
| H | D_new | 0.895 [0.874, 0.913] | 0.105 [0.087, 0.126] | 0.000 | -0.790 [-0.826, -0.752] |
| H | D_old | 0.540 [0.509, 0.571] | 0.460 [0.429, 0.491] | 0.000 | -0.080 [-0.142, -0.020] |
| greedy | D_new | 0.256 [0.230, 0.284] | 0.744 [0.716, 0.770] | 0.000 | +0.488 [0.432, 0.540] |
| greedy | D_old | 0.419 [0.389, 0.450] | 0.581 [0.550, 0.611] | 0.000 | +0.162 [0.098, 0.224] |
| mixed | D_new | 0.457 [0.426, 0.488] | 0.543 [0.512, 0.574] | 0.000 | +0.086 [0.024, 0.144] |
| mixed | D_old | 0.439 [0.409, 0.470] | 0.561 [0.530, 0.591] | 0.000 | +0.122 [0.064, 0.182] |
| npc_clone | D_new | 0.386 [0.356, 0.417] | 0.614 [0.583, 0.644] | 0.000 | +0.228 [0.166, 0.286] |
| npc_clone | D_old | 0.437 [0.407, 0.468] | 0.563 [0.532, 0.593] | 0.000 | +0.126 [0.066, 0.188] |
| H | heuristic | 0.573 [0.542, 0.603] | 0.385 [0.355, 0.416] | 0.042 [0.031, 0.056] | -0.146 [-0.206, -0.086] |

  Training rollouts: detected rate 0.50 (it 1) → 0.79 (it 15) → end-of-run eval H_vs_D 0.73 / 0.94 / 0.87 at 3 / 7 / 11 dots (100 episodes each, in final_eval.json). Under this rule no Hider extracts against either learned Detector: the Detector always spends its guesses before the escape, so the case ends DETECTED or OUT_OF_GUESSES.
- **Verdict / notes:** Strong best response to the one Hider it trained against (0.54 → 0.90 detected), but it overfit: against the scripted greedy Hider it is clearly worse than D_old (0.26 vs 0.42, CIs disjoint), and no better against mixed / npc_clone. A human Hider who does not move like iter_00114 is likely to beat D_new more often than D_old. Non-benchmark variant, no G1–G5 claim.
- **Next:** Choose the web opponent (D_new vs D_old), or train against a pool (frozen H + greedy/mixed/npc_clone hiders) to get a robust Detector.
