# ANOMALY: Adversarial Reinforcement Learning Game
## Game design and implementation specification for Codex / Claude Code

**Version:** 0.2 (revised from 0.1 after design and research review)
**Scope:** Fixed environment, two-player, asymmetric, zero-sum, partially observable multi-agent reinforcement learning (MARL)
**Status:** Implementation-ready specification. All numeric defaults are starting values. Section 12 lists the **calibration gates** that must pass before any of them is treated as a benchmark.

---

## 0. How to read this document

| Part | Sections | Audience |
|---|---|---|
| A. Review of v0.1 | §1 | Designer, researcher, reviewer |
| B. Game rules (normative) | §2 to §10 | Coding agent, designer |
| C. Learning system (normative) | §11 to §14 | Coding agent, researcher |
| D. Engineering (normative) | §15 to §19 | Coding agent |
| E. Appendices (informative) | App. A to E | Everyone |

**Normative language.** MUST / MUST NOT = a hard requirement with a test. SHOULD = the default, which may be changed only with a documented reason in the README. MAY = optional.

**Unit conventions.** All time is in integer **ticks** (1 tick = 0.5 simulated s). All budgets are **environment ticks**, not agent transitions. Coordinates are integer `(x, y)` with the origin at the top left, x increasing to the right and y increasing downward. All ranges are inclusive.

---

# PART A: REVIEW OF v0.1

## 1. Design and research review

The v0.1 spec is well engineered on information boundaries, collision neutrality and reproducibility. Those parts are kept almost unchanged. However, it has several **game-breaking design flaws** and **research-validity problems**. With them in place the benchmark would either be trivially solved or impossible to learn. Each finding below was checked by reasoning about the rules, and the key ones by a quick simulation of the v0.1 geometry (App. A).

### 1.1 Findings table

Severity: 🔴 breaks the game or the experiment · 🟠 seriously distorts results · 🟡 ambiguity or quality issue.

| ID | Sev | Lens | Finding in v0.1 | Evidence | Fix (section) |
|---|---|---|---|---|---|
| F1 | 🔴 | Design + research | **The mission can be completed by copying NPC code.** A mission-blind clone of the *station visitor* archetype completes the A→B→C-in-order mission in **≈72%** of episodes. The mission is credited as an ordered *subsequence*, and a visitor reaches roughly 8 to 10 stations in 180 ticks, so its random tour almost always contains any given permutation. Such a Hider is perfectly indistinguishable from NPCs. This directly contradicts v0.1 §5 ("cannot win by simply copying NPC code"). | Sim in App. A: 3,000 episodes, 0.724 | 6 stations, ordered 3-of-6 mission, 3-tick dwell to credit, extraction window. The free-ride rate drops to **≈11%** (App. A). Gate G2 in §12. |
| F2 | 🔴 | Design | **Waiting is a dominant Detector strategy.** Wrong guesses cost nothing except the guess, the episode always runs to tick 179, and a correct accusation pays the same +1 at any tick. So the optimal Detector observes for the whole game and accuses at ticks 177, 178 and 179 with maximum information. There is no time pressure, which contradicts the tagline "find it before it disappears". | Rules analysis | The Hider **wins by extraction**: after completing the mission it must survive 15 more ticks, then the episode ends (§9). The Detector must now act *before* the Hider escapes. |
| F3 | 🔴 | Research | **The observation window cannot see the evidence.** The decisive evidence (the order of station visits) spans 60 to 150 ticks, but the observation holds only the last 16 ticks (8 s), and v0.1 forbids recurrence in the first version. A feed-forward Detector cannot integrate evidence over the episode. | 3 stations about 12 to 17 moves apart (App. B) plus dwell ⇒ one A→B→C tour takes at least 40 ticks | Multi-resolution history (16 ticks at full rate plus 16 samples at stride 4) and **per-slot public summary features** computed only from public trajectories (§10.2). A test checks that they can be rebuilt from a replay. |
| F4 | 🔴 | Research | **The untrained Detector burns all its guesses in the first ~3 ticks.** Under a uniform initial policy over 67 actions, 30 are accusations. Once a pulse puts pulses on cooldown, the accusation probability rises to 30/31. Early training therefore learns from a degenerate "accuse at t≈0" regime. | Sim: all 3 guesses spent by tick **3.0** on average | Factorized Detector head (action type, then target) with an initial bias of p(observe) ≈ 0.98 (§11.3). |
| F5 | 🟠 | Design | **The pulse carries almost no information.** Every dot, the Hider included, is force-moved by the same deterministic rule for one tick, and NPCs then simply resume their behavior. The Hider's post-pulse behavior (resume its route) is the same as a station visitor's, so there is nothing to detect. The pulse is also weak as a disruption, because a dot hemmed in by others mostly stays put. | Rules analysis | NPCs get a **scripted startle response** (private, stochastic: freeze or flee for 1 to 4 ticks, and with probability 0.5 abandon the current target). The Hider is free after the forced tick and must *choose* how to react. A pulse that knocks the Hider off a station also **resets its dwell counter**. This creates a real "Turing test moment" and a real mission cost (§8.4). |
| F6 | 🟠 | Research | **Snapshot cadence does not match the budget.** 32 envs × 360 ticks = 11,520 ticks per iteration, so a 1M-tick run is about 87 iterations. A snapshot every 25 iterations gives **3 snapshots per million ticks**, and the 20-snapshot pool would need about 5.8M ticks to fill. The "league" is effectively absent at the example budgets. | Arithmetic | Cadence is defined in ticks (every 80k ticks), the rollout is shortened to 256 ticks per env, and there is a retention policy (§13.4). |
| F7 | 🟠 | Research | **No exploitability measurement.** Cross-play matrices and win rates near 50% cannot tell a strong equilibrium from mutual weakness. v0.1 notes this but provides no tool for it. | Standard MARL methodology | Best-response (BR) evaluation (an exploitability proxy) plus a **stealth probe AUROC** that does not depend on the Detector (§14.3, §14.4). |
| F8 | 🟠 | Research | **No reference frontier for the Hider.** "Beats random/greedy" is a weak claim. The natural reference is the stealth-versus-success trade-off that hand-crafted Hiders can reach. | — | Parameterized **biased-visitor Hider** baseline family (β ∈ [0,1]) that traces a Pareto frontier. A learned Hider should land above it (§13.6, §14.5). |
| F9 | 🟠 | Research | **High variance in episode difficulty.** With archetypes sampled independently, the number of station visitors is Binomial(29, 0.3): mean 8.7, sd ≈ 2.5. An episode with 3 visitors makes the Hider stand out, which inflates evaluation variance. | Binomial sd | Fixed archetype counts per episode (14 / 9 / 6), shuffled across slots. Binomial sampling is kept as an ablation (§6.1). |
| F10 | 🟠 | Research | **Too few seeds** (3 training seeds) for MARL, where results across seeds are heavy-tailed. | Common practice | ≥5 training seeds, IQM with stratified bootstrap CIs, Wilson intervals per matchup (§14.6). |
| F11 | 🟡 | Design | **Hider exploration is hopeless at initialization.** A random walk almost never completes an ordered 3-station mission (even less so with a dwell requirement), and the reward is terminal and sparse. | — | A behavior-cloning warm start from heuristic Hiders is the default for the *warm-start track*. Shaping stays optional and off in the benchmark (§13.5). |
| F12 | 🟡 | Design | A pulse center lies **inside an obstacle**: (13, 7) is in obstacle 3. | Geometry check | Allowed and documented. The center is a point, and dots around it are affected normally (§8.4). |
| F13 | 🟡 | Spec | Mixed metrics: the pulse area uses Chebyshev distance, the flee rule Euclidean, and the follower "distance" was unspecified. | — | Every distance is named explicitly (§3.4). |
| F14 | 🟡 | Spec | NPC sub-step order (pause draw, then archetype rule) and the initial heading were underspecified. | — | Exact per-tick NPC pseudocode (§6.3). |
| F15 | 🟡 | Spec | The PettingZoo action-mask transport was unspecified. | — | `Dict(observation, action_mask)` per agent (§10.1). |
| F16 | 🟡 | Research | "Movement correlation" was undefined as a similarity metric. | — | Concrete feature set plus a two-sample test (KS) and probe AUROC (§14.4). |

### 1.2 What is kept from v0.1 (validated as good)

- A fixed 24×18 grid, the same three obstacles, a horizon of 180 ticks, 30 identical dots, and a 9-action movement space.
- Simultaneous, role-neutral collision resolution with seeded arbitration. No swaps, and no corner cutting.
- Strict separation between public and private information, with a regression test on private-field swaps.
- Independent PPO, separate parameters, and a historical opponent pool.
- Zero-sum terminal payoffs, no nonterminal reward by default, and optional shaping kept out of the benchmark.
- The discipline of never fabricating results and of the operator choosing the budget.

### 1.3 Change log v0.1 → v0.2 (summary)

| Area | v0.1 | v0.2 |
|---|---|---|
| Stations | 3 (A, B, C) | 6 (A to F); A, B and C keep their coordinates |
| Mission | Permutation of 3 (6 possibilities) | Ordered 3 of 6 distinct (120 possibilities) |
| Station credit | Occupy the cell for 1 tick | Occupy the cell at the end of **3 consecutive ticks** |
| Hider win | Mission complete + undetected at tick 179 | Mission complete + **survive a 15-tick extraction window** → immediate terminal win |
| Pulse | Forced 1-tick flee, no NPC reaction | Forced 1-tick flee + private NPC **startle** response + dwell reset |
| NPC archetypes | Independent sampling 50/30/20 | Fixed counts 14/9/6, shuffled |
| Observation | 16-tick history | 16 ticks at full rate + 16 at stride 4 + per-slot public summaries |
| Detector head | Flat 67-way categorical | Factorized type → target, observe-biased init (env API still Discrete(67)) |
| League cadence | Every 25 iterations | Every 80k env ticks, pool of 20, explicit retention |
| Evaluation | Win rates, cross-play | + best-response exploitability, stealth probe AUROC, baseline frontier, calibration gates |
| Seeds | 3 | ≥5 |

---

# PART B: GAME RULES (NORMATIVE)

## 2. Concept and design pillars

> One of these dots has a mission. Find it before it slips away.

There are 30 visually identical dots. Twenty-nine are scripted NPCs and one is the **Hider**, a trainable policy. A separate trainable **Detector** watches the whole arena from above and tries to identify the Hider. It does this through observation, three accusations and three crowd-disturbing pulses.

**Design pillars**, which every rule should serve:

1. **Forced deviation.** The mission must force the Hider to deviate *measurably* from the crowd's behavior distribution. If NPC-like behavior completes the mission for free, the game is solved (F1). The Hider's skill is to *minimize* how detectable that deviation is.
2. **Time pressure on both sides.** The Hider wants to finish quickly, which makes it look goal-directed. The Detector must act before the Hider extracts, which pushes it to accuse with incomplete evidence (F2).
3. **Interventions are experiments.** A pulse is a probe. It costs a scarce charge, disrupts the Hider's mission, and reveals information through the *difference* between the scripted NPC reaction and the Hider's chosen reaction (F5).
4. **No artifact wins.** Every Detector advantage must come from behavior. Any advantage from slot order, collision order, spawn rules or timing is a bug (§12, gate G1).
5. **Human-swappable.** Either policy can be replaced by a human through the same action and observation interfaces.

**Game-theoretic classification.** A two-player, zero-sum, finite-horizon, simultaneous-move stochastic game with imperfect information. Neither actor can access the other's weights, internal state, optimizer or private observations during play.

### 2.1 Research questions and testable hypotheses

| RQ | Question | Operational hypothesis | Primary metric |
|---|---|---|---|
| RQ1 | Can an RL Hider learn to imitate crowd behavior under mission pressure? | A trained Hider attains a (stealth, success) point strictly above the biased-visitor frontier | Frontier dominance (§14.5) |
| RQ2 | Can a Detector learn to use interventions rather than only guess? | Ablating pulses (masking them) lowers the trained Detector's identification rate significantly | Δ identification rate, paired seeds |
| RQ3 | Does training against a league improve robustness? | League-trained policies have lower BR exploitability than pure current-vs-current policies at an equal tick budget | BR gain (§14.3) |
| RQ4 | Do strategies generalize across spawn and NPC randomness? | The gap between validation and final-test performance stays inside CI overlap | Win-rate gap |

## 3. Fixed game world

### 3.1 Arena parameters

| Parameter | Default |
|---|---:|
| Width | 24 cells (x = 0…23) |
| Height | 18 cells (y = 0…17) |
| Total dots | 30 |
| NPC count | 29 |
| Hider count | 1 |
| Tick duration | 0.5 simulated s |
| Episode horizon `T` | 180 ticks (t = 0…179) |
| Movement | 8 neighbors or stay |
| Static obstacle O1 | x = 7…8, y = 3…8 |
| Static obstacle O2 | x = 15…16, y = 9…14 |
| Static obstacle O3 | x = 10…13, y = 7 |
| Free (walkable) cells | 404 (verified connected) |

### 3.2 Stations

| ID | Index | Coordinate | Note |
|---|---:|---|---|
| A | 0 | (3, 3) | from v0.1 |
| B | 1 | (20, 4) | from v0.1 |
| C | 2 | (12, 14) | from v0.1 |
| D | 3 | (3, 15) | new |
| E | 4 | (21, 15) | new |
| F | 5 | (12, 2) | new |

Stations are walkable single cells. They are not obstacles, and several dots cannot share one: occupancy rules apply, so stations can be **contested**, which is intended. Shortest-path distances are in App. B.

### 3.3 Map (`#` = obstacle, letters = stations)

```text
   012345678901234567890123
 0 ........................
 1 ........................
 2 ............F...........
 3 ...A...##...............
 4 .......##...........B...
 5 .......##...............
 6 .......##...............
 7 .......##.####..........
 8 .......##...............
 9 ...............##.......
10 ...............##.......
11 ...............##.......
12 ...............##.......
13 ...............##.......
14 ............C..##.......
15 ...D.................E..
16 ........................
17 ........................
```

### 3.4 Distance definitions (used everywhere by name)

| Name | Definition | Used by |
|---|---|---|
| `d_path(p, q)` | Shortest number of legal moves on the 8-connected free-cell graph, with no corner cutting | Visitor navigation, greedy Hider |
| `d_cheb(p, q)` | max(\|dx\|, \|dy\|) | Pulse area, follower activation, station proximity |
| `d_euc(p, q)` | sqrt(dx² + dy²) | Pulse flee rule, follower target selection |

### 3.5 Movement legality

A move from `p` with delta `(dx, dy)` is **geometrically legal** if and only if all of these hold:

1. The target is inside the grid and not an obstacle.
2. For diagonal moves, *both* cardinal neighbors `(x+dx, y)` and `(x, y+dy)` are free. No corner cutting.
3. Stay `(0, 0)` is always legal.

Occupancy is **not** part of geometric legality. It is handled by collision resolution (§4.2).

### 3.6 Fixed versus random

- **Fixed for the entire project:** geometry, stations, physics, tools, NPC archetype rules and parameter ranges, and archetype counts.
- **Random per episode** (each from its own RNG stream, §15.3): spawn cells, slot assignment, archetype-to-slot assignment, NPC parameters, mission, collision arbitration, pulse ties, NPC startle draws, and policy sampling.

## 4. Identity, spawning and movement

### 4.1 Reset

1. Choose 30 distinct free cells uniformly, **excluding the 6 station cells and their Chebyshev-1 neighborhoods**, so that no dot starts on or next to a station.
2. Assign the Hider a uniform random slot index in 0…29. Assign the 29 NPCs to the remaining slots, with archetypes assigned to slots by a uniform shuffle of the fixed archetype multiset (§6.1).
3. Slots persist within an episode. They are reshuffled for every episode.
4. Every dot has an identical appearance, movement set, update frequency and public metadata.

### 4.2 Simultaneous move resolution (MUST, exact algorithm)

```text
input: positions P[0..29] at start of tick (state S_t), proposals Δ[0..29]
1. for each i: target[i] = P[i] + Δ[i] if geometrically legal else P[i]
2. occupied0 = set(P)                        # start-of-tick occupancy
3. for each i with target[i] != P[i] and target[i] in occupied0:
       target[i] = P[i]                      # no moving into any start-occupied cell (forbids swaps and chains)
4. group movers by target; for each group with >1 member:
       winner = uniform choice using rng_collision (permutation independent of slot or role)
       losers: target = P[i]
5. commit all targets simultaneously
```

Notes:
- Step 3 deliberately forbids "follow-the-leader" chains, where A moves into B's cell while B moves away. This keeps resolution order-free and simple, at the price of slightly stickier crowds. It is documented and kept for v0.2.
- The `rng_collision` draw MUST be consumed in a way that does not depend on which slot is the Hider. For example, sort the group by slot and draw a uniform index. Slots are random per episode, so this is role-neutral.

## 5. Action spaces

### 5.1 Movement actions (Hider and NPCs)

`Discrete(9)`:

| ID | Action | Δ(x, y) |
|---:|---|---|
| 0 | Stay | (0, 0) |
| 1 | N | (0, −1) |
| 2 | NE | (1, −1) |
| 3 | E | (1, 0) |
| 4 | SE | (1, 1) |
| 5 | S | (0, 1) |
| 6 | SW | (−1, 1) |
| 7 | W | (−1, 0) |
| 8 | NW | (−1, −1) |

The Hider mask has shape (9,) and is computed from **public geometry and its own position only**, never from occupancy or NPC state. Stay is always legal.

### 5.2 Detector actions

The environment API is `Discrete(67)`:

| ID range | Meaning |
|---|---|
| 0 | Observe (no intervention) |
| 1…30 | Accuse slot `id − 1` |
| 31…66 | Pulse at center index `id − 31` |

The mask has shape (67,):
- Observe is always legal.
- Accuse slot k is legal if and only if guesses remain, slot k is not cleared, and the episode is not terminal.
- A pulse is legal if and only if charges remain and `t ≥ next_allowed_pulse_tick`.

Only one Detector action per tick, so accusing and pulsing in the same tick is impossible. The *policy* MAY factorize this space internally (§11.3), but the environment always receives one integer.

**Invalid actions:**
- Development mode: raise `InvalidActionError` (with slot, tick and mask).
- `robust_eval` mode: map to Observe, increment an `invalid_action_count` metric, and log it.
- The training path MUST NOT silently rewrite actions.

## 6. Scripted crowd (NPCs)

### 6.1 Archetypes and counts

| Archetype | Count (default) | Share | Behavior summary |
|---|---:|---:|---|
| Wanderer | 14 | 48% | Persistent random walk with pauses |
| Station visitor | 9 | 31% | Travels to a station, dwells, then picks another |
| Follower | 6 | 21% | Shadows a nearby dot at a distance |

- Default `archetype_sampling: fixed_counts` assigns the multiset of 29 archetypes to NPC slots by uniform shuffle.
- Ablation `archetype_sampling: binomial` samples each NPC independently with probabilities 0.50 / 0.30 / 0.20, as in v0.1.

### 6.2 Per-NPC private parameters (sampled at reset)

| Parameter | Distribution | Applies to |
|---|---|---|
| `pause_p` | U[0.08, 0.25] | all |
| `heading0` | uniform over the 8 move directions | all |
| `persist_p` | 0.70 (fixed) | wanderer, and fallback behaviors |
| `nav_p` | 0.80 (fixed) | visitor |
| `dwell` | U{2…6} ticks, redrawn at every arrival | visitor |
| `follow_p` | 0.75 (fixed) | follower |
| `follow_period` | 8 ticks, with phase offset U{0…7} | follower |
| `startle_len` | U{1…4} ticks, redrawn per pulse | all (§8.4) |

The phase offset for followers avoids a synchronized "everyone re-targets at t ≡ 0 mod 8" pattern. That pattern would be a public artifact the Hider could not match unless it knew the phase.

### 6.3 Per-tick NPC decision (exact order)

All decisions read only `S_t`, which includes the public pulse event from tick t−1, and the NPC's own private state.

```text
for each NPC n (order irrelevant; each uses its own rng_npc[n]):
  if n.startle_remaining > 0:                      # §8.4
      n.startle_remaining -= 1
      propose flee_move(center) with prob 0.5 else Stay
      continue
  if n.archetype == visitor and n.at_station and n.dwell_left > 0:
      n.dwell_left -= 1 ; propose Stay ; continue
  if rng < n.pause_p: propose Stay ; continue       # pause draw happens first
  switch archetype:
    wanderer:  WANDER(n)
    visitor:   if n.dwell_left == 0 and n.at_station: n.target = uniform(other 5 stations)
               with prob nav_p: legal move minimizing d_path to target (ties uniform)
               else: uniform legal move (excluding Stay)
    follower:  if (t + n.phase) % 8 == 0: n.leader = nearest other dot by d_euc with d_euc ≤ 5 (ties uniform), else none
               if leader is none: WANDER(n)
               elif with prob follow_p:
                    if d_cheb(n, leader) > 2: legal move minimizing d_euc to leader (ties uniform)
                    else: Stay or uniform legal move with equal probability
               else: WANDER(n)

WANDER(n): with prob persist_p try heading; else heading' = uniform direction
           if the chosen direction is geometrically illegal: Stay or uniform legal move, 50/50
after commit: if displacement != 0: heading = displacement ; else keep heading
visitor arrival: if committed position == target station: at_station = true, dwell_left = U{2..6}
```

### 6.4 Notes on NPC realism

- NPCs naturally visit stations and produce ordered station tours, so no single visit is evidence.
- All archetype attributes and private parameters MUST stay hidden from both policies.
- These parameters are *design defaults, not empirically validated crowd models*. They live in config and stay frozen in the benchmark config.

## 7. Hider role

### 7.1 Mission

At reset, sample an **ordered sequence of 3 distinct stations from 6** uniformly (6·5·4 = 120 possibilities). The Hider knows the sequence. The Detector knows the rule but not the sequence or the progress.

**Crediting rule.** Let `m_k` be the next required station. Keep a counter `dwell_ctr`:
- At the end of each tick, if the Hider's committed position equals `m_k`, then `dwell_ctr += 1`; otherwise `dwell_ctr = 0`.
- When `dwell_ctr == 3`, stage k is credited, `k += 1` and `dwell_ctr = 0`.
- At most one stage advances per tick. Occupying a non-required station does nothing and resets the counter.
- No public signal is emitted for progress.

**Why 3 ticks.** It roughly matches the visitor dwell distribution U{2…6}, so dwelling is natural. It means passing through a station does not count, so only deliberate visits do. And it gives pulses a target, since a forced move during the dwell resets the counter.

### 7.2 Extraction

When the third stage is credited at the end of tick `t_c`, the Hider enters **extraction**:
- If the Hider is not correctly accused during ticks `t_c+1 … t_c+15`, the episode terminates at the end of tick `t_c + 15` with outcome `EXTRACTED`.
- If `t_c + 15 > 179`, extraction cannot finish before the deadline, and the episode ends at the deadline as `DEADLINE_MISSION_FAILED` (progress = 3, not extracted). So, in effect, the mission must be complete by tick 164.
- During extraction the Hider moves freely. No public signal is emitted until termination.

### 7.3 Strategic tension (designer intent)

| Hider pressure | Pulls toward | Detector counter |
|---|---|---|
| Finish fast (extraction must start by t = 164) | Straight goal-directed paths | Straightness and goal-directedness features |
| Hide in the crowd | Visitor-like tours with detours | Station choice deviating from uniform, mission-consistent subsequences |
| Survive pulses | Natural startle mimicry | Post-pulse "return to the abandoned station" behavior |
| Station contention | Waiting near occupied stations | Unusual loitering next to stations |

## 8. Detector role

### 8.1 Observe or track
Passive and free. The Detector sees public positions, the trajectory history and summaries (§10.2), stations, obstacles and the public event log.

### 8.2 Accuse
- Name one slot. If it is correct, the episode terminates immediately as `DETECTED`, before any movement this tick.
- If it is wrong, one guess is spent and the slot is publicly cleared (it cannot be accused again).
- There are 3 guesses. Once they are exhausted the episode continues: the Hider still has to complete the mission and extract.

### 8.3 Pulse resource rules
- 3 charges per episode.
- Cooldown: a pulse at tick t sets `next_allowed_pulse_tick = t + 8`.

### 8.4 Pulse mechanics

**Centers.** The arena is tiled into 6×6 tiles of 4×3 cells. Center index `j = 6r + c` (row-major) maps to `(4c + 1, 3r + 1)` for c, r ∈ 0…5. A center may fall inside an obstacle (only (13, 7) does). This is allowed: the center is a geometric point.

**Affected set.** Every dot with `d_cheb(dot, center) ≤ 3`, measured from `S_t` positions.

**Forced flee at tick t (all affected dots, Hider included).** The proposal is overridden by the geometrically legal neighbor (Stay included) that **maximizes `d_euc` from the center**. Ties are broken by `rng_pulse` with the same role-neutral rule for every dot. If no move increases the distance, the dot stays. Collisions then resolve normally (§4.2).

**Startle response, from tick t+1 on (NPCs only, private).** Each affected NPC draws `startle_len ∈ U{1…4}`. During those ticks it plays the flee move from the pulse center with probability 0.5, otherwise it stays (§6.3). When the startle ends:
- A visitor whose target is within `d_cheb ≤ 4` of the center re-draws its target from the other 5 stations with probability 0.5, and is no longer dwelling.
- A follower drops its leader and re-targets on its next period tick.

**Hider after the pulse.** It is free from tick t+1 and sees the pulse in its tick-t+1 observation. If it was dwelling and got displaced, its dwell counter is already 0.

**Information timing.** Both roles observe `(center, tick)` from t+1 on. The Hider cannot see the Detector's same-tick action.

**Design rationale.** The forced move is identical for everyone, so it creates no artifact. What carries information is the *distribution* of post-pulse behavior: NPCs freeze or flee briefly and half the visitors abandon their goal, while a Hider in mid-mission has an incentive to go straight back. The Hider must therefore pay a mission cost (by mimicking the startle) or a stealth cost (by not mimicking it).

## 9. State transition and outcomes

### 9.1 Tick order (t = 0…179, MUST)

```text
1. Build obs_H, obs_D from committed state S_t (same snapshot).
2. Sample a_H, a_D independently; generate NPC proposals from S_t.
3. Accusation: if a_D accuses the Hider → terminal DETECTED (no movement this tick). Else if accuse: spend guess, clear slot, log public event.
4. Pulse: if a_D pulses → consume charge, set next_allowed = t+8, override affected proposals, log event (visible at t+1).
5. Resolve and commit movement (§4.2).
6. Update histories, public summaries, NPC states (startle, dwell, heading), Hider dwell_ctr / progress / extraction timer.
7. If extraction timer reached 15 → terminal EXTRACTED.
8. Else if t == 179 → terminal DEADLINE (MISSION_FAILED, sub-labelled by progress 0/1/2/3).
9. Else t ← t+1.
```

There is no extra tick after termination. Timers are absolute integer ticks, with no decrement-order ambiguity.

### 9.2 Terminal payoffs (default, zero-sum)

| Outcome | Hider | Detector |
|---|---:|---:|
| `DETECTED` (correct accusation, any tick, including during extraction) | −1.0 | +1.0 |
| `EXTRACTED` (mission complete + 15 ticks survived) | +1.0 | −1.0 |
| `DEADLINE_MISSION_FAILED` (progress 0, 1, 2, or 3 without extraction) | −0.5 | +0.5 |

- All nonterminal rewards are 0. Wrong accusations have no reward penalty beyond losing the guess.
- **Incentive check for the Hider** (as in v0.1): attempting the mission is worthwhile when its detection probability p satisfies `(1−p)·1 + p·(−1) > −0.5`, which holds if and only if p < 0.75. A passive Hider gets ≤ −0.5, so passivity is never a winning strategy.
- **Incentive check for the Detector:** with extraction, waiting is no longer free, because an extraction ends the game at −1. Report `DETECTED` and `MISSION_FAILED` separately.
- The horizon is a game terminal, not a truncation. If an external cutoff is used, mark it `truncated=True` and bootstrap the value (§13.2).

### 9.3 Optional shaping (experiment only, never in the benchmark)

`Φ_H(s) = κ · (completed_stages + dwell_ctr/3 · 𝟙[k<3]) / 3` for nonterminal s, and 0 at terminal states. `Φ_D = −Φ_H`, `F = γΦ(s') − Φ(s)`, with the same γ as PPO. Shaped and true returns MUST be logged separately, and only true payoffs may appear in reports.

---

# PART C: LEARNING SYSTEM (NORMATIVE)

## 10. Observations and information boundaries

### 10.1 API

PettingZoo-style `ParallelEnv` with agents `"hider"` and `"detector"`. The observation space for each agent:

```python
Dict({
  "observation": Dict({...role-specific float32 arrays...}),
  "action_mask": MultiBinary(9 or 67)   # bool
})
```

`infos[agent]` carries only public, non-leaking data during the episode. Terminal infos MAY carry the outcome and the revelation. No actor may hold a reference to the environment object.

### 10.2 Public observation (both roles, float32, normalized)

| Key | Shape | Content |
|---|---|---|
| `hist_fine` | (30, 16, 3) | Last 16 ticks including the current one: x/23, y/17, valid. Left-padded with zeros and valid = 0 |
| `hist_coarse` | (30, 16, 3) | Positions at ticks t−16−4i for i = 0…15 (covers t−16 … t−76), same encoding, zero-padded |
| `slot_summary` | (30, 24) | Per-slot public summary (below) |
| `cleared` | (30,) | 1 if publicly cleared |
| `last_wrong_accuse` | (30,) | One-hot of the wrong accusation made on the previous tick, else zeros |
| `static_map` | (7, 18, 24) | Channels: walls, then stations A to F |
| `scalars` | (9,) | time left / 180; guesses / 3; charges / 3; cooldown left / 8; last pulse valid; last pulse x/23; last pulse y/17; pulse age / 180 (0 if none); pulses used / 3 |

**`slot_summary` features**, all deterministic functions of the public position history since t = 0 and the public pulse log:

| # | Feature | Normalization |
|---|---|---|
| 0–5 | Visit count per station (a "visit" = ≥2 consecutive end-of-tick occupancies) | /8, clipped at 1 |
| 6–11 | Last visited station, one-hot (zeros if none) | — |
| 12 | Ticks since the last visit ended | /180 |
| 13 | Length of the last visit (ticks) | /8, clipped |
| 14 | Second-to-last visited station index (−1 → 0, else (idx+1)/6) | — |
| 15 | Third-to-last visited station index (same encoding) | — |
| 16 | Cumulative path length | /180 |
| 17 | Stop fraction since t = 0 | — |
| 18 | Direction-change fraction since t = 0 (over moving ticks) | — |
| 19 | Straightness over the last 16 ticks: net displacement / path length (0 if path length = 0) | — |
| 20 | In the affected area of the most recent pulse (at its tick) | {0, 1} |
| 21 | `d_euc` to the most recent pulse center at its tick | /30 |
| 22 | `d_euc` to the most recent pulse center now | /30 |
| 23 | Was at a station at the most recent pulse tick, and is at that same station now | {0, 1} |

Rationale: these are standard trajectory statistics that a human Detector would also eyeball. They are computed *only* from public positions, so the "derive from public data" principle of v0.1 holds. The visit threshold (≥2) is deliberately different from the mission credit (3), so the feature does not encode the mission rule exactly.

**MUST:** `observations.py` exposes `rebuild_public_obs(replay_positions, pulse_log, t)`, and a test checks bit-exact equality with the live observation on recorded episodes.

### 10.3 Hider private observation (appended)

| Key | Shape | Content |
|---|---|---|
| `own_slot` | (30,) | One-hot |
| `mission` | (3, 6) | Ordered station one-hot rows |
| `progress` | (4,) | One-hot over 0, 1, 2, 3 completed |
| `dwell_ctr` | (1,) | /3 |
| `extract_left` | (1,) | Remaining extraction ticks / 15 (0 if not extracting) |

### 10.4 Forbidden Detector inputs (each one has a test)

The true Hider slot; the mission or its progress; dwell or extraction state; NPC archetypes, parameters, startle state or RNG state; any policy's logits; future events; any role-specific metadata; debug features; the termination reason before termination; any public "mission complete" indicator.

**Regression test (MUST):** for identical public histories, randomizing every private field (Hider slot labeling of the private state, mission, progress, NPC private parameters) yields a bit-identical Detector observation and mask.

### 10.5 Critics

The default critics are decentralized and use role-permitted inputs only. A centralized privileged critic MAY be studied as a separate, labeled experiment. Its inputs MUST NOT reach any actor, the human UI or the replay before termination.

## 11. Neural policy design

### 11.1 Shared building blocks (code shared, parameters not)

1. **Entity encoder** (applied per slot, with weights shared across slots):
   `concat(flatten(hist_fine[i]) 48, flatten(hist_coarse[i]) 48, slot_summary[i] 24, cleared[i], last_wrong_accuse[i])` = 122 → MLP 128 → 128 (ReLU, LayerNorm).
2. **Context encoder:** `static_map` → 2× Conv(3×3, 16) + global average pool → 16; `scalars` → MLP 32. Concatenate to get 48.
3. **Set pooling:** mean and max over the 30 entity embeddings, giving 256, plus context 48, giving a 304-dim global vector `g`.
4. The architecture MUST be permutation-equivariant over slots. A test permutes slots and checks that the accusation logits permute the same way.

### 11.2 Hider actor and critic

`h = concat(e_own (128), g (304), MLP(mission ⊕ progress ⊕ dwell_ctr ⊕ extract_left) → 32)` → MLP 256 → 9 logits, plus a separate value MLP → 1.

### 11.3 Detector actor and critic (factorized)

- Type head: `g → 3 logits` (observe / accuse / pulse).
- Accuse head: per-entity score `MLP(e_i ⊕ g) → 1` gives 30 logits.
- Pulse head: `g → 36 logits`.
- **Joint log-probability** for env action a: `log π(type(a)) + log π(target(a) | type(a))`. Observe has no target.
- **Masking:** the type logit for accuse is masked if every accuse target is masked, and likewise for pulse. Target logits are masked with the env mask. Masks are stored and reused bit-identically in the PPO recompute.
- **Initialization (MUST):** type-head bias set to `log([0.98, 0.01, 0.01])` and target heads zero-initialized. At init the expected number of accusation attempts per episode is about 1.8, versus all 3 guesses spent by tick ≈3 in v0.1.
- **Entropy:** computed on the factorized distribution, i.e. H(type) + Σ p(type)·H(target | type), with separate coefficients for type and target (§13.3).
- Value head: `g → MLP 256 → 1`.

### 11.4 Notes

- No recurrence in v0.2. A GRU variant is the first architecture ablation (v0.3), compared against this baseline.
- No pixels. Rendering is for display only.
- CPU suffices for tests and smoke runs. A GPU is optional for large batches.

## 12. Calibration gates (MUST pass before training is reported)

These gates turn "the game is well designed" into checkable claims. Each gate runs on the validation seeds 10000–10999 (1,000 episodes) unless noted, and reports Wilson 95% CIs.

| Gate | What it checks | Matchup | Pass criterion | If it fails |
|---|---|---|---|---|
| **G1: leakage / indistinguishability** | A Hider that runs exact NPC code (random archetype, mission-blind) is indistinguishable from NPCs | NPC-clone Hider; stealth probe (§14.4) trained on 5,000 episodes and tested on 1,000 | Probe AUROC 95% CI contains 0.5 and is within [0.45, 0.55] | Treat as a leak bug: check spawn, slot, collision and RNG-consumption order |
| **G2: no free ride** | Mission success does not come for free from crowd behavior | Visitor-clone Hider vs passive Detector | EXTRACTED rate ≤ 0.20 (single-agent sim estimate ≈0.11) | Raise dwell, add stations, or shorten the horizon. Re-run G2 and G3 |
| **G3: feasibility** | The mission is achievable | Greedy Hider vs passive Detector | EXTRACTED rate ≥ 0.90 | Lengthen the horizon or reduce extraction |
| **G4: chance reference** | Accusation mechanics are correct | Any Hider vs random Detector (3 guesses at uniform random ticks before t = 160) | Identification rate CI contains 0.10 | Accusation or termination bug |
| **G5: non-trivial detectability** | The mission creates a detectable signature | Greedy Hider vs heuristic Detector, compared with NPC-clone Hider vs heuristic Detector | Identification(greedy) − identification(clone) > 0 with p < 0.01 (two-proportion test) | The Detector heuristic or summary features are too weak. Inspect them before RL |

The gate results go into `runs/<run>/gates.json` and the README. **The benchmark config is frozen only after G1 to G5 pass.**

## 13. Concurrent adversarial training (IPPO plus league)

### 13.1 Algorithm

Independent PPO: two separately parameterized, masked, actor-critic policies trained in the same episodes from their own role transitions. They have no shared reward and no shared parameters.

### 13.2 Iteration k

1. Freeze the snapshots `H_k`, `D_k` (live weights copied; `requires_grad=False` on the copies).
2. Collect `N_env × L` env ticks with a synchronous vector env. At each **episode reset**, sample a matchup (§13.4) and keep it fixed until that episode ends.
3. Store per role: obs, mask, action, old log-prob, value, reward, `terminated`, `truncated`, `matchup_id`, `is_learning_role`.
4. At a rollout boundary in the middle of an episode, bootstrap with `V(s_next)` computed **before** any auto-reset obs is substituted. Termination → bootstrap 0. Truncation → bootstrap `V(s_terminal_obs)`.
5. GAE(γ, λ) per role over that role's learning transitions only. Advantages are normalized per role.
6. PPO update per role: clipped surrogate, value loss (optionally clipped), factorized entropy, global gradient clipping. **Transitions where the role was a frozen opponent are excluded.**
7. Log the metrics (§14.2). Evaluate every `eval_every_ticks`.
8. If the snapshot cadence is reached, push copies to the pools. New snapshots become sampleable from iteration k+1.

### 13.3 Hyperparameters (starting values, not tuned)

| Hyperparameter | Default | Note |
|---|---:|---|
| Parallel envs `N_env` | 32 | |
| Rollout length `L` | 256 ticks | 8,192 env ticks per iteration |
| γ | 0.995 | Effective horizon ≈200 ≥ T |
| GAE λ | 0.95 | |
| Clip ε | 0.2 | |
| Epochs | 4 | |
| Minibatch | 512 transitions | ≈16 minibatches per role per epoch |
| LR (H / D) | 3e-4 / 3e-4, linear decay to 0.1× | |
| Entropy, Hider | 0.01 | |
| Entropy, Detector type / target | 0.003 / 0.01 | Low type entropy protects the observe bias |
| Value coefficient | 0.5 | |
| Max gradient norm | 0.5 | |
| Target KL (early stop) | 0.02 | Stop the epoch loop if exceeded |
| Optimizer | Adam, eps 1e-5 | |

### 13.4 Matchups and league

| Mode | Matchup distribution per episode |
|---|---|
| `pure` | 100% `H_k` vs `D_k` (both learn) |
| `league` (default) | 60% `H_k` vs `D_k` (both learn); 20% `H_k` vs `D_pool` (Hider learns); 20% `H_pool` vs `D_k` (Detector learns) |
| `league+baselines` (warm-start track) | As league, but 10 of the 20 points of frozen opponents come from the baseline set (§13.6) |

- Fallback: an empty pool reverts to current vs current.
- **Snapshot cadence:** every 80,000 env ticks (≈10 iterations at the defaults), so a 1M-tick run yields about 12 snapshots per role.
- **Pool size:** 20 per role. Retention: always keep the first snapshot, keep the 5 most recent, and fill the remaining 14 slots with snapshots spaced as evenly in time as possible (evict the snapshot whose removal leaves the most uniform spacing).
- **Opponent sampling:** uniform over the pool (default). Prioritized fictitious self-play (PFSP, weight ∝ (1−winrate)²) MAY be used as a labeled variant.
- Opponent-sampling RNG is seeded. Pool models are immutable during collection, which a test enforces by hashing their weights before and after.

### 13.5 Initialization tracks

| Track | Description | Claim allowed |
|---|---|---|
| **T0: from scratch** | Both policies random-init (with the Detector observe bias) | "Self-play from scratch" |
| **T1: warm start** (recommended first) | Hider: BC on 200k ticks of `mixed` and `biased_visitor(β∈{0.3,0.6,1.0})` trajectories, then PPO vs the {passive, random, heuristic} Detectors for ≤500k ticks. Detector: PPO vs {greedy, mixed, biased_visitor} Hiders for ≤500k ticks. Then concurrent league from both checkpoints | "League training from heuristic warm starts", never "pure self-play" |

Reward shaping (§9.3) is a separate labeled ablation in either track and is never in the benchmark.

### 13.6 Baseline controllers (same interface, allowed inputs only)

| Name | Role | Behavior |
|---|---|---|
| `random` | H | Uniform over legal moves |
| `npc_clone` | H | Runs the exact NPC code with a randomly drawn archetype and parameters; mission-blind (gate G1) |
| `visitor_clone` | H | NPC visitor code, mission-blind (gate G2) |
| `greedy` | H | Shortest path to the next required station, dwells 3, then wanders during extraction (gate G3) |
| `mixed` | H | Wanders with pause draws; every U{10…25} ticks moves toward the next station for U{4…10} ticks |
| `biased_visitor(β)` | H | Visitor code, but at each target choice picks the next required station with probability β + (1−β)/5, otherwise uniform over the other stations. Uses the startle-like reaction to pulses. β = 0 ≈ visitor clone, β = 1 ≈ greedy-with-dwell |
| `passive` | D | Always observe |
| `random` | D | 3 distinct uniformly random accusations at ticks drawn uniformly from 0…159 (sorted), no pulses (gate G4) |
| `heuristic` | D | Per-slot score = w·features (straightness, low stop fraction, distinct-station visits, low direction changes, post-pulse returns to a station). Accuse the argmax when z-score > τ or when t ≥ 150. Pulse the tile containing the top-2 candidates when t ≥ 20 and charges remain. Weights and τ in config |

## 14. Metrics and evaluation protocol

### 14.1 Seeds and splits

| Split | Seeds | Use |
|---|---|---|
| Training | ≥5 run seeds (default 11, 22, 33, 44, 55) | Each run = full training pipeline |
| Validation | 10000–10999 | Gates, checkpoint selection, ablations |
| Final test | 20000–21999 | Touched only for the final report |

Paired evaluation: every compared policy uses the same episode seeds. Record the config hash, code commit, checkpoint IDs, matchup IDs, per-episode seeds and actual ticks.

**Modes:** `stochastic` (sample, seeded) and `deterministic` (argmax). Every result is labeled with its mode. Weights are frozen during evaluation, with no shaping.

### 14.2 Training diagnostics (per role, per iteration)

Policy loss, value loss, explained variance, entropy (type and target for D), approximate KL, clip fraction, gradient norm, learning rate, transitions used, episodes completed, matchup mix, throughput (env ticks/s), and wall time.

### 14.3 Exploitability proxy: best response (BR)

For each final policy `X*` (and every 25% checkpoint):
1. Freeze `X*`.
2. Train a fresh opponent from the T1 warm start of the opposing role for `B_BR = 1M` env ticks against `X*` only (PPO, same hyperparameters).
3. Evaluate BR vs `X*` on 1,000 validation episodes.
4. **BR gain** = BR payoff − payoff of the current co-trained opponent vs `X*`.

Report the sum of the two BR gains as a NashConv proxy. **Lower is more robust.** This is the main evidence for RQ3.

### 14.4 Stealth probe (Detector-independent)

- For each terminal episode, compute the `slot_summary` plus 8 extra statistics for every slot: mean speed, the speed histogram (3 bins), mean dwell length, total station visits, the entropy of station choice, and mean post-pulse displacement.
- Train a gradient-boosted classifier (or logistic regression) to predict "is Hider" on 5,000 episodes (150k slots, 1:29 imbalance) and test on 1,000 held-out episodes.
- **Stealth AUROC:** 0.5 = indistinguishable. Report it with a bootstrap CI over episodes.
- Also report per-feature two-sample KS statistics, Hider versus pooled NPCs, as distributions rather than means (this replaces the vague "movement correlation" of v0.1).

### 14.5 Baseline frontier (RQ1)

Evaluate `biased_visitor(β)` for β ∈ {0, 0.1, …, 1.0} vs the passive Detector (success rate) and with the stealth probe (AUROC). Plot success against 1 − AUROC. A learned Hider **dominates** the frontier if its point lies above the linear interpolation of the frontier, beyond the CIs.

### 14.6 Statistics

- Per matchup: Wilson 95% CI for proportions; episode-bootstrap (10k resamples) for mean payoffs and conditional times.
- Across training seeds: IQM and median with stratified bootstrap CIs (as in the `rliable` method). Show per-seed points.
- For comparisons: paired-episode tests; Holm correction when testing several hypotheses.

### 14.7 Required report contents

| Group | Metrics |
|---|---|
| Outcomes | P(EXTRACTED), P(DETECTED), P(MISSION_FAILED) by progress 0/1/2/3, mean payoff per role |
| Timing | Detection tick (conditional), completion tick and extraction tick (conditional), detection tick relative to `t_c` |
| Resources | Guesses used, precision of accusations (correct / total), pulses used, pulse timing histogram, P(Hider in pulse area) |
| Stealth | Stealth AUROC, per-feature KS, frontier plot |
| Robustness | BR gains, cross-play matrices (Hider win, detection, mission failure) over saved checkpoints |
| Ablations | Pulses masked (RQ2), pure vs league (RQ3), fixed vs binomial archetypes |
| Compute | Device, CPU/GPU model, env ticks, wall time, ticks/s |

A latest-vs-latest win rate near 50% alone is **not** evidence of learning.

---

# PART D: ENGINEERING (NORMATIVE)

## 15. Implementation requirements

### 15.1 Performance targets (goals, to be measured, not claimed)

- Single-env step on CPU: aim for under 1 ms of simulation time excluding the observation build. Precompute the 6 station distance maps, the legal-move table per cell (404 × 9), and the pulse affected-cell sets (36).
- Vectorized observation builder (NumPy). Measure and report actual ticks/s.

### 15.2 Determinism

- Same seed + same config + same code ⇒ bit-identical episodes (positions, events, outcomes), with deterministic PyTorch flags in tests.
- Do not iterate over Python `set`s in simulation logic. Use sorted orders.

### 15.3 RNG streams (`numpy.random.Generator`, spawned via `SeedSequence`)

`rng_spawn`, `rng_slots`, `rng_archetype`, `rng_npc[29]` (one per NPC, so NPC randomness does not shift when another NPC's branch consumes draws), `rng_mission`, `rng_collision`, `rng_pulse`, `rng_policy_H`, `rng_policy_D`, `rng_matchup`.

Consumption order MUST NOT depend on the Hider's slot (gate G1 checks this indirectly).

### 15.4 Checkpoints

- Contents: both models and both optimizers, iteration, tick counters, pool references, every RNG state, the config, code version and library versions.
- Use `safetensors` for weights. Treat external checkpoints as untrusted: `torch.load(weights_only=True)` or safetensors only.
- Long runs stop cleanly on SIGINT/SIGTERM and write a resumable checkpoint.

## 16. Repository structure

```text
anomaly/
  README.md
  pyproject.toml
  configs/
    default.yaml        # benchmark rules (frozen after gates)
    smoke.yaml          # tiny budgets for CI
    league.yaml
    warmstart.yaml
    ablations/
      no_pulse.yaml
      binomial_archetypes.yaml
      v01_rules.yaml    # reproduces v0.1 rules for comparison
  src/anomaly/
    env/
      geometry.py       # grid, obstacles, stations, legality tables, distance maps
      world.py          # state, reset, transition, collision
      npc.py            # archetypes, startle
      mission.py        # dwell crediting, extraction
      observations.py   # public/private builders, summaries, rebuild_public_obs
      game.py           # ParallelEnv
      rng.py
    agents/
      baselines.py
      models.py
      distributions.py  # factorized masked categorical
      ppo.py
      league.py
      bc.py             # behavior cloning warm start
    training/
      rollout.py
      train.py
      checkpoints.py
    evaluation/
      evaluate.py
      gates.py
      crossplay.py
      best_response.py
      probe.py
      frontier.py
      stats.py
    replay/
      schema.py
      recorder.py
      viewer.py
    cli.py
  tests/
  runs/                 # gitignored
```

### 16.1 `configs/default.yaml` (excerpt, authoritative values)

```yaml
version: 0.2
world:
  width: 24
  height: 18
  horizon: 180
  obstacles: [[7,8,3,8], [15,16,9,14], [10,13,7,7]]   # x0,x1,y0,y1 inclusive
  stations: {A: [3,3], B: [20,4], C: [12,14], D: [3,15], E: [21,15], F: [12,2]}
  spawn_exclusion_cheb: 1
mission:
  length: 3
  dwell_required: 3
  extraction_ticks: 15
npc:
  archetype_sampling: fixed_counts
  counts: {wanderer: 14, visitor: 9, follower: 6}
  pause_p: [0.08, 0.25]
  persist_p: 0.70
  nav_p: 0.80
  dwell: [2, 6]
  follow_p: 0.75
  follow_period: 8
  follow_radius_euc: 5
  follow_keep_cheb: 2
  startle_len: [1, 4]
  startle_flee_p: 0.5
  startle_retarget_p: 0.5
  startle_retarget_radius_cheb: 4
detector:
  guesses: 3
  pulse_charges: 3
  pulse_cooldown: 8
  pulse_radius_cheb: 3
  pulse_grid: [6, 6]
rewards:
  detected: [-1.0, 1.0]
  extracted: [1.0, -1.0]
  mission_failed: [-0.5, 0.5]
  shaping: {enabled: false, kappa: 0.0}
```

### 16.2 CLI (exact commands)

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m anomaly.cli gates    --config configs/default.yaml --episodes 1000 --seed 10000
python -m anomaly.cli smoke    --config configs/smoke.yaml
python -m anomaly.cli train    --config configs/default.yaml --steps 20000 --seed 11
python -m anomaly.cli train    --config configs/league.yaml  --steps 1000000 --seed 11 --device cpu
python -m anomaly.cli warmstart --config configs/warmstart.yaml --seed 11
python -m anomaly.cli evaluate --hider greedy --detector random --episodes 1000 --seed 10000
python -m anomaly.cli evaluate --hider PATH_H --detector PATH_D --episodes 1000 --seed 10000 --mode stochastic
python -m anomaly.cli crossplay --checkpoints runs/RUN/checkpoints --episodes 200 --seed 10000
python -m anomaly.cli best-response --target PATH_H --role detector --steps 1000000 --seed 11
python -m anomaly.cli probe    --hider PATH_H --episodes 6000 --seed 10000
python -m anomaly.cli frontier --episodes 1000 --seed 10000
python -m anomaly.cli replay   --file runs/RUN/replays/episode.json
```

All training step counts are **operator-chosen budgets**, not convergence estimates. The coding agent MUST NOT launch runs above the smoke budget without the operator choosing the budget.

## 17. Replay and human-facing prototype

### 17.1 Replay schema v2 (JSON)

```json
{
  "schema_version": 2,
  "config_hash": "sha256:…",
  "geometry_hash": "sha256:…",
  "episode_seed": 10042,
  "checkpoints": {"hider": "…", "detector": "…"},
  "initial_public": {"positions": [[x,y], "…30"]},
  "ticks": [{"t": 0, "positions": ["…"], "events": [{"type": "pulse", "center": 14}, {"type": "accuse_wrong", "slot": 7}]}],
  "terminal": {"tick": 131, "outcome": "EXTRACTED", "payoff": {"hider": 1.0, "detector": -1.0}},
  "revelation": {"hider_slot": 12, "mission": ["E","A","F"], "credit_ticks": [40, 77, 116], "npc_archetypes": ["…"]}
}
```

`revelation` is written **only after termination**. It MUST never be loaded by an observation builder or sent to a live client before the terminal tick.

### 17.2 Viewer (pygame or local HTML Canvas export)

- **During play or blind replay:** arena, obstacles, stations, 30 identical dots, timer, guesses, charges, cooldown, pulse ring animation, and the cleared marker on wrongly accused dots. Click a dot to show its public trail (the last 76 ticks) and its public summary. Accuse button. Pulse tile selector.
- **After termination:** highlight the Hider, its full path, mission order with credit ticks, the dwell and extraction timeline, accusation and pulse events, and the terminal reason. Step, pause and seek from recorded states, never by re-running policies. Show actual actions and probabilities only, never invented "explanations".

### 17.3 Human play (phase 6)

A human controller implements the same `act(obs, mask) → int` interface. The simulator does not change. Local server or desktop UI only.

## 18. Required tests

**World and rules**
1. Same seed ⇒ identical spawns, slots, archetypes, NPC parameters, mission and full trajectories. Different seeds ⇒ these differ. No overlapping spawns, and no spawn within Chebyshev 1 of a station.
2. Geometry: 404 free cells, connected; stations walkable; pulse center (13, 7) is in an obstacle and still handled.
3. Movement: boundaries, obstacles, diagonal corner-cutting cases, moves into start-occupied cells, swaps rejected, contested destinations arbitrated uniformly. A chi-square test over 10k trials shows no slot or role bias.
4. Pulse: affected set by Chebyshev, flee by Euclidean, deterministic apart from ties; tie arbitration is role-neutral; the forced move applies one tick only; the startle applies only to NPCs and lasts 1 to 4 ticks; retarget probability ≈0.5 (statistical test).
5. Accusations: correct ⇒ terminal with no movement; wrong ⇒ guess spent, cleared, event logged; exhausted ⇒ accuse masked and the episode continues.
6. Pulse resources: charge use; the cooldown boundary (a pulse at t ⇒ legal again at t+8, not t+7).
7. Mission: correct order with dwell 3 credits; dwell 2 does not; passing through does not; a wrong station resets the counter; a pulse during dwell resets it; one stage per tick at most.
8. Extraction: a credit at t_c ⇒ EXTRACTED exactly at t_c+15 if undetected; a correct accusation during extraction ⇒ DETECTED; t_c > 164 ⇒ DEADLINE_MISSION_FAILED with progress 3.
9. Payoffs are exactly opposite for every outcome; nonterminal rewards = 0; no tick after a terminal.

**Observations and boundaries**
10. Shapes and dtypes match the spaces; fine and coarse padding is correct; normalization is in [0, 1].
11. `rebuild_public_obs` from a replay equals the live observation bit-exactly over 50 random episodes.
12. Private-swap invariance for the Detector observation and mask (§10.4).
13. Slot-permutation equivariance of the Detector accusation logits.
14. Masks are never empty; policies never emit a masked action (10k sampled steps).

**Learning**
15. Factorized distribution: log-probs sum to 1 over legal actions (brute-force check); the masked recompute matches the stored log-prob.
16. PPO: finite losses and gradients; both live policies change; frozen and pool policies are bit-identical before and after (hash); frozen-opponent transitions are excluded; terminal bootstrap = 0, truncation bootstrap = V(s').
17. Observe-bias init: at iteration 0, mean accusation attempts per episode < 3 over 100 episodes.
18. Checkpoint resume restores models, optimizers, counters, RNGs and pools; resumed training reproduces the next iteration bit-exactly (in deterministic mode).

**System**
19. The smoke run produces checkpoints, logs, a replay and `gates.json`.
20. Gates G1 to G5 are runnable and their pass/fail is recorded. G4 (≈10%) is part of CI with 2,000 episodes.

## 19. Milestones and acceptance criteria

| Phase | Deliverable | Acceptance criterion |
|---|---|---|
| 1 | Headless simulator, rules v0.2 | Tests 1 to 14 pass; `v01_rules.yaml` reproduces the v0.1 behavior |
| 2 | Baselines + evaluation + gates | All baselines run; G1 to G5 reported; if any fails, adjust **only** the parameters named in §12 and re-run |
| 3 | IPPO (pure) | Tests 15 to 18 pass; a smoke run (≤50k ticks) shows both policies updating and finite losses |
| 4 | League + warm-start track | Pool immutability verified; role metrics separated; snapshot cadence as specified |
| 5 | Evaluation suite | Cross-play, BR, probe and frontier produced on validation seeds; replay viewer with the terminal reveal |
| 6 | Optional human play | Human replaces either role with no simulator changes |

**Final report:** reproducible commands; tests passed and failed; gate results; machine and device; actual ticks and runtime; baseline results; trained results **only if actually run**; known limitations; next experiments.

### 19.1 Non-goals (unchanged in spirit)

No LLM agents, procedural maps, multi-Hider teams, learned NPCs, 3D graphics, online leaderboards or multi-user service. Do not widen the scope until the core game passes the gates and shows learning against the baselines.

---

# PART E: APPENDICES (INFORMATIVE)

## Appendix A. Quick simulation behind F1, F2 and F4

A minimal single-agent simulation (one NPC of the given archetype, no crowd and no collisions, 3,000 episodes, seed 0) on the exact v0.1 geometry:

| Quantity | Result | Interpretation |
|---|---:|---|
| Free-cell graph | 404 cells, connected | Geometry valid |
| Pulse centers inside obstacles | (13, 7) only | F12 |
| v0.1: mission-blind visitor clone completes the 3-station ordered mission | **72.4%** | F1: the mission is nearly free |
| v0.2: visitor clone completes an ordered 3-of-6 mission with dwell 3 by t ≤ 164 | **11.1%** | Free ride mostly removed; mission now forces deviation |
| v0.1: uniform-init Detector, mean tick at which all 3 guesses are spent | **3.0** | F4: degenerate early training |

Caveats: crowd collisions and station contention are absent from this simulation. They will *lower* the free-ride rate somewhat, so gate G2 must re-measure it in the full simulator. These numbers support design decisions and are not benchmark results.

## Appendix B. Station shortest-path distances `d_path` (moves)

|   | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| A | 0 | 17 | 12 | 12 | 21 | 9 |
| B | 17 | 0 | 12 | 17 | 11 | 8 |
| C | 12 | 12 | 0 | 9 | 9 | 12 |
| D | 12 | 17 | 9 | 0 | 18 | 13 |
| E | 21 | 11 | 9 | 18 | 0 | 13 |
| F | 9 | 8 | 12 | 13 | 13 | 0 |

Worst-case mission (for example A→E→D: 21 + 18 = 39 moves) plus spawn travel (≈10 to 20) plus dwell 9 gives roughly 60 to 70 ticks for a greedy Hider. That is well under the 164-tick extraction cutoff, so there is slack for stealth behavior.

## Appendix C. Information-theoretic intuition (why the game is interesting)

Let `P_NPC` be the distribution of public trajectories that the crowd generates, and `Q_H` the Hider's. Over one episode, a Bayes-optimal Detector's ability to separate the Hider from 29 NPCs grows with the divergence `KL(Q_H ‖ P_NPC)` accumulated over the observed ticks. The mission forces `Q_H` to place extra mass on trajectories containing the ordered, dwelled 3-of-6 subsequence before t = 164. Under `P_NPC` that event has probability ≈0.11 (App. A). The minimum divergence needed to complete the mission with probability q is therefore bounded below by roughly the divergence between Bernoulli(q) and Bernoulli(0.11). So the Hider *must* leak information, and its skill is to spread that leakage over features the Detector finds hard to read. v0.1's mission had baseline probability ≈0.72, so the required leakage was near zero. That is F1 restated.

## Appendix D. Open questions for v0.3

1. A GRU or attention memory versus engineered summaries: which gives a stronger Detector at equal compute?
2. Should wrong accusations cost something (for example, granting the Hider a 5-tick "calm" during which pulses are disabled) to make accusing riskier?
3. Station zones (3×3) instead of single cells, to reduce contention artifacts?
4. Human studies: are trained Hiders harder for humans to spot than the frontier baselines?
5. Privileged centralized critic (MAPPO) versus IPPO, as a separately labeled experiment.

## Appendix E. Glossary

| Term | Meaning |
|---|---|
| Free ride | Mission success achieved by crowd-like behavior without mission awareness |
| Extraction | 15-tick survival window after mission completion that ends in a Hider win |
| Startle | Private scripted NPC reaction to a pulse |
| BR gain | Payoff improvement of a freshly trained best response over the co-trained opponent; an exploitability proxy |
| Stealth AUROC | Separability of Hider versus NPC trajectories by an offline probe; 0.5 = perfect stealth |
| Gate | Pre-registered sanity check that must pass before the benchmark is frozen |
