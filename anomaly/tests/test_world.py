"""World and rules tests (spec §18, items 1-9)."""
from collections import deque

import numpy as np
import pytest

from anomaly.env.npc import VISITOR, NPCBrain
from anomaly.env.world import DEADLINE, DETECTED, EXTRACTED, InvalidActionError, World
from conftest import freeze_npcs, parked_positions, place

N = 30
PULSE0 = 1 + N  # first pulse action id


def run_trace(cfg, geom, seed, ticks=60):
    w = World(cfg, geom).reset(seed)
    trace = [w.pos.copy()]
    for _ in range(ticks):
        if w.done:
            break
        w.step(0, 0)
        trace.append(w.pos.copy())
    return w, np.stack(trace)


# 1 ------------------------------------------------------------------------------------------
def test_determinism_and_spawn(cfg, geom):
    w1, t1 = run_trace(cfg, geom, 7)
    w2, t2 = run_trace(cfg, geom, 7)
    assert np.array_equal(t1, t2)
    assert w1.hider_slot == w2.hider_slot and w1.mission == w2.mission and w1.archetype == w2.archetype
    assert [s.pause_p for s in w1.npcs.values()] == [s.pause_p for s in w2.npcs.values()]
    w3, t3 = run_trace(cfg, geom, 8)
    assert not np.array_equal(t1, t3)
    for seed in range(50):
        w = World(cfg, geom).reset(seed)
        assert len({tuple(p) for p in w.pos}) == N
        for p in w.pos:
            assert all(max(abs(p[0] - s[0]), abs(p[1] - s[1])) > 1 for s in geom.stations)
        assert sorted(a for a in w.archetype if a) == sorted(["wanderer"] * 14 + ["visitor"] * 9 + ["follower"] * 6)


# 2 ------------------------------------------------------------------------------------------
def test_geometry(geom):
    assert int(geom.free.sum()) == 404
    start = geom.free_cells[0]
    seen, dq = {start}, deque([start])
    while dq:
        x, y = dq.popleft()
        for a in range(1, 9):
            if geom.legal[y, x, a]:
                from anomaly.env.geometry import MOVES
                q = (x + int(MOVES[a][0]), y + int(MOVES[a][1]))
                if q not in seen:
                    seen.add(q); dq.append(q)
    assert len(seen) == 404
    for x, y in geom.stations:
        assert geom.free[y, x]
    centers = [tuple(c) for c in geom.pulse_centers]
    inside = [c for c in centers if not geom.free[c[1], c[0]]]
    assert inside == [(13, 7)]
    # App. B distances
    assert geom.station_dist[0][15, 21] == 21 and geom.station_dist[4][15, 3] == 18


def test_pulse_center_in_obstacle_is_handled(world):
    freeze_npcs(world)
    pos = parked_positions()
    pos[0] = (13, 8)  # just below obstacle O3 cell (13,7)
    place(world, pos)
    j = [tuple(c) for c in world.geom.pulse_centers].index((13, 7))
    world.step(0, PULSE0 + j)
    assert world.pos[0][1] == 9  # fled straight down, away from (13,7)
    assert world.pub.pulses[-1] == (0, j)


# 3 ------------------------------------------------------------------------------------------
def test_movement_legality(geom):
    leg = geom.legal  # [y, x, action]
    assert not leg[0, 0, 1] and not leg[0, 0, 8] and not leg[0, 0, 7]  # grid boundary
    assert leg[0, 0, 0] and leg[0, 0, 3] and leg[0, 0, 4]
    assert not leg[3, 6, 3]   # (6,3) E -> (7,3) obstacle
    assert not leg[6, 13, 5]  # (13,6) S -> (13,7) obstacle
    assert leg[6, 14, 4]      # (14,6) SE -> (15,7) free, both cardinals free
    # no corner cutting: (9,8) SW -> (8,9) is free, but cardinal (8,8) is an obstacle
    assert geom.free[9, 8] and not geom.free[8, 8]
    assert not leg[8, 9, 6]


def test_no_move_into_occupied_and_no_swaps(world):
    freeze_npcs(world)
    pos = parked_positions()
    pos[0] = (10, 10); pos[1] = (11, 10)
    place(world, pos)
    prop = np.zeros(N, np.int64)
    prop[0] = 3; prop[1] = 7  # swap attempt
    new = world.resolve(world.pos, prop)
    assert tuple(new[0]) == (10, 10) and tuple(new[1]) == (11, 10)
    prop[:] = 0
    prop[0] = 3; prop[1] = 3  # chain: 0 follows 1 which moves away -> 0 blocked (start-occupied)
    new = world.resolve(world.pos, prop)
    assert tuple(new[0]) == (10, 10) and tuple(new[1]) == (12, 10)


def test_contested_destination_uniform(world):
    pos = parked_positions()
    pos[3] = (10, 10); pos[17] = (12, 10)
    place(world, pos)
    prop = np.zeros(N, np.int64)
    prop[3] = 3; prop[17] = 7  # both into (11,10)
    wins = 0
    trials = 10000
    for _ in range(trials):
        new = world.resolve(world.pos, prop)
        assert (tuple(new[3]) == (11, 10)) != (tuple(new[17]) == (11, 10))
        wins += tuple(new[3]) == (11, 10)
    # chi-square, 1 dof, alpha=0.001 -> 10.83
    chi2 = (wins - trials / 2) ** 2 / (trials / 2) * 2
    assert chi2 < 10.83


# 4 ------------------------------------------------------------------------------------------
def test_pulse_affected_flee_and_startle(cfg, geom):
    w = World(cfg, geom).reset(5)
    pos = parked_positions()
    j = 6 * 3 + 1  # center (5,10)
    c = geom.pulse_centers[j]
    h = w.hider_slot
    npc = w.npc_slots[0]
    far = w.npc_slots[1]
    pos[npc] = (c[0] + 1, c[1])
    pos[h] = (c[0] - 3, c[1] + 3)   # Chebyshev 3: affected
    pos[far] = (c[0] + 4, c[1])     # Chebyshev 4: not affected
    place(w, pos)
    before = w.pos.copy()
    d0 = lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
    w.step(0, PULSE0 + j)  # hider proposes Stay but is forced to flee
    assert d0(w.pos[npc]) > d0(before[npc])
    assert d0(w.pos[h]) > d0(before[h])
    assert 1 <= w.npcs[npc].startle_remaining <= 4
    assert w.npcs[far].startle_remaining == 0
    assert w.pulse_hider_affected == [True]
    # forced move applies one tick only: the hider is free on the next tick
    p = w.pos[h].copy()
    w.step(0, 0)
    assert np.array_equal(w.pos[h], p)


def test_startle_retarget_probability(cfg, geom):
    brain = NPCBrain(cfg, geom)
    rng = np.random.default_rng(0)
    n, k = 4000, 0
    for _ in range(n):
        st = brain.sample(0, VISITOR, rng)
        st.target = 0  # A (3,3)
        st.startle_center = (1, 4)  # within Chebyshev 4 of A
        brain._end_startle(st, rng)
        k += st.target != 0
    assert abs(k / n - 0.5) < 0.04


# 5 ------------------------------------------------------------------------------------------
def test_accusations(world):
    h = world.hider_slot
    wrong = [s for s in range(N) if s != h][:3]
    for i, s in enumerate(wrong):
        world.step(0, 1 + s)
        assert world.pub.guesses == 2 - i and world.pub.cleared[s]
        assert world.events[-1] == {"t": i, "type": "accuse_wrong", "slot": s}
        assert not world.detector_mask()[1 + s]
    assert not world.detector_mask()[1 : 1 + N].any()
    with pytest.raises(InvalidActionError):
        world.step(0, 1 + h)
    world.step(0, 0)  # episode continues
    assert not world.done


def test_correct_accusation_terminal_no_movement(cfg, geom):
    w = World(cfg, geom).reset(9)
    before = w.pos.copy()
    out = w.step(1, 1 + w.hider_slot)
    assert out == DETECTED and w.done and np.array_equal(w.pos, before)
    assert w.payoffs() == (-1.0, 1.0)
    with pytest.raises(AssertionError):
        w.step(0, 0)


# 6 ------------------------------------------------------------------------------------------
def test_pulse_charges_and_cooldown(world):
    m = world.detector_mask()
    assert m[PULSE0:].all()
    world.step(0, PULSE0)
    for t in range(1, 8):
        assert not world.detector_mask()[PULSE0:].any(), t
        world.step(0, 0)
    assert world.t == 8 and world.detector_mask()[PULSE0:].all()
    world.step(0, PULSE0 + 1)
    for _ in range(8):
        world.step(0, 0)
    world.step(0, PULSE0 + 2)
    assert world.pub.charges == 0
    for _ in range(10):
        world.step(0, 0)
        assert not world.detector_mask()[PULSE0:].any()


# 7 ------------------------------------------------------------------------------------------
def mission_world(cfg, geom, mission=(0, 1, 2), hider_at=(4, 3)):
    w = World(cfg, geom).reset(3)
    freeze_npcs(w)
    w.mission = list(mission)
    pos = parked_positions()
    if w.hider_slot != 0:
        pos[[0, w.hider_slot]] = pos[[w.hider_slot, 0]]
    pos[w.hider_slot] = hider_at
    place(w, pos)
    return w


W_, E_, STAY = 7, 3, 0


def test_mission_dwell3_credits(cfg, geom):
    w = mission_world(cfg, geom)
    w.step(W_, 0); w.step(STAY, 0)
    assert w.progress == 0 and w.dwell_ctr == 2
    w.step(STAY, 0)
    assert w.progress == 1 and w.credit_ticks == [2] and w.dwell_ctr == 0


def test_mission_dwell2_and_passthrough_do_not_credit(cfg, geom):
    w = mission_world(cfg, geom)
    w.step(W_, 0); w.step(STAY, 0); w.step(E_, 0)
    assert w.progress == 0 and w.dwell_ctr == 0
    w.step(W_, 0); w.step(W_, 0)  # pass through A to (2,3)
    assert w.progress == 0 and w.dwell_ctr == 0


def test_wrong_station_does_not_count(cfg, geom):
    w = mission_world(cfg, geom, mission=(1, 0, 2))  # A is not next
    for a in (W_, STAY, STAY, STAY, STAY):
        w.step(a, 0)
    assert w.progress == 0 and w.dwell_ctr == 0


def test_pulse_during_dwell_resets(cfg, geom):
    w = mission_world(cfg, geom)
    w.step(W_, 0); w.step(STAY, 0)
    assert w.dwell_ctr == 2
    j = int(np.argmin([max(abs(c[0] - 3), abs(c[1] - 3)) for c in geom.pulse_centers]))
    w.step(STAY, PULSE0 + j)
    assert tuple(w.pos[w.hider_slot]) != (3, 3) and w.dwell_ctr == 0 and w.progress == 0


def test_one_stage_per_tick(cfg, geom):
    w = mission_world(cfg, geom)
    for a in (W_, STAY, STAY, STAY, STAY, STAY):
        w.step(a, 0)
    assert w.progress == 1  # staying on A after credit cannot credit B


# 8 ------------------------------------------------------------------------------------------
def test_extraction_exact_tick(cfg, geom):
    w = mission_world(cfg, geom, mission=(1, 2, 0))
    w.progress = 2
    out = None
    for a in (W_, STAY, STAY):
        out = w.step(a, 0)
    assert w.t_c == 2 and out is None
    while out is None:
        out = w.step(STAY, 0)
    assert out == EXTRACTED and w.terminal_tick == 2 + 15
    assert w.payoffs() == (1.0, -1.0)


def test_detected_during_extraction(cfg, geom):
    w = mission_world(cfg, geom, mission=(1, 2, 0))
    w.progress = 2
    for a in (W_, STAY, STAY, STAY, STAY):
        w.step(a, 0)
    assert w.t_c == 2
    assert w.step(STAY, 1 + w.hider_slot) == DETECTED


def test_late_completion_is_deadline(cfg, geom):
    w = mission_world(cfg, geom, mission=(1, 2, 0))
    w.progress = 2
    w.t = 163
    for a in (W_, STAY, STAY):
        w.step(a, 0)
    assert w.t_c == 165
    out = None
    while out is None:
        out = w.step(STAY, 0)
    assert out == DEADLINE and w.progress == 3 and w.terminal_tick == 179
    assert w.payoffs() == (-0.5, 0.5)


# 9 ------------------------------------------------------------------------------------------
def test_payoffs_zero_sum(cfg, geom):
    from anomaly.env.game import AnomalyEnv
    env = AnomalyEnv(cfg, geom)
    for seed in range(5):
        obs, _ = env.reset(seed)
        while True:
            obs, r, term, trunc, info = env.step({"hider": 0, "detector": 0})
            if not term["hider"]:
                assert r == {"hider": 0.0, "detector": 0.0}
            else:
                assert r["hider"] == -r["detector"]
                assert env.world.done
                break
