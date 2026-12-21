"""Public/private observation builders and per-slot public summaries (spec §10).

`PublicState` holds ONLY public information (positions, public pulse/accusation log, resources). The live env
updates one incrementally; `rebuild_public_obs` builds a fresh one from replay data. Both feed the same builder,
so the Detector observation is by construction a function of public data only.
"""
from __future__ import annotations

import numpy as np

from .actions import ACCUSE, PULL, PUSH, TRACK, DetectorActions
from .geometry import MOVES, Geometry

N_FINE = 16
N_COARSE = 16
COARSE_STRIDE = 4
N_SUMMARY = 24
N_VISIT_STATS = 2  # labelled variant `obs.visit_stats` (log.md 2026-12-21): appended to slot_summary


def visit_stats_enabled(cfg) -> bool:
    return bool((cfg.get("obs") or {}).get("visit_stats", False))


def summary_width(cfg) -> int:
    return N_SUMMARY + (N_VISIT_STATS if visit_stats_enabled(cfg) else 0)
N_SCALARS = 9
N_EXTRA_PROBE = 8


class SummaryTracker:
    """Incremental, vectorized per-slot trajectory statistics (spec §10.2 slot_summary)."""

    def __init__(self, n: int, n_st: int):
        self.n, self.n_st = n, n_st
        self.visit_count = np.zeros((n, n_st), np.int64)
        self.run_station = -np.ones(n, np.int64)
        self.run_len = np.zeros(n, np.int64)
        self.visit_seq = -np.ones((n, 3), np.int64)  # [last, 2nd-last, 3rd-last]
        self.last_visit_end = -np.ones(n, np.int64)
        self.last_visit_len = np.zeros(n, np.int64)
        self.path_len = np.zeros(n, np.float64)
        self.stops = np.zeros(n, np.int64)
        self.steps = 0
        self.dir_changes = np.zeros(n, np.int64)
        self.moving_pairs = np.zeros(n, np.int64)
        self.last_dir = np.zeros((n, 2), np.int64)
        self.has_dir = np.zeros(n, bool)
        # probe extras
        self.speed_hist = np.zeros((n, 3), np.int64)  # stop / cardinal / diagonal
        self.visit_lens_sum = np.zeros(n, np.int64)
        self.visits_done = np.zeros(n, np.int64)

    def update(self, prev: np.ndarray | None, cur: np.ndarray, tick: int, station_at: np.ndarray):
        """`cur` = positions S_tick (end-of-tick occupancy of tick-1)."""
        st = station_at[cur[:, 1], cur[:, 0]]
        if prev is not None:
            self.steps += 1
            d = cur - prev
            moving = np.any(d != 0, axis=1)
            self.stops += ~moving
            self.path_len += np.hypot(d[:, 0], d[:, 1])
            diag = moving & (d[:, 0] != 0) & (d[:, 1] != 0)
            self.speed_hist[:, 0] += ~moving
            self.speed_hist[:, 1] += moving & ~diag
            self.speed_hist[:, 2] += diag
            pair = moving & self.has_dir
            changed = pair & np.any(d != self.last_dir, axis=1)
            self.moving_pairs += pair
            self.dir_changes += changed
            self.last_dir[moving] = d[moving]
            self.has_dir |= moving
        on = st >= 0
        same = on & (st == self.run_station)
        ended = (self.run_len >= 2) & ~same
        self.last_visit_end[ended] = tick
        self.last_visit_len[ended] = self.run_len[ended]
        self.visit_lens_sum[ended] += self.run_len[ended]
        self.visits_done[ended] += 1
        self.run_len = np.where(same, self.run_len + 1, np.where(on, 1, 0))
        self.run_station = np.where(on, st, -1)
        newv = self.run_len == 2
        if newv.any():
            idx = np.flatnonzero(newv)
            self.visit_count[idx, st[idx]] += 1
            self.visit_seq[idx, 2] = self.visit_seq[idx, 1]
            self.visit_seq[idx, 1] = self.visit_seq[idx, 0]
            self.visit_seq[idx, 0] = st[idx]


class PublicState:
    def __init__(self, cfg: dict, geom: Geometry, initial_positions: np.ndarray):
        self.geom = geom
        self.n = int(cfg["world"]["n_dots"])
        self.T = int(cfg["world"]["horizon"])
        d = cfg["detector"]
        self.max_guesses = int(d["guesses"])
        self.max_charges = int(d["pulse_charges"])
        self.cooldown = int(d["pulse_cooldown"])
        self.pos_hist = np.zeros((self.T + 1, self.n, 2), np.int64)
        self.pos_hist[0] = initial_positions
        self.t = 0
        self.tracker = SummaryTracker(self.n, geom.n_stations)
        self.tracker.update(None, initial_positions, 0, geom.station_at)
        self.pulses: list[tuple[int, int]] = []  # (tick, center index)
        self.pulse_affected: list[np.ndarray] = []
        self.pulse_station: list[np.ndarray] = []
        self.accusations: list[tuple[int, int]] = []  # wrong accusations (tick, slot)
        self.cleared = np.zeros(self.n, bool)
        self.guesses = self.max_guesses
        self.charges = self.max_charges
        self.next_pulse = 0
        self.acts = DetectorActions(cfg)
        self.pulse_kinds: list[str] = []  # parallel to self.pulses
        self.tracks: list[tuple[int, int]] = []  # (tick, slot)
        self.next_track = 0
        self.visit_stats = visit_stats_enabled(cfg)

    @property
    def positions(self):
        return self.pos_hist[self.t]

    def record_accuse_wrong(self, t: int, slot: int):
        self.accusations.append((t, slot))
        self.cleared[slot] = True
        self.guesses -= 1

    def record_track(self, t: int, slot: int):
        self.tracks.append((t, slot))
        self.next_track = t + self.acts.track_cooldown

    def tracked_slot(self) -> int:
        """Slot under tracking at the current tick (active for ticks ts+1 .. ts+duration), else -1."""
        if self.tracks:
            ts, slot = self.tracks[-1]
            if ts + 1 <= self.t <= ts + self.acts.track_duration:
                return slot
        return -1

    def record_pulse(self, t: int, j: int, kind: str = PUSH):
        self.pulses.append((t, j))
        self.pulse_kinds.append(kind)
        self.charges -= 1
        self.next_pulse = t + self.cooldown
        c = self.geom.pulse_centers[j]
        p = self.pos_hist[t]
        self.pulse_affected.append(np.max(np.abs(p - c), axis=1) <= self.geom.pulse_radius)
        self.pulse_station.append(self.geom.station_at[p[:, 1], p[:, 0]].copy())

    def advance(self, new_positions: np.ndarray):
        prev = self.pos_hist[self.t]
        self.t += 1
        self.pos_hist[self.t] = new_positions
        self.tracker.update(prev, new_positions, self.t, self.geom.station_at)

    # ---------- masks ----------
    def detector_mask(self) -> np.ndarray:
        A = self.acts
        m = np.zeros(A.size, bool)
        m[0] = True
        if self.guesses > 0:
            m[A.slice(ACCUSE)] = ~self.cleared
        if self.charges > 0 and self.t >= self.next_pulse:
            m[A.slice(PUSH)] = True
            if A.pull:
                m[A.slice(PULL)] = True
        if A.track and self.t >= self.next_track:
            m[A.slice(TRACK)] = True
        return m

    # ---------- observation ----------
    def summary(self) -> np.ndarray:
        tr, g, t = self.tracker, self.geom, self.t
        n, ns = self.n, g.n_stations
        s = np.zeros((n, N_SUMMARY + (N_VISIT_STATS if self.visit_stats else 0)), np.float32)
        s[:, 0:6] = np.minimum(tr.visit_count / 8.0, 1.0)
        has = tr.visit_seq[:, 0] >= 0
        s[np.flatnonzero(has), 6 + tr.visit_seq[has, 0]] = 1.0
        in_visit = tr.run_len >= 2
        since = np.where(in_visit, 0, np.where(tr.last_visit_end >= 0, t - tr.last_visit_end, self.T))
        s[:, 12] = np.minimum(since / self.T, 1.0)
        vlen = np.where(in_visit, tr.run_len, tr.last_visit_len)
        s[:, 13] = np.minimum(vlen / 8.0, 1.0)
        s[:, 14] = np.where(tr.visit_seq[:, 1] >= 0, (tr.visit_seq[:, 1] + 1) / ns, 0.0)
        s[:, 15] = np.where(tr.visit_seq[:, 2] >= 0, (tr.visit_seq[:, 2] + 1) / ns, 0.0)
        s[:, 16] = np.minimum(tr.path_len / self.T, 1.0)
        s[:, 17] = tr.stops / max(tr.steps, 1)
        s[:, 18] = tr.dir_changes / np.maximum(tr.moving_pairs, 1)
        t0 = max(0, t - (N_FINE - 1))
        w = self.pos_hist[t0 : t + 1]
        if len(w) > 1:
            steps = np.diff(w, axis=0)
            path = np.hypot(steps[..., 0], steps[..., 1]).sum(axis=0)
            net_v = w[-1] - w[0]
            net = np.hypot(net_v[:, 0], net_v[:, 1])
            s[:, 19] = np.where(path > 0, np.minimum(net / np.maximum(path, 1e-9), 1.0), 0.0)
        if self.pulses:
            tp, j = self.pulses[-1]
            c = g.pulse_centers[j]
            p0 = self.pos_hist[tp]
            s[:, 20] = self.pulse_affected[-1]
            s[:, 21] = np.hypot(p0[:, 0] - c[0], p0[:, 1] - c[1]) / 30.0
            p = self.pos_hist[t]
            s[:, 22] = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) / 30.0
            st_then = self.pulse_station[-1]
            st_now = g.station_at[p[:, 1], p[:, 0]]
            s[:, 23] = (st_then >= 0) & (st_then == st_now)
        if self.visit_stats:  # every dot's station record, from public positions: lets a policy compare dots directly
            s[:, 24] = np.minimum(tr.visit_count.sum(1) / 12.0, 1.0)   # total station visits so far
            s[:, 25] = (tr.visit_count > 0).sum(1) / ns                 # distinct stations visited
        return s

    def build(self) -> dict:
        g, t, n = self.geom, self.t, self.n
        sx, sy = 1.0 / (g.W - 1), 1.0 / (g.H - 1)
        fine = np.zeros((n, N_FINE, 3), np.float32)
        t0 = max(0, t - (N_FINE - 1))
        w = self.pos_hist[t0 : t + 1]  # (k, n, 2)
        k = len(w)
        fine[:, N_FINE - k :, 0] = w[:, :, 0].T * sx
        fine[:, N_FINE - k :, 1] = w[:, :, 1].T * sy
        fine[:, N_FINE - k :, 2] = 1.0
        coarse = np.zeros((n, N_COARSE, 3), np.float32)
        ticks = t - N_FINE - COARSE_STRIDE * np.arange(N_COARSE)[::-1]  # oldest first; last = t-16
        valid = ticks >= 0
        if valid.any():
            vt = ticks[valid]
            cw = self.pos_hist[vt]  # (m, n, 2)
            coarse[:, valid, 0] = cw[:, :, 0].T * sx
            coarse[:, valid, 1] = cw[:, :, 1].T * sy
            coarse[:, valid, 2] = 1.0
        lwa = np.zeros(n, np.float32)
        if self.accusations and self.accusations[-1][0] == t - 1:
            lwa[self.accusations[-1][1]] = 1.0
        sc = np.zeros(N_SCALARS, np.float32)
        sc[0] = (self.T - t) / self.T
        sc[1] = self.guesses / max(self.max_guesses, 1)
        sc[2] = self.charges / max(self.max_charges, 1)
        sc[3] = max(0, self.next_pulse - t) / max(self.cooldown, 1)
        if self.pulses:
            tp, j = self.pulses[-1]
            c = g.pulse_centers[j]
            sc[4] = 1.0
            sc[5] = c[0] * sx
            sc[6] = c[1] * sy
            sc[7] = (t - tp) / self.T
        sc[8] = len(self.pulses) / max(self.max_charges, 1)
        extra_sc = []
        if self.acts.pull:  # kind of the most recent pulse
            extra_sc.append(1.0 if self.pulse_kinds and self.pulse_kinds[-1] == PULL else 0.0)
        out_track = {}
        if self.acts.track:
            ts = self.tracked_slot()
            tr = np.zeros(n, np.float32)
            if ts >= 0:
                tr[ts] = 1.0
            left = (self.tracks[-1][0] + self.acts.track_duration - t + 1) if ts >= 0 else 0
            extra_sc += [float(ts >= 0), left / self.acts.track_duration,
                         max(0, self.next_track - t) / max(self.acts.track_cooldown, 1)]
            out_track = {"tracked": tr}
        if extra_sc:
            sc = np.concatenate([sc, np.array(extra_sc, np.float32)])
        return {
            "hist_fine": fine,
            "hist_coarse": coarse,
            "slot_summary": self.summary(),
            "cleared": self.cleared.astype(np.float32),
            "last_wrong_accuse": lwa,
            "static_map": g.static_map,
            "scalars": sc,
            **out_track,
        }

    # ---------- probe features (terminal) ----------
    def probe_features(self) -> np.ndarray:
        tr = self.tracker
        steps = max(tr.steps, 1)
        extra = np.zeros((self.n, N_EXTRA_PROBE), np.float32)
        extra[:, 0] = tr.path_len / steps
        extra[:, 1:4] = tr.speed_hist / steps
        done_lens = tr.visit_lens_sum + np.where(tr.run_len >= 2, tr.run_len, 0)
        nvis = tr.visits_done + (tr.run_len >= 2)
        extra[:, 4] = np.where(nvis > 0, done_lens / np.maximum(nvis, 1), 0)
        extra[:, 5] = tr.visit_count.sum(1)
        p = tr.visit_count / np.maximum(tr.visit_count.sum(1, keepdims=True), 1)
        extra[:, 6] = -(p * np.log(np.where(p > 0, p, 1))).sum(1)
        # mean displacement 4 ticks after each pulse
        disp = np.zeros(self.n)
        cnt = 0
        for tp, _ in self.pulses:
            if tp + 4 <= self.t:
                d = self.pos_hist[tp + 4] - self.pos_hist[tp + 1]
                disp += np.hypot(d[:, 0], d[:, 1])
                cnt += 1
        extra[:, 7] = disp / max(cnt, 1)
        return np.concatenate([self.summary(), extra], axis=1)


N_NAV = 10


def nav_feature(geom: Geometry, pos, mission, progress: int) -> np.ndarray:
    """Hider-private navigation hint (labelled variant `model.hider_nav`, log.md 2026-12-20).

    [0:9]  1 for each geometrically legal move that is on a shortest path (d_path strictly decreases) to the next
           required station; Stay is flagged when already on it (dwelling). Occupancy is NOT used.
    [9]    d_path to the next required station / 40 (clipped).
    All zeros once the mission is complete. Inputs: public geometry + own position + own mission only.
    """
    f = np.zeros(N_NAV, np.float32)
    if progress >= len(mission):
        return f
    x, y = int(pos[0]), int(pos[1])
    dmap = geom.station_dist[mission[progress]]
    d = dmap[y, x]
    if d == 0:
        f[0] = 1.0
    else:
        for a in range(1, 9):
            if geom.legal[y, x, a]:
                if dmap[y + MOVES[a][1], x + MOVES[a][0]] < d:
                    f[a] = 1.0
    f[9] = min(d / 40.0, 1.0)
    return f


def private_hider_obs(cfg, hider_slot: int, mission, progress: int, dwell_ctr: int, extract_left: int,
                      geom: Geometry | None = None, pos=None) -> dict:
    n = int(cfg["world"]["n_dots"])
    own = np.zeros(n, np.float32)
    own[hider_slot] = 1.0
    m = np.zeros((3, 6), np.float32)
    for i, s in enumerate(mission):
        m[i, s] = 1.0
    pr = np.zeros(4, np.float32)
    pr[progress] = 1.0
    out = {
        "own_slot": own,
        "mission": m,
        "progress": pr,
        "dwell_ctr": np.array([dwell_ctr / cfg["mission"]["dwell_required"]], np.float32),
        "extract_left": np.array([extract_left / cfg["mission"]["extraction_ticks"]], np.float32),
    }
    out["nav"] = nav_feature(geom, pos, mission, progress) if geom is not None else np.zeros(N_NAV, np.float32)
    return out


def rebuild_public_obs(cfg, geom, replay_positions, pulse_log, accuse_log, t: int, track_log=()) -> tuple[dict, np.ndarray]:
    """Rebuild the public observation + detector mask at tick `t` from public replay data only.

    replay_positions: array-like (>= t+1, 30, 2) of S_0..S_t; pulse_log: [(tick, center_idx)];
    accuse_log: [(tick, slot)] wrong accusations; pulse_log entries may carry a kind: (tick, center_idx, "pull");
    track_log: [(tick, slot)].
    """
    rp = np.asarray(replay_positions, dtype=np.int64)
    ps = PublicState(cfg, geom, rp[0])
    pulses = sorted(pulse_log)
    accs = sorted(accuse_log)
    for tick in range(t):
        for (ta, slot) in accs:
            if ta == tick:
                ps.record_accuse_wrong(ta, slot)
        for pe in pulses:
            if pe[0] == tick:
                ps.record_pulse(pe[0], pe[1], pe[2] if len(pe) > 2 else PUSH)
        for (tt, slot) in track_log:
            if tt == tick:
                ps.record_track(tt, slot)
        ps.advance(rp[tick + 1])
    return ps.build(), ps.detector_mask()
