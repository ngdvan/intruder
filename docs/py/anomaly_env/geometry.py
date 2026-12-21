"""Fixed geometry: grid, obstacles, stations, legality tables, distance maps, pulse centers (spec §3, §8.4)."""
from __future__ import annotations

import hashlib
from collections import deque

import numpy as np

# Movement actions (spec §5.1): id -> (dx, dy)
MOVES = np.array(
    [(0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)], dtype=np.int64
)
DIRS = MOVES[1:]  # 8 move directions (action ids 1..8)
DELTA_TO_ACTION = {(int(dx), int(dy)): a for a, (dx, dy) in enumerate(MOVES)}
STATION_NAMES = ["A", "B", "C", "D", "E", "F"]


def d_cheb(p, q) -> int:
    return max(abs(int(p[0]) - int(q[0])), abs(int(p[1]) - int(q[1])))


def d_euc(p, q) -> float:
    return float(np.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1])))


class Geometry:
    def __init__(self, cfg: dict):
        w = cfg["world"]
        self.W, self.H = int(w["width"]), int(w["height"])
        self.free = np.ones((self.H, self.W), dtype=bool)  # [y, x]
        for x0, x1, y0, y1 in w["obstacles"]:
            self.free[y0 : y1 + 1, x0 : x1 + 1] = False
        self.station_names = list(w["stations"].keys())
        self.stations = np.array([w["stations"][n] for n in self.station_names], dtype=np.int64)  # (6,2) x,y
        self.n_stations = len(self.stations)
        self.station_at = -np.ones((self.H, self.W), dtype=np.int64)
        for i, (x, y) in enumerate(self.stations):
            assert self.free[y, x], "station must be walkable"
            self.station_at[y, x] = i

        # legal[y, x, a]: geometric legality (spec §3.5), stay always legal
        self.legal = np.zeros((self.H, self.W, 9), dtype=bool)
        for y in range(self.H):
            for x in range(self.W):
                if not self.free[y, x]:
                    continue
                for a, (dx, dy) in enumerate(MOVES):
                    self.legal[y, x, a] = self._legal(x, y, dx, dy)

        self.free_cells = [(x, y) for y in range(self.H) for x in range(self.W) if self.free[y, x]]
        # shortest-path distance maps to each station on the 8-connected, no-corner-cutting graph
        self.station_dist = np.stack([self.bfs(tuple(s)) for s in self.stations])  # (6, H, W)

        # pulse centers (spec §8.4): j = gc*r + c -> (4c+1, 3r+1). Variant maps may set pulse_origin / pulse_step
        # (defaults reproduce the spec formula exactly).
        d = cfg["detector"]
        gc, gr = d["pulse_grid"]
        (ox, oy), (sx, sy) = d.get("pulse_origin", [1, 1]), d.get("pulse_step", [4, 3])
        self.pulse_centers = np.array(
            [(sx * c + ox, sy * r + oy) for r in range(gr) for c in range(gc)], dtype=np.int64
        )
        assert ((self.pulse_centers >= 0) & (self.pulse_centers < [self.W, self.H])).all(), "pulse center off-map"
        self.n_pulse = len(self.pulse_centers)
        self.pulse_radius = int(cfg["detector"]["pulse_radius_cheb"])

        # static map channels: walls, then stations
        sm = np.zeros((1 + self.n_stations, self.H, self.W), dtype=np.float32)
        sm[0] = (~self.free).astype(np.float32)
        for i, (x, y) in enumerate(self.stations):
            sm[1 + i, y, x] = 1.0
        self.static_map = sm

    def _legal(self, x, y, dx, dy) -> bool:
        if dx == 0 and dy == 0:
            return True
        nx, ny = x + dx, y + dy
        if not (0 <= nx < self.W and 0 <= ny < self.H) or not self.free[ny, nx]:
            return False
        if dx != 0 and dy != 0:
            if not (self.free[y, x + dx] and self.free[y + dy, x]):
                return False
        return True

    def bfs(self, src) -> np.ndarray:
        dist = np.full((self.H, self.W), 10**6, dtype=np.int64)
        sx, sy = src
        dist[sy, sx] = 0
        dq = deque([(sx, sy)])
        while dq:
            x, y = dq.popleft()
            for a in range(1, 9):
                if self.legal[y, x, a]:
                    nx, ny = x + MOVES[a][0], y + MOVES[a][1]
                    if dist[ny, nx] > dist[y, x] + 1:
                        dist[ny, nx] = dist[y, x] + 1
                        dq.append((nx, ny))
        return dist

    def legal_actions(self, x, y) -> np.ndarray:
        return np.flatnonzero(self.legal[y, x])

    def hash(self) -> str:
        blob = self.free.tobytes() + self.stations.tobytes() + self.pulse_centers.tobytes()
        return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]
