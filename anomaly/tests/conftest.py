import numpy as np
import pytest

from anomaly.config import load_config
from anomaly.env.geometry import Geometry
from anomaly.env.world import World


@pytest.fixture(scope="session")
def cfg():
    return load_config("configs/default.yaml")


@pytest.fixture(scope="session")
def geom(cfg):
    return Geometry(cfg)


def parked_positions():
    """30 distinct free cells far from the action (rows 16-17)."""
    cells = [(x, 17) for x in range(24)] + [(x, 16) for x in range(6)]
    return np.array(cells, dtype=np.int64)


def place(w: World, positions):
    w.pos = np.array(positions, dtype=np.int64)
    w.pub.pos_hist[w.pub.t] = w.pos.copy()


def freeze_npcs(w: World):
    """Make every NPC propose Stay (for hand-built rule scenarios)."""
    w.brain.propose = lambda st, positions, t, rng: 0


@pytest.fixture
def world(cfg, geom):
    w = World(cfg, geom)
    w.reset(123)
    return w
