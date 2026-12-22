"""Local plaza variant. Only the rules engine resolves accusations.

The rule itself lives in the exported simulator (world.py, detector.last_miss_ends): a wrong last accusation ends the
case at once as OUT_OF_GUESSES, before movement or dwell credit, with the escape payoff. The AI Detector of the
"play as Hider" mode was trained under this same rule (anomaly/configs/mobile_plaza.yaml).
"""
import copy

from anomaly_env.webgame import Game
from anomaly_env.world import OUT_OF_GUESSES as LAST_MISS  # noqa: F401  (kept for callers)


class PlazaGame(Game):
    def __init__(self, cfg, weights_npz, rules, detector_npz=None):
        self.rules = rules
        super().__init__(cfg, weights_npz, detector_npz)

    def _build(self, cfg):
        cfg = copy.deepcopy(cfg)
        cfg["detector"]["last_miss_ends"] = bool(self.rules["lose_on_last_miss"])
        super()._build(cfg)
