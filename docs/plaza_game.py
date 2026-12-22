"""Local plaza variant. Only the rules engine resolves accusations."""
from anomaly_env.actions import ACCUSE
from anomaly_env.webgame import Game
from anomaly_env.world import DETECTED, World

LAST_MISS = "OUT_OF_GUESSES"


class PlazaWorld(World):
    def step(self, a_h, a_d):
        # This is a terminal action in phase 3, before movement or dwell credit.
        if not self.done and self.pub.guesses == 1 and self.detector_mask()[a_d]:
            kind, slot = self.acts.decode(a_d)
            if kind == ACCUSE:
                self.n_accusations += 1
                if slot == self.hider_slot:
                    self.correct_accusation = True
                    self.events.append(dict(t=self.t, type="accuse_correct", slot=slot))
                    return self._terminate(DETECTED)
                self.pub.record_accuse_wrong(self.t, slot)
                self.events.append(dict(t=self.t, type="accuse_wrong", slot=slot))
                return self._terminate(LAST_MISS)
        return super().step(a_h, a_d)

    def payoffs(self):
        if self.outcome == LAST_MISS:
            return tuple(map(float, self.cfg["rewards"]["extracted"]))
        return super().payoffs()


class PlazaGame(Game):
    def __init__(self, cfg, weights_npz, rules):
        self.rules = rules
        super().__init__(cfg, weights_npz)

    def _build(self, cfg):
        if not self.rules["lose_on_last_miss"]:
            return super()._build(cfg)
        self.cfg = cfg
        self.world = PlazaWorld(cfg, self.geom, robust_eval=True)
        self.acts = self.world.acts
        self.history = []
