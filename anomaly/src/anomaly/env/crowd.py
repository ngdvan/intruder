"""Variable crowd size: one rule set for training (world.n_dots_choices) and the web game (crowd selector).

Also shipped to the browser (scripts/export_web.py ENV_FILES), so both sides specialize configs identically.
"""
from __future__ import annotations

import copy


def guesses_for(n_dots: int) -> int:
    """Accusations allowed: 30% of all dots, rounded up, clamped to 1..5.
    Integer form of ceil(0.3 * n) (0.3 * 10 is 3.0000000000000004 in floating point)."""
    return max(1, min(5, (3 * int(n_dots) + 9) // 10))


def crowd_sizes(cfg: dict) -> list[int]:
    """Dot counts trained on: world.n_dots_choices if set, else the single world.n_dots."""
    w = cfg["world"]
    return sorted(int(n) for n in w.get("n_dots_choices") or [w["n_dots"]])


def config_for_dots(cfg: dict, n_dots: int) -> dict:
    """Copy of `cfg` with n_dots dots (n_dots-1 NPCs + Hider).

    NPC archetypes become binomial so dots stay exchangeable at any count. Guesses follow `detector.guesses_rule`:
    "ceil30" -> guesses_for(n_dots); absent -> unchanged."""
    out = copy.deepcopy(cfg)
    out["world"]["n_dots"] = int(n_dots)
    out["world"].pop("n_dots_choices", None)
    out["npc"]["archetype_sampling"] = "binomial"
    if out["detector"].get("guesses_rule") == "ceil30":
        out["detector"]["guesses"] = guesses_for(n_dots)
    return out
