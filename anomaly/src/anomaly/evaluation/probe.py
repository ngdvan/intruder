"""Detector-independent stealth probe (spec §14.4)."""
from __future__ import annotations

import numpy as np

from .stats import auroc

FEATURE_NAMES = (
    [f"visits_{s}" for s in "ABCDEF"] + [f"last_{s}" for s in "ABCDEF"]
    + ["since_visit", "last_visit_len", "prev2_station", "prev3_station", "path_len", "stop_frac",
       "dirchange_frac", "straight16", "pulse_affected", "pulse_dist_then", "pulse_dist_now", "pulse_return"]
    + ["mean_speed", "speed_stop", "speed_card", "speed_diag", "mean_dwell", "total_visits", "station_entropy",
       "post_pulse_disp"]
)


def _xy(recs):
    X = np.concatenate([r["probe_X"] for r in recs])
    y = np.concatenate([np.eye(len(r["probe_X"]), dtype=bool)[r["probe_y"]] for r in recs])
    return X, y


def _fit(X, y, seed=0):
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed,
                                             class_weight="balanced")
        clf.fit(X, y)
        return lambda Z: clf.predict_proba(Z)[:, 1], "hist_gradient_boosting"
    except ImportError:  # numpy logistic regression fallback
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        w = np.zeros(Z.shape[1]); b = 0.0
        pw = (~y).sum() / max(y.sum(), 1)
        sw = np.where(y, pw, 1.0)
        for _ in range(500):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = sw * (p - y)
            w -= 0.1 * (Z.T @ g / len(y) + 1e-3 * w)
            b -= 0.1 * g.mean()
        return lambda Q: 1 / (1 + np.exp(-(((Q - mu) / sd) @ w + b))), "logistic_regression"


def ks_stat(a, b) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def run_probe(train_recs, test_recs, n_boot: int = 1000, seed: int = 0) -> dict:
    Xtr, ytr = _xy(train_recs)
    Xte, yte = _xy(test_recs)
    predict, kind = _fit(Xtr, ytr, seed)
    p = predict(Xte)
    a = auroc(p, yte)
    rng = np.random.default_rng(seed)
    n_ep = len(test_recs)
    per = len(test_recs[0]["probe_X"])
    P = p.reshape(n_ep, per)
    Y = yte.reshape(n_ep, per)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_ep, n_ep)
        boots.append(auroc(P[idx].ravel(), Y[idx].ravel()))
    ks = {name: ks_stat(Xte[yte, i], Xte[~yte, i]) for i, name in enumerate(FEATURE_NAMES)}
    return {
        "classifier": kind,
        "auroc": a,
        "auroc_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "train_episodes": len(train_recs),
        "test_episodes": n_ep,
        "ks": dict(sorted(ks.items(), key=lambda kv: -kv[1])),
    }
