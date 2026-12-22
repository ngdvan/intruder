"""Command line entry point: python -m anomaly.cli <command> ..."""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import http.server
import json
import os
import socketserver
import sys

from .config import PKG_ROOT, config_hash, load_config

RUNS = os.path.join(PKG_ROOT, "runs")


def _run_dir(name, prefix):
    name = name or f"{prefix}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    return d


def _logger(run_dir):
    path = os.path.join(run_dir, "console.log")

    def log(msg):
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _write_runs_index():
    """web/ reads runs/index.json to list runs, replays and metrics."""
    items = []
    for name in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        d = os.path.join(RUNS, name)
        if not os.path.isdir(d):
            continue
        rep = os.path.join(d, "replays", "index.json")
        items.append({
            "run": name,
            "metrics": os.path.exists(os.path.join(d, "metrics.jsonl")),
            "gates": os.path.exists(os.path.join(d, "gates.json")),
            "eval": os.path.exists(os.path.join(d, "eval.json")),
            "live": os.path.exists(os.path.join(d, "metrics.jsonl")) or os.path.exists(os.path.join(d, "live.json")),
            "replays": json.load(open(rep, encoding="utf-8")) if os.path.exists(rep) else [],
        })
    os.makedirs(RUNS, exist_ok=True)
    _dump(items, os.path.join(RUNS, "index.json"))


def cmd_gates(a):
    from .evaluation.gates import run_gates, save_gates
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "gates")
    log = _logger(rd)
    only = set(a.only.split(",")) if a.only else None
    res = run_gates(cfg, a.episodes, a.seed, a.probe_train, a.workers, only, log)
    save_gates(res, rd)
    log(f"gates -> {os.path.join(rd, 'gates.json')} all_pass={res['all_pass']} ({res['wall_time_s']}s)")
    _write_runs_index()


def cmd_evaluate(a):
    from .evaluation.evaluate import evaluate, record_replays, summarize
    from .evaluation.stats import fmt_ci
    cfg = load_config(a.config)
    recs = evaluate(cfg, a.hider, a.detector, range(a.seed, a.seed + a.episodes), a.workers,
                    deterministic=a.mode == "deterministic")
    s = summarize(recs)
    s.update({"hider": a.hider, "detector": a.detector, "seed0": a.seed, "mode": a.mode,
              "config_hash": config_hash(cfg)})
    print(f"{a.hider} vs {a.detector} ({a.episodes} eps, {a.mode}): EXTRACTED {fmt_ci(s['P_extracted'])} | "
          f"DETECTED {fmt_ci(s['P_detected'])} | FAILED {fmt_ci(s['P_mission_failed'])} | "
          f"OUT_OF_GUESSES {fmt_ci(s['P_out_of_guesses'])} | "
          f"hider payoff {fmt_ci(s['payoff_hider'])} | acc/ep {s['accusations_per_ep']:.2f} "
          f"pulses/ep {s['pulses_per_ep']:.2f}")
    if s["first_accusation_tick_mean"] is not None:
        print(f"  first accusation: tick {s['first_accusation_tick_mean']:.1f} | correct "
              f"{fmt_ci(s['P_first_accusation_correct'])} | before any credit "
              f"{s['P_first_accusation_before_any_credit']:.3f}")
    if a.run:
        rd = _run_dir(a.run, "eval")
        path = os.path.join(rd, "eval.json")
        prev = json.load(open(path)) if os.path.exists(path) else []
        prev.append(s)
        _dump(prev, path)
        if a.replays:
            record_replays(cfg, a.hider, a.detector, range(a.seed, a.seed + a.replays), os.path.join(rd, "replays"),
                           deterministic=a.mode == "deterministic")
        _write_runs_index()
    return s


def cmd_replay(a):
    from .evaluation.evaluate import record_replays
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "replay")
    recs = record_replays(cfg, a.hider, a.detector, range(a.seed, a.seed + a.episodes), os.path.join(rd, "replays"))
    for r in recs:
        print(r["seed"], r["outcome"], r["tick"])
    _write_runs_index()


def cmd_warmstart(a):
    import torch
    from .agents.bc import train_bc
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "warmstart")
    log = _logger(rd)
    torch.set_num_threads(a.threads)
    net, info = train_bc(cfg, a.seed, log)
    path = os.path.join(rd, "checkpoints", "warmstart.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import yaml
    torch.save({"models": {"hider": net.state_dict()}, "resume": False, "bc": info,
                "config_yaml": yaml.safe_dump(cfg)}, path)
    _dump(info, os.path.join(rd, "bc.json"))
    log(f"warm start hider -> {path}")
    if a.eval_episodes:
        from .evaluation.evaluate import evaluate, summarize
        from .evaluation.stats import fmt_ci
        out = {}
        for det in ("passive", "heuristic"):
            s = summarize(evaluate(cfg, path, det, range(10000, 10000 + a.eval_episodes), a.workers))
            out[det] = s
            log(f"BC hider vs {det}: EXTRACTED {fmt_ci(s['P_extracted'])} DETECTED {fmt_ci(s['P_detected'])}")
        _dump(out, os.path.join(rd, "eval.json"))
    _write_runs_index()


SUSPICION_POOL = {  # training Hiders of the suspicion model (same mix as configs/mobile_plaza_pool.yaml)
    "runs/mobile_2500k/checkpoints/iter_00114.pt": 0.32, "runs/mobile_2500k/checkpoints/iter_00196.pt": 0.08,
    "runs/mobile_2500k/checkpoints/final.pt": 0.08, "greedy": 0.08, "mixed": 0.06, "npc_clone": 0.08,
    "drifter": 0.10, "decoy": 0.10, "late_rush": 0.10}
SUSPICION_EVAL = sorted(SUSPICION_POOL) + ["shadow", "bv0.5", "visitor_clone"]  # last 3 held out of training


def cmd_suspicion(a):
    """Supervised suspicion model: collect labelled public observations, train, write the identifiability curve."""
    import torch
    import yaml
    from .training.suspicion import collect, curve, train
    if a.ticks > 50_000 and not a.i_chose_this_budget:
        sys.exit("Budgets above the smoke budget (50k ticks) must be chosen by the operator: --i-chose-this-budget")
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "suspicion")
    log = _logger(rd)
    torch.set_num_threads(a.threads)
    pool = dict(SUSPICION_POOL)
    for extra in a.extra_hider or []:  # SPEC=WEIGHT, e.g. macro:runs/X/final.pt=0.3
        spec, _, wgt = extra.rpartition("=")
        pool[spec] = float(wgt)
    data, info = collect(cfg, pool, a.ticks, a.seed, log, stride=a.stride, workers=a.workers or 1)
    net, hist = train(cfg, data, a.seed, log=log, init=a.init)
    path = os.path.join(rd, "suspicion.pt")
    torch.save({"model": net.state_dict(), "config_yaml": yaml.safe_dump(cfg), "data": info, "history": hist,
                "pool": pool, "seed": a.seed}, path)
    log(f"suspicion model -> {path}")
    if a.curve_episodes:
        ev = SUSPICION_EVAL + [h for h in (a.curve_extra or []) if h not in SUSPICION_EVAL]
        c = curve(cfg, net, ev, a.curve_seed, a.curve_episodes, log)
        _dump({"config_hash": config_hash(cfg), "seed0": a.curve_seed, "episodes_per_hider": a.curve_episodes,
               "held_out": SUSPICION_EVAL[-3:] + ["adaptive"], "curve": c}, os.path.join(rd, "curve.json"))
    _dump({"data": info, "history": hist}, os.path.join(rd, "train.json"))
    _write_runs_index()


def cmd_macro_train(a):
    """PPO for the Detector stopper or the macro-action Hider against a fixed opponent pool."""
    import torch
    from .agents.suspicion import load_suspicion_net
    from .env.geometry import Geometry
    from .training.macro_ppo import MacroPPO
    if a.steps > 50_000 and not a.i_chose_this_budget:
        sys.exit("Budgets above the smoke budget (50k ticks) must be chosen by the operator: --i-chose-this-budget")
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "macro")
    log = _logger(rd)
    torch.set_num_threads(a.threads)
    opp = {}
    for item in a.opponents:
        spec, _, wgt = item.rpartition("=")
        opp[spec] = float(wgt)
    if a.default_pool:
        opp = {**SUSPICION_POOL, **opp}
    susp = load_suspicion_net(a.susp, cfg, Geometry(cfg))
    tr = MacroPPO(cfg, a.role, susp, opp, a.seed, rd, n_envs=a.n_envs, init=a.init, ent=a.ent, log=log,
                  go_bias=a.go_bias)
    tr.train(a.steps, ckpt_every=a.ckpt_every)
    _write_runs_index()


def _make_eval_fn(cfg, episodes, workers, log):
    from .env.crowd import config_for_dots, crowd_sizes
    from .evaluation.evaluate import evaluate, summarize

    sizes = crowd_sizes(cfg)
    # one size: evaluate the config as is (keys unchanged); several: evaluate at train.eval_dots, keys suffixed @n
    variants = [("", cfg)] if len(sizes) == 1 else \
        [(f"@{n}", config_for_dots(cfg, n)) for n in cfg["train"].get("eval_dots") or [sizes[0], sizes[-1]]]

    def fn(ckpt):
        seeds = range(10000, 10000 + episodes)
        out = {}
        for suffix, c in variants:
            for h, d in [(ckpt, "passive"), (ckpt, "heuristic"), ("greedy", ckpt), ("mixed", ckpt),
                         ("npc_clone", ckpt), (ckpt, ckpt)]:
                key = f"{'H' if h == ckpt else h}_vs_{'D' if d == ckpt else d}{suffix}"
                s = summarize(evaluate(c, h, d, seeds, workers))
                out[key] = {"extracted": s["P_extracted"], "detected": s["P_detected"],
                            "failed": s["P_mission_failed"], "out_of_guesses": s["P_out_of_guesses"], "acc_per_ep": s["accusations_per_ep"],
                            "pulses_per_ep": s["pulses_per_ep"], "pulls_per_ep": s["pulls_per_ep"],
                            "tracks_per_ep": s["tracks_per_ep"]}
                log(f"  eval {key:26s} ext {s['P_extracted'][0]:.3f} det {s['P_detected'][0]:.3f} "
                    f"oog {s['P_out_of_guesses'][0]:.3f} "
                    f"acc/ep {s['accusations_per_ep']:.2f} pulses/ep {s['pulses_per_ep']:.2f} "
                    f"(pull {s['pulls_per_ep']:.2f}) tracks/ep {s['tracks_per_ep']:.2f}")
        return out
    return fn


def cmd_train(a):
    import torch
    from .training.train import Trainer
    cfg = load_config(a.config)
    if a.steps > 50_000 and not a.i_chose_this_budget:
        sys.exit("Budgets above the smoke budget (50k ticks) must be chosen by the operator: "
                 "re-run with --i-chose-this-budget (spec §16.2).")
    torch.set_num_threads(a.threads)
    rd = _run_dir(a.run, "train")
    log = _logger(rd)
    freeze = {r for r in (a.freeze or "").split(",") if r}
    if freeze and not a.init:
        sys.exit("--freeze needs --init (the frozen role's weights come from that checkpoint)")
    tr = Trainer(cfg, a.seed, rd, mode=a.mode, init=a.init, log=log, freeze=freeze)
    open(os.path.join(rd, "metrics.jsonl"), "a").close()
    _write_runs_index()  # make the run visible to the live viewer immediately
    eval_fn = _make_eval_fn(cfg, a.eval_episodes or cfg["train"]["eval_episodes"], a.workers, log)
    final = tr.train(a.steps, eval_fn=eval_fn)
    res = eval_fn(final)
    _dump({"final": final, "ticks": tr.ticks, "eval": res}, os.path.join(rd, "final_eval.json"))
    with open(os.path.join(rd, "metrics.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "eval", "iteration": tr.iteration, "ticks": tr.ticks, **res}) + "\n")
    if a.replays:
        from .evaluation.evaluate import record_replays
        record_replays(cfg, final, final, range(10000, 10000 + a.replays), os.path.join(rd, "replays"))
    _write_runs_index()


def cmd_smoke(a):
    """Tiny end-to-end: gates (small), warm start, short training, replays (spec test 19)."""
    a.run = a.run or "smoke"
    rd = _run_dir(a.run, "smoke")
    from .evaluation.gates import run_gates, save_gates
    cfg = load_config(a.config)
    log = _logger(rd)
    save_gates(run_gates(cfg, episodes=100, seed=10000, probe_train=300, workers=a.workers, log=log), rd)
    a2 = argparse.Namespace(config=a.config, run=a.run, seed=11, threads=a.threads, eval_episodes=0,
                            workers=a.workers)
    cmd_warmstart(a2)
    a3 = argparse.Namespace(config=a.config, run=a.run, seed=11, steps=a.steps, mode=None,
                            init=os.path.join(rd, "checkpoints", "warmstart.pt"), threads=a.threads,
                            eval_episodes=20, workers=a.workers, replays=3, i_chose_this_budget=False)
    cmd_train(a3)


def cmd_probe(a):
    from .evaluation.evaluate import evaluate
    from .evaluation.gates import PROBE_TRAIN_SEED0
    from .evaluation.probe import run_probe
    cfg = load_config(a.config)
    tr = evaluate(cfg, a.hider, "passive", range(PROBE_TRAIN_SEED0, PROBE_TRAIN_SEED0 + a.train_episodes),
                  a.workers, probe=True)
    te = evaluate(cfg, a.hider, "passive", range(a.seed, a.seed + a.episodes), a.workers, probe=True)
    res = run_probe(tr, te)
    print(json.dumps({k: v for k, v in res.items() if k != "ks"}, indent=1))
    print("top KS:", list(res["ks"].items())[:6])
    return res


def cmd_frontier(a):
    from .evaluation.evaluate import evaluate, summarize
    from .evaluation.gates import PROBE_TRAIN_SEED0
    from .evaluation.probe import run_probe
    cfg = load_config(a.config)
    rd = _run_dir(a.run, "frontier")
    log = _logger(rd)
    pts = []
    for i in range(11):
        beta = round(i / 10, 1)
        h = f"bv{beta}"
        te = evaluate(cfg, h, "passive", range(a.seed, a.seed + a.episodes), a.workers, probe=True)
        tr = evaluate(cfg, h, "passive", range(PROBE_TRAIN_SEED0, PROBE_TRAIN_SEED0 + a.train_episodes), a.workers,
                      probe=True)
        s = summarize(te)
        pr = run_probe(tr, te, n_boot=200)
        pts.append({"beta": beta, "success": s["P_extracted"], "auroc": pr["auroc"], "auroc_ci": pr["auroc_ci"]})
        log(f"beta={beta}: success {s['P_extracted'][0]:.3f} auroc {pr['auroc']:.3f} {pr['auroc_ci']}")
    _dump(pts, os.path.join(rd, "frontier.json"))
    _write_runs_index()


def cmd_serve(a):
    _write_runs_index()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=PKG_ROOT)
    with socketserver.ThreadingTCPServer(("127.0.0.1", a.port), handler) as srv:
        print(f"Serving {PKG_ROOT} at http://127.0.0.1:{a.port}/web/  (Ctrl+C to stop)")
        srv.serve_forever()


def cmd_playtest(a):
    """Serve the web game (docs/) and save every human case the page POSTs to runs/playtests/."""
    from .playtest import serve
    docs = os.path.abspath(os.path.join(PKG_ROOT, "..", "docs"))
    if a.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: listening on {a.host}: anyone on this network can open the game and post logs.")
    serve(docs, os.path.join(RUNS, "playtests"), a.host, a.port, on_index=_write_runs_index)


def cmd_playtests(a):
    """Summary table of human playtest cases (saved by `playtest` and / or downloaded .jsonl files)."""
    from .playtest import all_log_files, load_logs, summary_rows, write_summary
    root = os.path.join(RUNS, "playtests")
    logs = load_logs(all_log_files(root, a.files))
    rows = summary_rows(logs)
    if not rows:
        print("no playtest logs found under", root)
        return
    cols = ["started_at", "tester", "role", "map", "dots", "status", "outcome", "ticks", "human_actions", "inputs", "duration_s"]
    w = {c: max(len(c), *(len(str(r[c])[:19]) for r in rows)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c])[:19].ljust(w[c]) for c in cols))
    fin = [r for r in rows if r["status"] == "finished"]
    for role in ("detector", "hider"):
        rr = [r for r in fin if r["role"] == role]
        if rr:
            won = sum(1 for r in rr if r["won"] is True)
            print(f"human as {role}: {won}/{len(rr)} won ({len(rr)} finished cases)")
    write_summary(rows, os.path.join(root, "summary.csv"))
    print("summary ->", os.path.join(root, "summary.csv"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="anomaly")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, episodes=1000, seed=10000):
        sp.add_argument("--config", default="configs/default.yaml")
        sp.add_argument("--episodes", type=int, default=episodes)
        sp.add_argument("--seed", type=int, default=seed)
        sp.add_argument("--workers", type=int, default=None)
        sp.add_argument("--run", default=None)

    sp = sub.add_parser("gates"); common(sp)
    sp.add_argument("--probe-train", type=int, default=5000)
    sp.add_argument("--only", default=None, help="comma list, e.g. G2,G3")
    sp.set_defaults(fn=cmd_gates)

    sp = sub.add_parser("evaluate"); common(sp, episodes=200)
    sp.add_argument("--hider", required=True); sp.add_argument("--detector", required=True)
    sp.add_argument("--mode", choices=["stochastic", "deterministic"], default="stochastic")
    sp.add_argument("--replays", type=int, default=0)
    sp.set_defaults(fn=cmd_evaluate)

    sp = sub.add_parser("replay"); common(sp, episodes=5)
    sp.add_argument("--hider", default="greedy"); sp.add_argument("--detector", default="heuristic")
    sp.set_defaults(fn=cmd_replay)

    sp = sub.add_parser("warmstart"); common(sp, seed=11)
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--eval-episodes", type=int, default=200)
    sp.set_defaults(fn=cmd_warmstart)

    sp = sub.add_parser("train"); common(sp, seed=11)
    sp.add_argument("--steps", type=int, default=20000)
    sp.add_argument("--mode", choices=["pure", "league"], default=None)
    sp.add_argument("--init", default=None, help="checkpoint to initialize from (warm start or resume)")
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--eval-episodes", type=int, default=None)
    sp.add_argument("--replays", type=int, default=5)
    sp.add_argument("--i-chose-this-budget", action="store_true")
    sp.add_argument("--freeze", default=None, choices=["hider", "detector"],
                    help="keep this role fixed at --init's weights; only the other role learns (best response). "
                         "Loads weights only (fresh tick counter, optimizer and pools).")
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("suspicion", help="supervised suspicion model (who is the Hider?) + identifiability curve")
    common(sp, seed=13)
    sp.add_argument("--ticks", type=int, default=50000, help="labelled env ticks to collect (smoke budget: 50k)")
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--curve-episodes", type=int, default=90, help="validation episodes per Hider for the curve")
    sp.add_argument("--curve-seed", type=int, default=10000)
    sp.add_argument("--stride", type=int, default=1, help="keep every k-th tick of each episode (memory)")
    sp.add_argument("--init", default=None, help="suspicion.pt to fine-tune from")
    sp.add_argument("--extra-hider", action="append", help="extra training Hider SPEC=WEIGHT (repeatable)")
    sp.add_argument("--curve-extra", action="append", help="extra Hider spec for the curve (repeatable)")
    sp.add_argument("--i-chose-this-budget", action="store_true")
    sp.set_defaults(fn=cmd_suspicion)

    sp = sub.add_parser("macro-train", help="PPO stopper (role detector) or macro-action Hider (role hider)")
    common(sp, seed=21)
    sp.add_argument("--role", choices=["detector", "hider"], required=True)
    sp.add_argument("--susp", required=True, help="suspicion.pt (fixed during the run)")
    sp.add_argument("--opponents", nargs="*", default=[], help="SPEC=WEIGHT opponents of the other role")
    sp.add_argument("--default-pool", action="store_true", help="add the suspicion training Hider pool (role detector)")
    sp.add_argument("--steps", type=int, default=50000)
    sp.add_argument("--n-envs", type=int, default=36)
    sp.add_argument("--ent", type=float, default=0.01)
    sp.add_argument("--init", default=None)
    sp.add_argument("--ckpt-every", type=int, default=250000)
    sp.add_argument("--go-bias", type=float, default=None, help="role hider: initial p(GO) (exploration)")
    sp.add_argument("--threads", type=int, default=2)
    sp.add_argument("--i-chose-this-budget", action="store_true")
    sp.set_defaults(fn=cmd_macro_train)

    sp = sub.add_parser("smoke"); common(sp, seed=11)
    sp.set_defaults(config="configs/smoke.yaml")
    sp.add_argument("--steps", type=int, default=20000)
    sp.add_argument("--threads", type=int, default=4)
    sp.set_defaults(fn=cmd_smoke)

    sp = sub.add_parser("probe"); common(sp)
    sp.add_argument("--hider", required=True)
    sp.add_argument("--train-episodes", type=int, default=5000)
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("frontier"); common(sp, episodes=1000)
    sp.add_argument("--train-episodes", type=int, default=2000)
    sp.set_defaults(fn=cmd_frontier)

    sp = sub.add_parser("playtest", help="serve the web game and save human play logs to runs/playtests/")
    sp.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let phones on this network join")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(fn=cmd_playtest)
    sp = sub.add_parser("playtests", help="summarize human play logs")
    sp.add_argument("files", nargs="*", help="extra downloaded .jsonl / .json logs")
    sp.set_defaults(fn=cmd_playtests)

    sp = sub.add_parser("serve")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
