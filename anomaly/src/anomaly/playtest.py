"""Human playtest logs (schema "anomaly.playlog/1", written by docs/playlog.js).

    python -m anomaly.cli playtest            # serve the web game + save every case to runs/playtests/
    python -m anomaly.cli playtests           # summary table of the saved cases (also reads downloaded .jsonl files)

Layout under runs/playtests/:
    logs/<YYYY-MM-DD>/<started>_<id>.json    one file per case (re-posting the same case overwrites it)
    replays/<id>.json + index.json            finished cases in replay schema v2, so `cli serve` -> web/ can replay them
    summary.csv                               one row per case (rewritten by `cli playtests`)

Playtests are a human-observation record only: they are never used for training or for benchmark claims.
"""
from __future__ import annotations

import csv
import glob
import http.server
import json
import os
import re
import socketserver

MAX_BODY = 8 * 1024 * 1024
ID_OK = re.compile(r"^[A-Za-z0-9-]{6,64}$")


def to_replay(log: dict) -> dict | None:
    """Replay schema v2 (replay/recorder.py) of a finished case, for the web/ viewer."""
    res = log.get("result") or {}
    if res.get("status") != "finished":
        return None
    r, g = log.get("rules", {}), log["geometry"]
    role = log.get("role", "detector")
    models = log.get("models") or {}
    who = lambda side: "human" if side == role else ((models.get(side) or {}).get("checkpoint") or "ai")
    return {
        "schema_version": 2, "config_hash": "web", "geometry_hash": "web", "episode_seed": int(log.get("seed", 0)),
        "checkpoints": {"hider": who("hider"), "detector": who("detector")},
        "geometry": g,
        "rules": {"n_dots": log.get("n_dots"), "guesses": r.get("guesses"), "pulse_charges": r.get("pulse_charges"),
                  "pulse_cooldown": r.get("pulse_cooldown"), "pulse_pull": bool(r.get("pull")), "track": bool(r.get("track")),
                  "track_duration": r.get("track_duration"), "track_cooldown": r.get("track_cooldown")},
        "initial_public": {"positions": log["initial"]["positions"]},
        "ticks": [{"t": tk["t"], "positions": tk["positions"],
                   "events": [{k: v for k, v in e.items() if k != "t"} for e in tk.get("events", [])]}
                  for tk in log.get("ticks", [])],
        "terminal": res["terminal"],
        "revelation": {**res["revelation"], "npc_archetypes": []},
        "playtest": {"id": log["id"], "tester": log.get("tester", ""), "role": role, "map": log.get("map")},
    }


def save_log(log: dict, root: str) -> str:
    if log.get("schema") != "anomaly.playlog/1" or not ID_OK.match(str(log.get("id", ""))):
        raise ValueError("not an anomaly.playlog/1 record")
    day = str(log.get("started_at", ""))[:10]
    day = day if re.match(r"^\d{4}-\d{2}-\d{2}$", day) else "unknown"
    stamp = re.sub(r"[^0-9]", "", str(log.get("started_at", "")))[:14]
    d = os.path.join(root, "logs", day)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{stamp}_{log['id']}.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(log, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    rep = to_replay(log)
    if rep is not None:
        from .replay.recorder import update_index
        rd = os.path.join(root, "replays")
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(rd, f"{log['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, separators=(",", ":"))
        update_index(rd)
    return path


def load_logs(paths) -> list[dict]:
    """Saved cases from .json files and downloaded .jsonl files (deduplicated by id; the latest copy wins)."""
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()] if p.endswith(".jsonl") else [json.load(f)]
        for r in recs:
            if r.get("schema") == "anomaly.playlog/1":
                out[r["id"]] = r
    return sorted(out.values(), key=lambda r: r.get("started_at", ""))


def summary_rows(logs) -> list[dict]:
    rows = []
    for L in logs:
        res = L.get("result") or {}
        term = res.get("terminal") or {}
        human = [t["human"] for t in L.get("ticks", [])]
        role = L.get("role", "detector")
        acts = [h for h in human if h.get("kind") not in (None, "observe")] if role == "detector" else []
        rows.append({
            "started_at": L.get("started_at", ""), "id": L["id"], "tester": L.get("tester", ""), "role": role,
            "map": L.get("map", ""), "dots": L.get("n_dots", ""), "seed": L.get("seed", ""), "daily": L.get("daily") or "",
            "status": res.get("status", "open"), "outcome": term.get("outcome", ""), "won": res.get("won", ""),
            "ticks": len(L.get("ticks", [])), "duration_s": round(L.get("duration_ms", 0) / 1000, 1),
            "human_actions": len(acts) if role == "detector" else sum(1 for h in human if h.get("move")),
            "accusations": sum(1 for h in acts if h.get("kind") == "accuse"),
            "inputs": len(L.get("inputs", [])),
            "progress": (res.get("revelation") or {}).get("progress", ""),
        })
    return rows


def write_summary(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys()) if rows else ["id"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def serve(docs_dir: str, root: str, host: str = "127.0.0.1", port: int = 8765, on_index=None):
    """Static web game + POST /api/playlog. Only for local / LAN playtests (no authentication)."""

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=docs_dir, **k)

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/api/ping":
                return self._json(200, {"ok": True})
            return super().do_GET()

        def do_POST(self):
            if self.path.split("?")[0] != "/api/playlog":
                return self._json(404, {"ok": False})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json(413, {"ok": False, "error": "size"})
            try:
                log = json.loads(self.rfile.read(n))
                path = save_log(log, root)
            except (ValueError, KeyError, TypeError) as e:
                return self._json(400, {"ok": False, "error": str(e)})
            if on_index:
                on_index()
            res = log.get("result") or {}
            print(f"playlog {log['id'][:8]} {log.get('role')} {log.get('map')} {log.get('n_dots')} dots: "
                  f"{res.get('status')} {(res.get('terminal') or {}).get('outcome', '')} -> {os.path.relpath(path)}", flush=True)
            return self._json(200, {"ok": True})

        def log_message(self, fmt, *args):  # quiet: only playlog lines and errors
            if not str(args[1] if len(args) > 1 else "").startswith(("2", "3")):
                super().log_message(fmt, *args)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        request_queue_size = 128  # the page fetches ~60 model files at once

    with Server((host, port), Handler) as srv:
        print(f"Playtest server: http://{host}:{port}/  (logs -> {root}; Ctrl+C to stop)", flush=True)
        srv.serve_forever()


def all_log_files(root: str, extra=()) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "logs", "*", "*.json"))) + list(extra)
