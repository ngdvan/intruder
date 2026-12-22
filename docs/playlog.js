/* Play logs for human playtests (schema "anomaly.playlog/1").

   One log per case: setup (role, map, crowd, seed, rules, model versions), every tick (the human's action, the AI's
   action, public positions and events), every UI input with a timestamp, and the
   result with the terminal revelation. Logs are kept in this browser (last MAX cases) and can be downloaded as JSON
   Lines. If the page is served by `python -m anomaly.cli playtest`, every finished or abandoned case is also POSTed to
   the server, which writes it under anomaly/runs/playtests/ (plus a replay for the web viewer).

   Information boundary: during a case the log holds only what the human player could see (public data, plus the
   Hider's own view when the human IS the Hider). The revelation is added only after the terminal tick. */
import {participant, enqueue} from "./collection.js";
let contributor=null;
const KEY = "anomaly_playlogs", MAX = 40, TESTER = "anomaly_tester";
let server = null;  // null = unknown, true / false after the probe
let cur = null, t0 = 0;

export async function probeServer() {
  try {
    const r = await fetch("api/ping", { cache: "no-store" });
    server = r.ok && (await r.json()).ok === true;
  } catch (e) { server = false; }
  return server;
}
export const serverMode = () => server === true;

export function tester() { try { return localStorage.getItem(TESTER) || ""; } catch (e) { return ""; } }
export function setTester(v) { try { localStorage.setItem(TESTER, String(v).slice(0, 40)); } catch (e) { /* storage unavailable */ } }

const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));
const ms = () => Math.round(performance.now() - t0);

/* Start a case. Any case still open is saved as abandoned. */
export function start(setup) {
  if (cur && !cur.result) end({ status: "abandoned" });
  contributor=participant();
  t0 = performance.now();
  cur = {
    schema: "anomaly.playlog/1", id: uid(), tester: tester(), started_at: new Date().toISOString(),
    client: { ua: navigator.userAgent, viewport: [innerWidth, innerHeight], dpr: devicePixelRatio,
              touch: matchMedia("(pointer: coarse)").matches, lang: navigator.language },
    ...setup, ticks: [], inputs: [], result: null,
  };
  return cur.id;
}
/* One simulation tick: what the human did, what the AI did (when known), public positions and new events. */
export function tick(rec) { if (cur && !cur.result) cur.ticks.push({ ms: ms(), ...rec }); }
/* A UI input (selection, aim, play / pause, speed, rewind...). */
export function input(type, data = {}, t = null) { if (cur && !cur.result) cur.inputs.push({ ms: ms(), t, type, ...data }); }

/* Close the case: status "finished" (with terminal + revelation) or "abandoned". */
export function end(result) {
  if (!cur || cur.result) return null;
  cur.ended_at = new Date().toISOString();
  cur.duration_ms = ms();
  cur.result = result;
  const log = cur;
  save(log);
  post(log);
  enqueue(log,contributor);
  return log;
}
export const current = () => cur;

function save(log) {
  try {
    const all = JSON.parse(localStorage.getItem(KEY) || "[]");
    all.push(log);
    while (all.length > MAX) all.shift();
    // stay well inside the storage quota: drop the oldest until it fits
    for (;;) {
      try { localStorage.setItem(KEY, JSON.stringify(all)); break; } catch (e) { if (!all.shift()) break; }
    }
  } catch (e) { /* storage unavailable */ }
}
function post(log, beacon = false) {
  if (server !== true) return;
  const body = JSON.stringify(log);
  if (beacon && navigator.sendBeacon) { navigator.sendBeacon("api/playlog", new Blob([body], { type: "application/json" })); return; }
  fetch("api/playlog", { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: body.length < 60000 })
    .catch(() => { /* server gone: the browser copy remains */ });
}
/* Page closing mid-case: keep what happened so far. */
addEventListener("pagehide", () => {
  if (!cur || cur.result) return;
  cur.ended_at = new Date().toISOString(); cur.duration_ms = ms(); cur.result = { status: "abandoned", reason: "page closed" };
  save(cur); post(cur, true); enqueue(cur,contributor);
});

export function stored() { try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (e) { return []; } }
export function clear() { try { localStorage.removeItem(KEY); } catch (e) { /* storage unavailable */ } }
export function download() {
  const logs = stored();
  const blob = new Blob([logs.map((l) => JSON.stringify(l)).join("\n") + "\n"], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `anomaly-playlogs-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jsonl`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  return logs.length;
}
