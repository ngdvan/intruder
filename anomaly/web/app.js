/* ANOMALY viewer: blind replay with post-termination reveal, training dashboard, gates. No build step. */
"use strict";

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const RUNS = "../runs/";
const TRAIL = 76;

const S = {
  index: [], run: null, rep: null, frames: [], k: 0, playing: false, timer: null,
  sel: -1, revealed: false, cell: 40,
};

/* ------------------------------------------------------------------ tabs */
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  ["replay", "dash", "gates"].forEach((t) => { $("tab-" + t).hidden = t !== b.dataset.tab; });
  if (b.dataset.tab === "dash") loadDashboard();
  if (b.dataset.tab === "gates") loadGates();
}));

/* ------------------------------------------------------------------ loading */
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(url + " " + r.status);
  return r.json();
}

async function init() {
  try { S.index = await getJSON(RUNS + "index.json"); } catch (e) { S.index = []; }
  const sel = $("runSel");
  sel.innerHTML = "";
  if (!S.index.length) sel.innerHTML = "<option>(no runs — use 'Open replay JSON')</option>";
  S.index.slice().reverse().forEach((r) => {
    const o = document.createElement("option");
    const tags = [r.replays.length ? r.replays.length + " replays" : "", r.metrics ? "metrics" : "", r.gates ? "gates" : ""]
      .filter(Boolean).join(", ");
    o.value = r.run; o.textContent = `${r.run}${tags ? "  (" + tags + ")" : ""}`;
    sel.appendChild(o);
  });
  sel.onchange = () => selectRun(sel.value);
  const firstWithReplays = S.index.slice().reverse().find((r) => r.replays.length);
  if (firstWithReplays) { sel.value = firstWithReplays.run; }
  const q = new URLSearchParams(location.search);
  if (q.get("run") && S.index.some((r) => r.run === q.get("run"))) sel.value = q.get("run");
  if (S.index.length) selectRun(sel.value);
  const tab = document.querySelector(`.tab[data-tab="${location.hash.slice(1)}"]`);
  if (tab) tab.click();
  if (q.get("live") && !$("followLive").checked) { $("followLive").checked = true; $("followLive").onchange({ target: $("followLive") }); }
}

function selectRun(name) {
  S.run = S.index.find((r) => r.run === name) || null;
  const rs = $("repSel");
  rs.innerHTML = "";
  (S.run ? S.run.replays : []).forEach((r) => {
    const o = document.createElement("option");
    o.value = r.file;
    o.textContent = `seed ${r.seed} · ${r.checkpoints.hider.split(/[\\/]/).pop()} vs ${r.checkpoints.detector.split(/[\\/]/).pop()}`;
    rs.appendChild(o);
  });
  rs.onchange = () => loadReplay(RUNS + S.run.run + "/replays/" + rs.value);
  if (S.run && S.run.replays.length) rs.onchange();
  if (!$("tab-dash").hidden) loadDashboard();
  if (!$("tab-gates").hidden) loadGates();
}

$("fileIn").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  setReplay(JSON.parse(await f.text()));
});

async function loadReplay(url) { setReplay(await getJSON(url)); }

function setReplay(rep) {
  stop();
  S.rep = rep;
  S.frames = [rep.initial_public.positions].concat(rep.ticks.map((t) => t.positions));
  S.k = 0; S.sel = -1; S.revealed = false;
  const g = rep.geometry;
  S.cell = Math.floor($("arena").width / g.width);
  $("arena").height = S.cell * g.height;
  $("seek").max = S.frames.length - 1;
  // public event list (tick = when it happened; visible from tick+1)
  S.events = [];
  rep.ticks.forEach((t) => t.events.forEach((e) => S.events.push(Object.assign({ t: t.t }, e))));
  $("epMeta").innerHTML = table([
    ["seed", rep.episode_seed], ["hider", short(rep.checkpoints.hider)], ["detector", short(rep.checkpoints.detector)],
    ["config", rep.config_hash], ["ticks", rep.ticks.length],
  ]);
  $("reveal").hidden = true;
  render();
}

const short = (s) => String(s).split(/[\\/]/).slice(-3).join("/");
const table = (rows) => "<table>" + rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("") + "</table>";

/* ------------------------------------------------------------------ playback */
function play() {
  if (!S.rep) return;
  if (S.k >= S.frames.length - 1) S.k = 0;
  S.playing = true; $("btnPlay").textContent = "❚❚ Pause";
  const tick = () => {
    if (S.k >= S.frames.length - 1) return stop();
    S.k++; render();
    S.timer = setTimeout(tick, 1000 / (2 * +$("speed").value));
  };
  tick();
}
function stop() { S.playing = false; clearTimeout(S.timer); $("btnPlay").textContent = "▶︎ Play"; }
$("btnPlay").onclick = () => (S.playing ? stop() : play());
$("btnFwd").onclick = () => { stop(); S.k = Math.min(S.frames.length - 1, S.k + 1); render(); };
$("btnBack").onclick = () => { stop(); S.k = Math.max(0, S.k - 1); render(); };
$("seek").oninput = (e) => { stop(); S.k = +e.target.value; render(); };
$("showTrails").onchange = render;
$("showHider").onchange = render;
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || $("tab-replay").hidden) return;
  if (e.key === " ") { e.preventDefault(); $("btnPlay").click(); }
  if (e.key === "ArrowRight") $("btnFwd").click();
  if (e.key === "ArrowLeft") $("btnBack").click();
});
$("btnReveal").onclick = () => { S.revealed = !S.revealed; render(); };

$("arena").addEventListener("click", (e) => {
  if (!S.rep) return;
  const c = $("arena"), r = c.getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) * (c.width / r.width) / S.cell);
  const y = Math.floor((e.clientY - r.top) * (c.height / r.height) / S.cell);
  const pos = S.frames[S.k];
  const hit = pos.findIndex((p) => p[0] === x && p[1] === y);
  S.sel = hit === S.sel ? -1 : hit;
  render();
});

/* ------------------------------------------------------------------ public state at frame k */
const DEFAULT_RULES = { guesses: 3, pulse_charges: 3, pulse_cooldown: 8, pulse_pull: false, track: false,
  track_duration: 10, track_cooldown: 25 };
const rules = () => Object.assign({}, DEFAULT_RULES, (S.rep && S.rep.rules) || {});

function publicState(k) {
  const R = rules();
  const past = S.events.filter((e) => e.t < k);
  const wrong = past.filter((e) => e.type === "accuse_wrong");
  const pulses = past.filter((e) => e.type === "pulse");
  const tracks = past.filter((e) => e.type === "track");
  const last = pulses[pulses.length - 1], lastT = tracks[tracks.length - 1];
  const active = lastT && k <= lastT.t + R.track_duration ? lastT : null;
  return {
    guesses: R.guesses - wrong.length - past.filter((e) => e.type === "accuse_correct").length,
    charges: R.pulse_charges - pulses.length,
    cooldown: last ? Math.max(0, last.t + R.pulse_cooldown - k) : 0,
    trackCd: lastT ? Math.max(0, lastT.t + R.track_cooldown - k) : 0,
    activeTrack: active,
    cleared: new Set(wrong.map((e) => e.slot)),
    pulses,
  };
}

/* fixed public color per slot (validated categorical order); >8 dots fall back to neutral gray */
const slotColor = (s) => (S.frames[0].length <= 8 ? css(`--slot-${s + 1}`) : css("--dot"));
const hiderShown = (end) => $("showHider").checked || (S.revealed && end);

function dotSummary(slot, k) {
  const st = S.rep.geometry.stations, names = Object.keys(st);
  const stAt = (p) => names.find((n) => st[n][0] === p[0] && st[n][1] === p[1]);
  let path = 0, stops = 0, run = null, runLen = 0;
  const visits = [];
  for (let i = 1; i <= k; i++) {
    const a = S.frames[i - 1][slot], b = S.frames[i][slot];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    path += d; if (d === 0) stops++;
    const s = stAt(b);
    if (s && s === run) runLen++; else { run = s || null; runLen = s ? 1 : 0; }
    if (runLen === 2) visits.push(s);
  }
  const t0 = Math.max(0, k - 15);
  let p16 = 0;
  for (let i = t0 + 1; i <= k; i++) {
    const a = S.frames[i - 1][slot], b = S.frames[i][slot];
    p16 += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  const a = S.frames[t0][slot], b = S.frames[k][slot];
  const straight = p16 > 0 ? Math.hypot(b[0] - a[0], b[1] - a[1]) / p16 : 0;
  return { path, stopFrac: k ? stops / k : 0, visits, straight };
}

/* ------------------------------------------------------------------ drawing */
function render() {
  if (!S.rep) return;
  const c = $("arena"), ctx = c.getContext("2d"), g = S.rep.geometry, cs = S.cell, k = S.k;
  const end = k === S.frames.length - 1;
  const ps = publicState(k);
  ctx.fillStyle = css("--surface-1"); ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  for (let x = 0; x <= g.width; x++) { ctx.beginPath(); ctx.moveTo(x * cs + .5, 0); ctx.lineTo(x * cs + .5, g.height * cs); ctx.stroke(); }
  for (let y = 0; y <= g.height; y++) { ctx.beginPath(); ctx.moveTo(0, y * cs + .5); ctx.lineTo(g.width * cs, y * cs + .5); ctx.stroke(); }
  ctx.fillStyle = css("--wall");
  g.walls.forEach(([x, y]) => ctx.fillRect(x * cs, y * cs, cs, cs));
  // stations
  const showH = hiderShown(end);
  const mission = showH ? S.rep.revelation.mission : [];
  Object.entries(g.stations).forEach(([n, [x, y]]) => {
    ctx.strokeStyle = css("--station"); ctx.lineWidth = 3;
    roundRect(ctx, x * cs + 3, y * cs + 3, cs - 6, cs - 6, 6); ctx.stroke();
    ctx.fillStyle = css("--text-primary"); ctx.font = `600 ${cs * 0.32}px system-ui`;
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    const mi = mission.indexOf(n);
    ctx.fillText(n + (mi >= 0 ? ` ${mi + 1}` : ""), x * cs + 5, y * cs + 4);
  });
  // pulses: push = expanding ring, pull = contracting ring; visible for 4 ticks
  ps.pulses.forEach((p) => {
    const age = k - p.t;
    if (age < 1 || age > 4) return;
    const [cx, cy] = g.pulse_centers[p.center], r = g.pulse_radius, pull = p.mode === "pull";
    ctx.globalAlpha = 1 - (age - 1) / 4;
    ctx.strokeStyle = css("--pulse"); ctx.lineWidth = 3; ctx.setLineDash(pull ? [2, 4] : [6, 4]);
    ctx.strokeRect((cx - r) * cs, (cy - r) * cs, (2 * r + 1) * cs, (2 * r + 1) * cs);
    ctx.setLineDash([]);
    const rad = pull ? cs * (4.2 - age * 0.9) : cs * (0.6 + age * 0.9);
    ctx.beginPath(); ctx.arc((cx + .5) * cs, (cy + .5) * cs, rad, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = css("--pulse"); ctx.font = `700 ${cs * 0.3}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(pull ? "PULL" : "PUSH", (cx + .5) * cs, (cy + .5) * cs);
    ctx.globalAlpha = 1;
  });
  const pos = S.frames[k];
  const trail = (slot, from, color, width, alpha, dash) => {
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round";
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    for (let i = from; i <= k; i++) {
      const [x, y] = S.frames[i][slot];
      i === from ? ctx.moveTo((x + .5) * cs, (y + .5) * cs) : ctx.lineTo((x + .5) * cs, (y + .5) * cs);
    }
    ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]);
  };
  if ($("showTrails").checked) pos.forEach((_, s) => trail(s, Math.max(0, k - 16), slotColor(s), 1.5, 0.45));
  const hider = showH ? S.rep.revelation.hider_slot : -1;
  if (hider >= 0) trail(hider, 0, css("--text-primary"), 2, 0.75, [5, 4]);
  if (ps.activeTrack) trail(ps.activeTrack.slot, ps.activeTrack.t, slotColor(ps.activeTrack.slot), 4, 0.9);
  if (S.sel >= 0) trail(S.sel, Math.max(0, k - TRAIL), slotColor(S.sel), 2.5, 0.8);
  const labels = pos.length <= 12;
  pos.forEach(([x, y], s) => {
    const cx = (x + .5) * cs, cy = (y + .5) * cs, r = cs * 0.32;
    const cleared = ps.cleared.has(s);
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.fillStyle = cleared ? css("--dot-cleared") : slotColor(s);
    ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = css("--surface-1"); ctx.stroke();
    if (labels && !cleared) {
      ctx.fillStyle = "#fff"; ctx.font = `700 ${cs * 0.3}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(s), cx, cy + 1);
    }
    if (cleared) {
      ctx.strokeStyle = css("--text-secondary"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(cx - r * .6, cy - r * .6); ctx.lineTo(cx + r * .6, cy + r * .6);
      ctx.moveTo(cx + r * .6, cy - r * .6); ctx.lineTo(cx - r * .6, cy + r * .6); ctx.stroke();
    }
    if (ps.activeTrack && ps.activeTrack.slot === s) {
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 2; ctx.setLineDash([3, 3]);
      ctx.strokeRect(cx - r - 6, cy - r - 6, 2 * r + 12, 2 * r + 12); ctx.setLineDash([]);
      ctx.fillStyle = css("--text-primary"); ctx.font = `700 ${cs * 0.26}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText(`TRACK ${ps.activeTrack.t + R_track() - k + 1}`, cx, cy - r - 8);
    }
    if (s === hider) {  // hider: thick ring + badge
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 4;
      ctx.beginPath(); ctx.arc(cx, cy, r + 5, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = css("--text-primary"); ctx.beginPath(); ctx.arc(cx + r + 4, cy - r - 4, cs * 0.17, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = css("--surface-1"); ctx.font = `800 ${cs * 0.22}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("H", cx + r + 4, cy - r - 3);
    }
    if (s === S.sel) {
      ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, r + 9, 0, 2 * Math.PI); ctx.stroke();
    }
  });
  // HUD
  $("seek").value = k;
  $("hudTick").textContent = k;
  $("hudGuess").textContent = ps.guesses;
  $("hudCharge").textContent = ps.charges;
  $("hudCool").textContent = ps.cooldown;
  $("hudTrackWrap").hidden = !rules().track;
  $("hudTrack").textContent = ps.activeTrack ? "on" : ps.trackCd;
  $("btnReveal").disabled = !end;
  $("btnReveal").textContent = !end ? "Reveal (after end)" : S.revealed ? "Hide reveal" : "Reveal";
  renderReveal(end);
  renderEvents(k);
  renderDot(k);
}

const R_track = () => rules().track_duration;

function renderReveal(end) {
  const box = $("reveal");
  box.hidden = !hiderShown(end);
  if (box.hidden) return;
  const rv = S.rep.revelation, tm = S.rep.terminal;
  const head = end ? `${tm.outcome} at tick ${tm.tick}` : `Hider shown (spoiler) · ends ${tm.outcome} at ${tm.tick}`;
  box.innerHTML = `<div class="outcome">${head}</div>` + table([
    ["hider slot", rv.hider_slot],
    ["mission", rv.mission.join(" → ")],
    ["progress", rv.progress + "/3"],
    ["credit ticks", rv.credit_ticks.join(", ") || "—"],
    ["extraction start", rv.t_c >= 0 ? rv.t_c + 1 : "—"],
    ["payoff H / D", `${tm.payoff.hider} / ${tm.payoff.detector}`],
  ]);
}

function renderEvents(k) {
  const ol = $("events");
  ol.innerHTML = "";
  if (!S.events.length) { ol.innerHTML = "<li class='muted'>no accusations or pulses</li>"; return; }
  S.events.forEach((e) => {
    const li = document.createElement("li");
    li.className = e.t < k ? "" : "future";
    const what = e.type === "pulse" ? `${(e.mode || "push").toUpperCase()} pulse at tile ${e.center} (${S.rep.geometry.pulse_centers[e.center].join(",")})`
      : e.type === "track" ? `track slot ${e.slot} for ${rules().track_duration} ticks`
      : e.type === "accuse_wrong" ? `accused slot ${e.slot} — wrong` : `accused slot ${e.slot} — CORRECT`;
    li.textContent = `t=${e.t}: ${what}`;
    ol.appendChild(li);
  });
}

function renderDot(k) {
  if (S.sel < 0) { $("dotInfo").innerHTML = "<span class='muted'>click a dot</span>"; return; }
  const d = dotSummary(S.sel, k);
  $("dotInfo").innerHTML = table([
    ["slot", S.sel], ["position", S.frames[k][S.sel].join(", ")],
    ["path length", d.path.toFixed(1)], ["stop fraction", d.stopFrac.toFixed(2)],
    ["straightness (16t)", d.straight.toFixed(2)], ["station visits (≥2t)", d.visits.join(" → ") || "—"],
  ]);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

/* ------------------------------------------------------------------ dashboard */
async function loadDashboard() {
  const has = S.run && S.run.metrics;
  $("dashEmpty").hidden = !!has; $("dash").hidden = !has;
  if (!has) return;
  const txt = await (await fetch(RUNS + S.run.run + "/metrics.jsonl", { cache: "no-store" })).text();
  const recs = txt.trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const it = recs.filter((r) => r.type === "iter");
  const ev = recs.filter((r) => r.type === "eval");
  const x = it.map((r) => r.ticks);
  const oc = (key) => it.map((r) => (r.outcomes_cc ? r.outcomes_cc[key] : null));
  const last = it[it.length - 1] || {};
  $("kpis").innerHTML = [
    ["Env ticks", (last.ticks || 0).toLocaleString()], ["Iterations", it.length],
    ["Wall time", ((last.wall_s || 0) / 60).toFixed(1) + " min"], ["Throughput", (last.ticks_per_s || 0) + " ticks/s"],
    ["Pool sizes H / D", (last.pool_sizes || [0, 0]).join(" / ")],
  ].map(([k, v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  lineChart($("chOutcomes"), x, [
    { name: "Extracted", y: oc("extracted"), c: "--series-1" },
    { name: "Detected", y: oc("detected"), c: "--series-2" },
    { name: "Mission failed", y: oc("failed"), c: "--series-3" },
  ], { yMin: 0, yMax: 1, fmt: (v) => (v * 100).toFixed(0) + "%" });
  lineChart($("chEntropy"), x, [
    { name: "Hider", y: it.map((r) => r.hider.entropy), c: "--series-1" },
    { name: "Detector type", y: it.map((r) => r.detector.entropy_type), c: "--series-2" },
    { name: "Detector target", y: it.map((r) => r.detector.entropy_target), c: "--series-3" },
  ], { yMin: 0, fmt: (v) => v.toFixed(2) });
  lineChart($("chVloss"), x, [
    { name: "Hider", y: it.map((r) => r.hider.value_loss), c: "--series-1" },
    { name: "Detector", y: it.map((r) => r.detector.value_loss), c: "--series-2" },
  ], { yMin: 0, fmt: (v) => v.toFixed(3) });
  lineChart($("chRes"), x, [
    { name: "Accusations", y: oc("accusations"), c: "--series-1" },
    { name: "Pulses", y: oc("pulses"), c: "--series-2" },
  ], { yMin: 0, yMax: 3, fmt: (v) => v.toFixed(2) });
  // eval table
  const keys = ev.length ? Object.keys(ev[0]).filter((k) => !["type", "iteration", "ticks"].includes(k)) : [];
  const pct = (t) => (t ? `${(t[0] * 100).toFixed(1)}% <span class="muted">[${(t[1] * 100).toFixed(0)}–${(t[2] * 100).toFixed(0)}]</span>` : "");
  $("evalTable").className = "data";
  $("evalTable").innerHTML = "<tr><th>ticks</th><th>matchup</th><th>extracted</th><th>detected</th><th>failed</th><th>acc/ep</th><th>pulses/ep</th></tr>" +
    ev.flatMap((r) => keys.map((k) => `<tr><td>${r.ticks.toLocaleString()}</td><td>${k}</td><td>${pct(r[k].extracted)}</td><td>${pct(r[k].detected)}</td><td>${pct(r[k].failed)}</td><td>${r[k].acc_per_ep.toFixed(2)}</td><td>${r[k].pulses_per_ep.toFixed(2)}</td></tr>`)).join("");
}

function lineChart(el, xs, series, opt) {
  const W = 520, H = 220, m = { l: 44, r: 92, t: 10, b: 26 };
  const all = series.flatMap((s) => s.y).filter((v) => v != null && isFinite(v));
  const yMin = opt.yMin ?? Math.min(...all), yMax = opt.yMax ?? (Math.max(...all) * 1.05 || 1);
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || 1;
  const sx = (v) => m.l + ((v - xMin) / (xMax - xMin || 1)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - yMin) / (yMax - yMin || 1)) * (H - m.t - m.b);
  let svg = `<div class="legend">${series.map((s) => `<span><i style="background:var(${s.c})"></i>${s.name}</span>`).join("")}</div>`;
  svg += `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${series.map((s) => s.name).join(", ")}">`;
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (i / 4) * (yMax - yMin), y = sy(v);
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${y + 4}" text-anchor="end">${opt.fmt(v)}</text>`;
  }
  svg += `<text x="${m.l}" y="${H - 6}">${xMin.toLocaleString()}</text><text x="${W - m.r}" y="${H - 6}" text-anchor="end">${xMax.toLocaleString()} ticks</text>`;
  const ends = [];
  series.forEach((s) => {
    const pts = xs.map((x, i) => [x, s.y[i]]).filter((p) => p[1] != null && isFinite(p[1]));
    if (!pts.length) return;
    svg += `<path d="${pts.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join("")}" fill="none" stroke="var(${s.c})" stroke-width="2" stroke-linejoin="round"/>`;
    if (pts.length === 1) svg += `<circle cx="${sx(pts[0][0])}" cy="${sy(pts[0][1])}" r="4" fill="var(${s.c})"/>`;
    const lp = pts[pts.length - 1];
    ends.push({ y: sy(lp[1]), name: s.name });
  });
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 12) ends[i].y = ends[i - 1].y + 12;
  ends.forEach((e) => { svg += `<text x="${W - m.r + 6}" y="${e.y + 4}" style="fill:var(--text-primary)">${e.name}</text>`; });
  svg += `<line class="xh" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-secondary)" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/></svg>`;
  el.innerHTML = svg;
  const svgEl = el.querySelector("svg"), xh = el.querySelector(".xh"), tip = $("tooltip");
  svgEl.addEventListener("mousemove", (e) => {
    const r = svgEl.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    let bi = 0, bd = Infinity;
    xs.forEach((x, i) => { const d = Math.abs(sx(x) - px); if (d < bd) { bd = d; bi = i; } });
    xh.setAttribute("x1", sx(xs[bi])); xh.setAttribute("x2", sx(xs[bi])); xh.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.innerHTML = `<b>${xs[bi].toLocaleString()} ticks</b><br>` + series.map((s) =>
      `<span style="display:inline-block;width:10px;height:3px;background:var(${s.c});vertical-align:middle;margin-right:4px"></span>${s.name}: ${s.y[bi] == null ? "—" : opt.fmt(s.y[bi])}`).join("<br>");
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 220) + "px"; tip.style.top = e.clientY + 14 + "px";
  });
  svgEl.addEventListener("mouseleave", () => { tip.hidden = true; xh.setAttribute("visibility", "hidden"); });
}

/* ------------------------------------------------------------------ gates */
async function loadGates() {
  const box = $("gatesBox");
  if (!S.run || !S.run.gates) { box.className = "muted"; box.textContent = "Select a run with gates.json."; return; }
  const g = await getJSON(RUNS + S.run.run + "/gates.json");
  const f = (v) => (Array.isArray(v) ? (v.length === 3 ? `${v[0].toFixed(3)} [${v[1].toFixed(3)}, ${v[2].toFixed(3)}]` : `[${v.map((x) => x.toFixed(3)).join(", ")}]`)
    : typeof v === "number" ? (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(3)) : typeof v === "object" ? Object.entries(v).map(([a, b]) => `${a}: ${typeof b === "number" ? b.toFixed(3) : b}`).join("<br>") : v);
  box.className = "";
  box.innerHTML = `<p>Config <code>${g.config_hash}</code> · ${g.episodes} episodes from seed ${g.seed0} · ${g.wall_time_s}s · ` +
    `overall: <span class="${g.all_pass ? "pass" : "fail"}">${g.all_pass ? "ALL PASS" : "NOT ALL PASS"}</span></p><div class="gate-grid">` +
    Object.entries(g.gates).map(([k, v]) => `<div class="card"><h3>${k} · ${v.name}</h3>` +
      `<div class="${v.pass ? "pass" : "fail"}">${v.pass ? "✓ PASS" : "✗ FAIL"}</div>` +
      table(Object.entries(v).filter(([kk]) => !["name", "pass"].includes(kk)).map(([kk, vv]) => [kk, f(vv)])) + "</div>").join("") + "</div>";
}

/* ------------------------------------------------------------------ live training follow */
const LIVE = { on: false, timer: null, shownEpisode: -1, pending: null, dashTimer: null };

async function pollLive() {
  if (!LIVE.on || !S.run) return;
  try {
    const ep = await getJSON(RUNS + S.run.run + "/live.json");
    if (ep.live && ep.live.episode !== LIVE.shownEpisode) LIVE.pending = ep;
  } catch (e) {
    $("liveBanner").hidden = false;
    $("liveBanner").innerHTML = '<span class="dot"></span>waiting for the first finished training episode…';
  }
  // switch to the newest episode once the current one has finished playing
  const atEnd = !S.rep || S.k >= S.frames.length - 1;
  if (LIVE.pending && atEnd && !S.playing) {
    const ep = LIVE.pending; LIVE.pending = null;
    LIVE.shownEpisode = ep.live.episode;
    setReplay(ep);
    $("liveBanner").hidden = false;
    $("liveBanner").innerHTML = `<span class="dot"></span>LIVE · episode ${ep.live.episode} · iteration ${ep.live.iteration} · ` +
      `${ep.live.ticks.toLocaleString()} env ticks · matchup ${ep.live.matchup} · outcome shown at end`;
    play();
  }
  if (S.rep && S.k >= S.frames.length - 1 && !S.revealed) { S.revealed = true; render(); }
}

$("followLive").onchange = (e) => {
  LIVE.on = e.target.checked;
  clearInterval(LIVE.timer);
  $("liveBanner").hidden = !LIVE.on;
  if (LIVE.on) { $("speed").value = "16"; LIVE.shownEpisode = -1; pollLive(); LIVE.timer = setInterval(pollLive, 1500); }
};

// Training tab auto-refreshes every 5 s while visible
setInterval(() => { if (!$("tab-dash").hidden && S.run && S.run.metrics) loadDashboard(); }, 5000);
$("btnRefresh").onclick = () => { const cur = $("runSel").value; init().then(() => { if ([...$("runSel").options].some((o) => o.value === cur)) { $("runSel").value = cur; selectRun(cur); } }); };

init();
