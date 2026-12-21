/* ANOMALY play page: human Detector vs trained RL Hider. The simulator runs in Pyodide (same Python rules as
   training); the Hider network runs in NumPy from exported weights. */
"use strict";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const TRAIL = 76;
/* Runner names follow the slot number, so they are the same in every game. The Hider's slot is drawn at random each
   game, so a name says nothing about who the Hider is. Initials are unique (badge letter). */
const NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Juno", "Kai", "Lena", "Milo", "Nia",
  "Otto", "Pia", "Quinn", "Rex", "Sami", "Tess", "Uma"];
const nameOf = (s) => NAMES[s] || `Runner ${s}`;

const G = {
  py: null, game: null, geo: null, st: null, hist: [], sel: -1, playing: false, timer: null,
  pending: null, previewTile: -1, practice: false, peek: -1, scored: true, ready: false,
};

/* ------------------------------------------------------------------ boot */
async function boot() {
  try {
    say("Loading…", "Starting the Python runtime (first visit downloads ~10 MB).");
    const py = await loadPyodide();
    say("Loading…", "Loading NumPy…");
    await py.loadPackage("numpy");
    say("Loading…", "Loading the game and the trained Hider…");
    const meta = await (await fetch("model/meta.json")).json();
    py.FS.mkdirTree("/home/pyodide/anomaly_env");
    for (const f of meta.files) {
      const txt = await (await fetch("py/anomaly_env/" + f)).text();
      py.FS.writeFile("/home/pyodide/anomaly_env/" + f, txt);
    }
    const cfgText = await (await fetch("model/config.json")).text();
    const weights = new Uint8Array(await (await fetch("model/hider.npz")).arrayBuffer());
    py.globals.set("cfg_text", cfgText);
    py.globals.set("weights_js", weights);
    await py.runPythonAsync(`
import sys, json
sys.path.insert(0, "/home/pyodide")
from anomaly_env.webgame import Game
game = Game(json.loads(cfg_text), weights_js.to_py().tobytes())
`);
    G.py = py;
    G.game = py.globals.get("game");
    G.nNpc = savedCrowd();
    $("crowd").value = String(G.nNpc);
    G.geo = JSON.parse(G.game.configure(G.nNpc));
    G.scene = PX.buildScene(G.geo);
    G.trained = meta.trained_dots || [5];
    describeCrowd();
    const c = $("arena");
    G.cell = 40;  // 4x the 10-px pixel art; CSS scales the canvas to fit the screen (portrait map fits a phone)
    c.width = G.cell * G.geo.width;
    c.height = G.cell * G.geo.height;
    $("about").innerHTML = `Hider: PPO + league self-play, ${meta.ticks.toLocaleString()} training ticks, ` +
      `${meta.params.toLocaleString()} weights (NumPy port verified against PyTorch, max logit diff ${meta.verify_max_logit_diff.toExponential(1)}). ` +
      `Simulator: the exact Python rules used in training, running in your browser via Pyodide. ` +
      `Pixel art: original, drawn in code for this project (CC0). ` +
      `<a href="https://github.com/ngdvan/intruder">Source</a>.`;
    G.ready = true;
    renderScore();
    say("Ready", `One of these ${G.nNpc + 1} runners is an agent on a secret mission. Find it before it escapes.`, "Start game");
    if (new URLSearchParams(location.search).has("autotest")) autotest();
  } catch (e) {
    console.error(e);
    say("Could not start", "The Python runtime failed to load: " + e.message);
  }
}

function say(title, text, btn) {
  $("overlay").hidden = false;
  $("ovTitle").textContent = title;
  $("ovText").innerHTML = text;
  $("ovBtn").hidden = !btn;
  if (btn) $("ovBtn").textContent = btn;
}

/* ------------------------------------------------------------------ game flow */
function savedCrowd() {
  let n = 4;
  try { n = parseInt(localStorage.getItem("anomaly_crowd") || "4", 10); } catch (e) { /* storage unavailable */ }
  return Number.isFinite(n) && n >= 2 && n <= 10 ? n : 4;
}

function describeCrowd() {
  const n = G.nNpc;
  $("nDots").textContent = n + 1;
  $("nNpc").textContent = n;
  const g = G.geo.rules.guesses;
  $("nGuess").textContent = `${g} ${g === 1 ? "guess" : "guesses"}`;
  $("chance").textContent = Math.round(100 * g / (n + 1));
  $("stationList").textContent = Object.keys(G.geo.stations).map(PX.stationTitle).join(", ");
  $("pulseR").textContent = G.geo.pulse_radius;
  $("dwellN").textContent = G.geo.rules.dwell_required;
  $("extractN").textContent = G.geo.rules.extraction_ticks;
  renderScore();
  const tr = G.trained || [5];
  $("crowdNote").textContent = tr.includes(n + 1) ? "" :
    ` The Hider was trained with ${tr.map((d) => d - 1).join(", ")} NPCs; with ${n} it plays the same policy on an untrained crowd size.`;
}

function newGame() {
  if (!G.ready) return;
  stop();
  const want = parseInt($("crowd").value, 10);
  if (want !== G.nNpc) {  // crowd size changes take effect at a new game
    G.nNpc = want;
    G.geo = JSON.parse(G.game.configure(want));
    G.scene = PX.buildScene(G.geo);
    try { localStorage.setItem("anomaly_crowd", String(want)); } catch (e) { /* storage unavailable */ }
    describeCrowd();
  }
  let seed = parseInt($("seed").value, 10);
  if (!Number.isFinite(seed) || $("seed").dataset.auto !== "0") {
    seed = Math.floor(Math.random() * 1e9);
    $("seed").value = seed; $("seed").dataset.auto = "1";
  }
  G.st = JSON.parse(G.game.new(seed));
  G.hist = [G.st.positions];
  G.prev = G.st.positions; G.tickAt = 0; G.tickDur = 1;
  G.dir = G.st.positions.map((_, i) => (i * 3) % 4); G.moving = G.st.positions.map(() => false);
  G.sel = -1; G.pending = null; G.previewTile = -1;
  if (MENU.open) closeMenu(false);
  G.practice = $("practice").checked;
  G.scored = !G.practice;
  G.peek = G.practice ? G.game.peek() : -1;
  $("overlay").hidden = true;
  $("btnPlay").disabled = false; $("btnStep").disabled = false;
  SND.start();  // inside the click handler, so the browser allows audio
  SND.setState(0, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  render();
}

function tick() {
  if (!G.st || G.st.done) return;
  const act = G.pending || { kind: "observe", arg: -1 };
  G.pending = null;
  const before = G.st.positions, nEvents = G.st.events.length;
  G.st = JSON.parse(G.game.step(act.kind, act.arg));
  G.hist.push(G.st.positions);
  G.prev = before;
  G.st.positions.forEach(([x, y], i) => {
    const dx = x - before[i][0], dy = y - before[i][1];
    G.moving[i] = dx !== 0 || dy !== 0;
    G.dir[i] = PX.dirOf(dx, dy, G.dir[i]);
  });
  G.tickAt = performance.now();
  G.tickDur = G.playing ? Math.min(600, Math.max(120, 700 / +$("speed").value)) : 220;
  // sound: public state only (tick, guesses, positions, public events)
  SND.setState(G.st.t, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  SND.steps(G.st.positions.map(([x], i) => [x, i]).filter((_, i) => G.moving[i]), G.geo.width, G.tickDur / 1000);
  G.st.events.slice(nEvents).forEach((e) => SND.event(e));
  if (G.st.done) { stop(); finish(); }
  render();
}

function play() {
  if (!G.st || G.st.done) return;
  G.playing = true; $("btnPlay").textContent = "❚❚ Pause"; SND.setPaused(false);
  const loop = () => { if (!G.playing) return; tick(); if (G.playing) G.timer = setTimeout(loop, 1000 / +$("speed").value); };
  G.timer = setTimeout(loop, 1000 / +$("speed").value);
}
function stop() { G.playing = false; clearTimeout(G.timer); $("btnPlay").textContent = "▶ Play"; SND.setPaused(true); }

/* queue an action for the next tick; when paused, take that tick right away */
function submit(kind, arg) {
  if (!G.st || G.st.done) return;
  G.pending = { kind, arg };
  if (!G.playing) tick(); else render();
}

function finish() {
  const r = G.st.reveal;
  const win = r.outcome !== "EXTRACTED";
  SND.end(win);
  if (G.scored) {
    const s = loadScore();
    s[r.outcome] = (s[r.outcome] || 0) + 1;
    try { localStorage.setItem(scoreKey(), JSON.stringify(s)); } catch (e) { /* storage unavailable */ }
  }
  renderScore();
  const why = { DETECTED: "You caught the Hider!", EXTRACTED: "The Hider completed its mission and escaped.",
    DEADLINE_MISSION_FAILED: "Time ran out before the Hider could escape." }[r.outcome];
  const rows = [["Hider", nameOf(r.hider_slot)], ["Mission", r.mission.map(PX.stationTitle).join(" → ")], ["Stations done", `${r.progress}/3`],
    ["Credited at ticks", r.credit_ticks.join(", ") || "—"], ["Ended", `tick ${r.tick}`]];
  say(win ? "You win" : "You lose",
    `<span class="${win ? "win" : "loss"}">${why}</span>` +
    `<table class="result-table">${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>` +
    (G.scored ? "" : "<span class='muted'>Practice game: not counted.</span>"), "Play again");
}

// separate record per crowd size and map (a new map is a new game; the 24x18 map keeps its original keys)
const scoreKey = () => {
  const map = `${G.geo.width}x${G.geo.height}`;
  return map === "24x18" ? `anomaly_score_npc${G.nNpc}` : `anomaly_score_${map}_npc${G.nNpc}`;
};
function loadScore() { try { return JSON.parse(localStorage.getItem(scoreKey()) || "{}"); } catch (e) { return {}; } }
function renderScore() {
  const s = loadScore();
  const w = (s.DETECTED || 0) + (s.DEADLINE_MISSION_FAILED || 0), l = s.EXTRACTED || 0;
  $("score").textContent = `${G.nNpc} NPCs: ` + (w + l ? `you ${w} – ${l} Hider  (caught ${s.DETECTED || 0}, timed out ${s.DEADLINE_MISSION_FAILED || 0})` : "no games yet");
}

/* ------------------------------------------------------------------ input */
$("btnNew").onclick = newGame;
const soundLabel = () => { $("btnSound").textContent = SND.on ? "🔊 Sound" : "🔇 Sound"; $("btnSound").classList.toggle("active", SND.on); };
$("btnSound").onclick = () => { SND.toggle(); soundLabel(); };
soundLabel();
$("ovBtn").onclick = newGame;
$("btnPlay").onclick = () => (G.playing ? stop() : play());
$("btnStep").onclick = () => { stop(); tick(); };
$("seed").oninput = () => { $("seed").dataset.auto = "0"; };
$("crowd").onchange = () => {
  if (G.st && !G.st.done && +$("crowd").value !== G.nNpc) $("hint").textContent = `Crowd size ${$("crowd").value} NPCs applies when you start a new game.`;
  else if (!G.st || G.st.done) newGame();
};
$("practice").onchange = () => { if (G.st && !G.st.done) { $("practice").checked = G.practice; $("hint").textContent = "Practice mode applies from the next game."; } };

function cellFromEvent(e) {
  const c = $("arena"), r = c.getBoundingClientRect();
  return [Math.floor((e.clientX - r.left) * (c.width / r.width) / G.cell), Math.floor((e.clientY - r.top) * (c.height / r.height) / G.cell)];
}
function tileOf([x, y]) {
  const [gc, gr] = G.geo.pulse_grid;
  const c = Math.min(gc - 1, Math.max(0, Math.floor(x / 4))), r = Math.min(gr - 1, Math.max(0, Math.floor(y / 3)));
  return gc * r + c;
}

/* ------------------------------------------------------------------ click menu: every action is chosen here */
const MENU = { open: false, resume: false, tile: -1 };

function openMenu(e) {
  const st = G.st;
  if (!st || st.done) return;
  const p = cellFromEvent(e);
  let dot = -1, bd = 1.6;  // nearest dot within ~1.5 cells (easier on touch screens)
  st.positions.forEach(([x, y], s) => { const d = Math.hypot(x - p[0], y - p[1]); if (d < bd) { bd = d; dot = s; } });
  if (dot >= 0) G.sel = dot;
  const tile = tileOf(dot >= 0 ? st.positions[dot] : p);
  MENU.tile = tile;
  if (!MENU.open) MENU.resume = G.playing;
  stop();
  const R = G.geo.rules, cleared = dot >= 0 && st.cleared.includes(dot);
  const pulseWhy = st.charges <= 0 ? "no charges left" : st.pulse_cd > 0 ? `cooldown ${st.pulse_cd}` : "";
  const items = [];
  if (dot >= 0) {
    items.push({ head: `<span class="chip" style="background:${slotColor(dot)}"></span> ${nameOf(dot)}${cleared ? " · cleared" : ""}` });
    items.push({ label: `Accuse ${nameOf(dot)}`, cls: "danger", kind: "accuse", arg: dot,
      why: cleared ? "already cleared" : st.guesses <= 0 ? "no guesses left" : "", note: `${st.guesses} ${st.guesses === 1 ? "guess" : "guesses"} left` });
    if (R.track) items.push({ label: `Track ${nameOf(dot)}`, kind: "track", arg: dot,
      why: st.tracked >= 0 ? "a track is running" : st.track_cd > 0 ? `cooldown ${st.track_cd}` : "", note: `${R.track_duration} ticks` });
  } else {
    items.push({ head: "Pulse this area" });
  }
  items.push({ label: "Push pulse here", kind: "push", arg: tile, why: pulseWhy, note: `${st.charges} left`, pulse: true });
  if (R.pull) items.push({ label: "Pull pulse here", kind: "pull", arg: tile, why: pulseWhy, note: `${st.charges} left`, pulse: true });
  items.push({ label: "Do nothing", kind: "close" });
  const m = $("menu");
  m.innerHTML = "";
  items.forEach((it) => {
    if (it.head) { const h = document.createElement("div"); h.className = "menu-head"; h.innerHTML = it.head; m.appendChild(h); return; }
    const b = document.createElement("button");
    b.className = "menu-item " + (it.cls || "");
    b.disabled = !!it.why;
    b.innerHTML = `<span>${it.label}</span><span class="menu-note">${it.why || it.note || ""}</span>`;
    if (it.pulse) {
      b.onmouseenter = () => { G.previewTile = tile; render(); };
      b.onmouseleave = () => { G.previewTile = -1; render(); };
    }
    b.onclick = (ev) => { ev.stopPropagation(); choose(it.kind, it.arg); };
    m.appendChild(b);
  });
  // place next to the click, kept inside the board
  const wrap = $("arena").parentElement.getBoundingClientRect();
  m.hidden = false;
  const mw = m.offsetWidth, mh = m.offsetHeight;
  let x = e.clientX - wrap.left + 14, y = e.clientY - wrap.top + 14;
  if (x + mw > wrap.width - 4) x = e.clientX - wrap.left - mw - 14;
  if (y + mh > wrap.height - 4) y = Math.max(4, wrap.height - mh - 4);
  m.style.left = Math.max(4, x) + "px"; m.style.top = Math.max(4, y) + "px";
  MENU.open = true;
  G.previewTile = dot < 0 ? tile : -1;
  render();
}

function closeMenu(resume) {
  if (!MENU.open) return;
  $("menu").hidden = true;
  MENU.open = false;
  G.previewTile = -1;
  if (resume && MENU.resume) play();
  render();
}

function choose(kind, arg) {
  const resume = MENU.resume;
  MENU.resume = false;
  closeMenu(false);
  if (kind !== "close") submit(kind, arg);  // paused -> the tick happens now
  if (resume && G.st && !G.st.done) play();
}

$("arena").addEventListener("click", (e) => { e.stopPropagation(); openMenu(e); });
document.addEventListener("click", (e) => {  // click outside closes the menu (a toolbar button handles play itself)
  if (MENU.open && !$("menu").contains(e.target)) closeMenu(!e.target.closest("button"));
});
document.addEventListener("keydown", (e) => {  // Space = play / pause, M = sound on / off
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === " ") { e.preventDefault(); if (MENU.open) closeMenu(false); $("btnPlay").click(); }
  if (e.key === "m" || e.key === "M") $("btnSound").click();
});

/* ------------------------------------------------------------------ drawing */
/* 8 validated categorical hues for dots 0-7; dots 8+ are neutral grey (their name badge tells them apart) */
const slotColor = (s) => (s < 8 ? css(`--slot-${s + 1}`) : css("--dot-extra"));

function render() {
  const st = G.st, geo = G.geo;
  if (!st) return;
  const c = $("arena"), ctx = c.getContext("2d"), cs = G.cell, k = G.hist.length - 1;
  const cleared = new Set(st.cleared);
  const now = performance.now();
  const f = Math.min(1, Math.max(0, (now - G.tickAt) / G.tickDur));  // glide progress between ticks
  const at = (i) => [G.prev[i][0] + (st.positions[i][0] - G.prev[i][0]) * f, G.prev[i][1] + (st.positions[i][1] - G.prev[i][1]) * f];
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(G.scene, 0, 0, c.width, c.height);
  const reveal = st.done ? st.reveal : null;
  const mission = reveal ? reveal.mission : [];
  Object.entries(geo.stations).forEach(([n, [x, y]]) => {  // crisp station names (+ mission order after the reveal)
    const mi = mission.indexOf(n);
    ctx.font = `700 ${cs * 0.27}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    const label = (mi >= 0 ? `${mi + 1}. ` : "") + PX.stationTitle(n);
    const w = ctx.measureText(label).width + 8, h = cs * 0.34;
    const lx = Math.min(Math.max((x + .5) * cs, w / 2 + 2), c.width - w / 2 - 2), ly = Math.max(h + 1, y * cs - cs * 0.2);
    ctx.fillStyle = mi >= 0 ? "rgba(242,166,0,0.92)" : "rgba(28,28,34,0.72)"; rr(ctx, lx - w / 2, ly - h, w, h, 5); ctx.fill();
    ctx.fillStyle = mi >= 0 ? "#1c1c22" : "#fff4cc"; ctx.fillText(label, lx, ly - 1);
  });
  // pulse area preview (while the click menu offers a pulse)
  if (G.previewTile >= 0) {
    const [px, py] = geo.pulse_centers[G.previewTile], r = geo.pulse_radius;
    ctx.fillStyle = css("--pulse"); ctx.globalAlpha = 0.12;
    ctx.fillRect((px - r) * cs, (py - r) * cs, (2 * r + 1) * cs, (2 * r + 1) * cs);
    ctx.globalAlpha = 1; ctx.strokeStyle = css("--pulse"); ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
    ctx.strokeRect((px - r) * cs, (py - r) * cs, (2 * r + 1) * cs, (2 * r + 1) * cs); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc((px + .5) * cs, (py + .5) * cs, 6, 0, 2 * Math.PI); ctx.fill();
  }
  // pulse rings for 4 ticks after each pulse
  st.events.filter((e) => e.type === "pulse").forEach((p) => {
    const age = k - p.t;
    if (age < 1 || age > 4) return;
    const [px, py] = geo.pulse_centers[p.center], r = geo.pulse_radius, pull = p.mode === "pull";
    ctx.globalAlpha = 1 - (age - 1) / 4; ctx.strokeStyle = css("--pulse"); ctx.lineWidth = 3;
    ctx.setLineDash(pull ? [2, 4] : [6, 4]);
    ctx.strokeRect((px - r) * cs, (py - r) * cs, (2 * r + 1) * cs, (2 * r + 1) * cs); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc((px + .5) * cs, (py + .5) * cs, pull ? cs * (4.2 - age * 0.9) : cs * (0.6 + age * 0.9), 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = css("--pulse"); ctx.font = `700 ${cs * 0.3}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(pull ? "PULL" : "PUSH", (px + .5) * cs, (py + .5) * cs); ctx.globalAlpha = 1;
  });
  const trail = (slot, from, color, width, alpha, dash, path) => {
    const pts = path || G.hist.slice(from).map((f) => f[slot]);
    if (pts.length < 2) return;
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.setLineDash(dash || []);
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo((x + .5) * cs, (y + .5) * cs) : ctx.moveTo((x + .5) * cs, (y + .5) * cs)));
    ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]);
  };
  const lastTrack = st.events.filter((e) => e.type === "track").pop();
  const hiderSlot = reveal ? reveal.hider_slot : G.peek;
  if (reveal) trail(reveal.hider_slot, 0, css("--text-primary"), 2, 0.75, [5, 4], reveal.path);
  else if (G.peek >= 0) trail(G.peek, 0, css("--text-primary"), 2, 0.5, [5, 4]);
  if (st.tracked >= 0 && lastTrack) trail(st.tracked, lastTrack.t, slotColor(st.tracked), 4, 0.9);
  if (G.sel >= 0) trail(G.sel, Math.max(0, k - TRAIL), slotColor(G.sel), 2.5, 0.75);
  const order = st.positions.map((_, i) => i).sort((p, q) => at(p)[1] - at(q)[1]);  // draw back-to-front
  order.forEach((s) => {
    const [fx, fy] = at(s);
    const cx = (fx + .5) * cs, cy = (fy + .5) * cs, r = cs * 0.34, cl = cleared.has(s);
    const frame = G.moving[s] && f < 1 ? 1 + (Math.floor(f * 4) % 2) : 0;
    const sx = Math.round(fx * PX.P) * (cs / PX.P), sy = Math.round(fy * PX.P) * (cs / PX.P);
    ctx.fillStyle = "rgba(20,15,10,0.28)";  // ground shadow
    ctx.beginPath(); ctx.ellipse(cx + 2, cy + cs * 0.3, cs * 0.3, cs * 0.12, 0, 0, 2 * Math.PI); ctx.fill();
    ctx.globalAlpha = cl ? 0.55 : 1;
    ctx.drawImage(PX.runner(s, slotColor(s), G.dir[s], frame, cl), sx, sy, cs, cs);
    ctx.globalAlpha = 1;
    // name badge: the initial (unique), full name in menus and events
    const bx = Math.min(cx + cs * 0.22, c.width - cs * 0.44), by = Math.max(2, cy - cs * 0.62);
    ctx.fillStyle = cl ? "#6b6b6b" : "#1c1c22"; rr(ctx, bx, by, cs * 0.42, cs * 0.34, 4); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.font = `800 ${cs * 0.26}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(nameOf(s)[0], bx + cs * 0.21, by + cs * 0.18);
    if (cl) {
      ctx.strokeStyle = "#c93a3b"; ctx.lineWidth = 3; ctx.beginPath();
      ctx.moveTo(cx - r * .7, cy - r * .7); ctx.lineTo(cx + r * .7, cy + r * .7); ctx.moveTo(cx + r * .7, cy - r * .7); ctx.lineTo(cx - r * .7, cy + r * .7); ctx.stroke();
    }
    if (st.tracked === s && lastTrack) {
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 2; ctx.setLineDash([3, 3]);
      ctx.strokeRect(cx - r - 6, cy - r - 6, 2 * r + 12, 2 * r + 12); ctx.setLineDash([]);
      ctx.fillStyle = css("--text-primary"); ctx.font = `700 ${cs * 0.26}px system-ui`; ctx.textBaseline = "bottom";
      ctx.fillText(`TRACK ${lastTrack.t + geo.rules.track_duration - k + 1}`, cx, cy - r - 8);
    }
    if (s === hiderSlot) {
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(cx, cy, r + 5, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = css("--text-primary"); ctx.beginPath(); ctx.arc(cx + r + 4, cy - r - 4, cs * 0.17, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = css("--surface-1"); ctx.font = `800 ${cs * 0.22}px system-ui`; ctx.textBaseline = "middle"; ctx.fillText("★", cx + r + 4, cy - r - 3);  // not "H": that is a runner initial
    }
    if (s === G.sel) { ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(cx, cy, r + 9, 0, 2 * Math.PI); ctx.stroke(); }
  });
  renderPanel();
}

function renderPanel() {
  const st = G.st, R = G.geo.rules, live = !st.done;
  $("hTick").textContent = `${st.t}/${R.horizon}`;
  $("hGuess").textContent = st.guesses;
  $("hCharge").textContent = st.charges;
  $("hPcd").textContent = st.pulse_cd;
  $("hTcd").textContent = st.tracked >= 0 ? "on" : st.track_cd;
  $("selInfo").innerHTML = G.sel >= 0
    ? `<span class="chip" style="background:${slotColor(G.sel)}"></span> ${nameOf(G.sel)}${st.cleared.includes(G.sel) ? " (cleared)" : ""} · trail = last ${TRAIL} ticks`
    : "Click a runner (or empty ground) to see what you can do.";
  $("pending").textContent = G.pending ? `Queued for next tick: ${G.pending.kind} ${G.pending.arg}` : "";
  $("hint").textContent = G.practice && live ? "Practice game: the Hider is marked. Not counted in your score." : "Click a runner or the ground: a menu shows every action. Space = play / pause.";
  const ol = $("events");
  ol.innerHTML = st.events.length ? "" : "<li class='muted'>nothing yet</li>";
  st.events.forEach((e) => {
    const li = document.createElement("li");
    li.textContent = `t=${e.t}: ` + (e.type === "pulse" ? `${(e.mode || "push")} pulse near the ${nearStation(e.center)}`
      : e.type === "track" ? `tracking ${nameOf(e.slot)}` : e.type === "accuse_wrong" ? `accused ${nameOf(e.slot)}: wrong` : `accused ${nameOf(e.slot)}: CORRECT`);
    ol.appendChild(li);
  });
}

function nearStation(center) {  // public: pulse centre -> closest station name
  const [px, py] = G.geo.pulse_centers[center];
  let best = "", bd = 1e9;
  Object.entries(G.geo.stations).forEach(([n, [x, y]]) => { const d = Math.hypot(x - px, y - py); if (d < bd) { bd = d; best = n; } });
  return PX.stationTitle(best);
}

function rr(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

/* ?autotest: play one game with random legal actions and report in the title (used by the local smoke test) */
function autotest() {
  $("seed").value = 12345; $("seed").dataset.auto = "0";
  newGame();
  G.scored = false;
  let n = 0;
  while (!G.st.done && n < 400) {
    const st = G.st, r = Math.random();
    if (st.can.pulse && r < 0.03) submit(r < 0.015 ? "push" : "pull", Math.floor(Math.random() * 36));
    else if (st.can.track && r < 0.06) submit("track", Math.floor(Math.random() * G.st.positions.length));
    else if (st.can.accuse && st.t > 100 && r < 0.08) submit("accuse", Math.floor(Math.random() * G.st.positions.length));
    else tick();
    n++;
  }
  document.title = `AUTOTEST ${G.st.done ? "OK" : "INCOMPLETE"} ${G.st.reveal ? G.st.reveal.outcome : ""} t=${G.st.t} events=${G.st.events.length}`;
}

/* redraw every frame while runners glide between ticks */
function animate() {
  if (G.st && G.scene && performance.now() - G.tickAt < G.tickDur + 40) render();
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

boot();
