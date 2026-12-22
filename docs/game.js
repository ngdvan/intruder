import {createView} from "./view.js?v=20";
import * as audio from "./audio.js?v=15";
import {career,createCaseReport} from "./casebook.js?v=22";
import {createPlaza,stationTitle,THEMES} from "./plaza.js?v=17";
import * as fx from "./effects.js?v=15";
import * as plog from "./playlog.js?v=20";
/* ANOMALY play page. Play as the Detector against the trained RL Hider, or as the Hider against the trained Detector.
   The simulator runs in Pyodide (same Python rules as training); both networks run in NumPy from exported weights. */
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
  pending: null, target: -1, hoverPulse: false, scored: true, ready: false,
};
if (new URLSearchParams(location.search).has("debug")) window.__G = G;  // browser tests only

/* Time of the last commit to docs/ (the web game), from the public GitHub API. Cosmetic: silent on failure. */
fetch("https://api.github.com/repos/ngdvan/intruder/commits?path=docs&per_page=1")
  .then(r => r.ok ? r.json() : Promise.reject(r.status))
  .then(([c]) => {
    const d = new Date(c.commit.committer.date), el = $("updated");
    el.textContent = "Updated " + d.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    el.title = `Last commit to the web game: ${c.sha.slice(0, 7)} · ${d.toISOString()}`;
  }).catch(() => {});

// Rotate only at the display boundary. History, policy inputs and logs remain in world cells.
const displayCell=([x,y])=>[y,G.geo.width-1-x];
function landscape(geo){
  return {...geo,width:geo.height,height:geo.width,walls:geo.walls.map(displayCell),
    stations:Object.fromEntries(Object.entries(geo.stations).map(([id,p])=>[id,displayCell(p)])),
    pulse_centers:geo.pulse_centers.map(displayCell)};
}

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
    G.options = await (await fetch("rules.json")).json();
    py.FS.writeFile("/home/pyodide/plaza_game.py",await (await fetch("plaza_game.py")).text());
    py.globals.set("variant",JSON.stringify(G.options));
    const cfgText = await (await fetch("model/config.json")).text();
    const weights = new Uint8Array(await (await fetch("model/hider.npz")).arrayBuffer());
    // AI Detector for "play as Hider" (optional: older exports have none)
    const detW = meta.detector ? new Uint8Array(await (await fetch("model/detector.npz")).arrayBuffer()) : null;
    py.globals.set("cfg_text", cfgText);
    py.globals.set("weights_js", weights);
    py.globals.set("det_js", detW);
    await py.runPythonAsync(`
import sys, json
sys.path.insert(0, "/home/pyodide")
from plaza_game import PlazaGame
game = PlazaGame(json.loads(cfg_text), weights_js.to_py().tobytes(), json.loads(variant),
                 det_js.to_py().tobytes() if det_js is not None else None)
`);
    G.py = py;
    G.game = py.globals.get("game");
    G.meta = meta;
    G.canHide = !!meta.detector;
    $("role").querySelector("option[value=hider]").disabled = !G.canHide;
    $("role").value = savedRole();
    $("tester").value = plog.tester();
    plog.probeServer().then(logStatus);
    G.nNpc = savedCrowd();
    $("crowd").value = String(G.nNpc);
    G.geo = JSON.parse(G.game.configure(G.nNpc));
    G.display=landscape(G.geo);

    G.trained = meta.trained_dots || [5];
    const c = $("arena");
    G.cell = 60;
    say("City Plaza", "Preparing the 3D scene…");
    const opening=openingScene();
    G.theme=opening.theme;
    setLighting(opening.night);

    $("map").replaceChildren(...Object.entries(THEMES).map(([id, t]) => new Option(t.name, id)));
    $("map").value = G.theme;
    try {
      G.scene = await createPlaza(G.display,G.cell,G.theme);
    } catch (error) {
      if(G.theme==="city")throw error;
      console.warn("Opening map unavailable, using City Plaza",error);
      G.theme=$("map").value="city";
      G.scene=await createPlaza(G.display,G.cell,G.theme);
    }
    describeCrowd();
    $("mapName").textContent = G.scene.name.toUpperCase();
    G.view=createView(c,$("minimap"),G.cell,render);
    function fit(){
      G.view.fit(G.display);
      if(G.st)render();
    }
    G.fit=fit;
    fit();
    window.addEventListener("resize",fit);
    const dm = meta.detector;
    $("about").innerHTML = `Hider: PPO + league self-play, ${meta.ticks.toLocaleString()} training ticks, ` +
      `${meta.params.toLocaleString()} weights (NumPy port verified against PyTorch, max logit diff ${meta.verify_max_logit_diff.toExponential(1)}). ` +
      (dm ? `Detector: ${dm.frozen && dm.frozen.includes("hider") ? "best response to this Hider" : "league self-play"}, ` +
            `${dm.ticks.toLocaleString()} training ticks, ${dm.params.toLocaleString()} weights (max prob diff ${dm.verify_max_prob_diff.toExponential(1)}). ` : "") +
      `Plaza variant · Your last incorrect guess ends the case. ` +
      `3D assets by <a href="https://kenney.nl">Kenney</a> (CC0). ` +
      `<a href="https://github.com/ngdvan/intruder">Source</a>.`;
    G.ready = true;
    career();
    if (new URLSearchParams(location.search).has("autotest")) await autotest();
    else await newGame();
  } catch (e) {
    console.error(e);
    say("Could not start", "Loading failed. " + e.message);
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

// Shift the second pass by three so every theme gets both lighting modes.
const rotation=["city","harbor","winter","haunted","castle","space",
                "haunted","castle","space","city","harbor","winter"];
const sceneKey="anomaly_next_scene";
function nextScene(){
  const index=rotation.findIndex((id,i)=>id===G.theme && Boolean(i%2)===G.night);
  return {theme:rotation[(index+1)%rotation.length],night:!G.night};
}
function openingScene(){
  const params=new URLSearchParams(location.search);
  const theme=params.get("map");
  if(Object.hasOwn(THEMES,theme))return {theme,night:false};
  if(!params.has("autotest")){
    try {
      const saved=JSON.parse(localStorage.getItem(sceneKey));
      if(saved && Object.hasOwn(THEMES,saved.theme) && typeof saved.night==="boolean")return saved;
    } catch { /* Storage unavailable. Rotate in memory. */ }
  }
  return {theme:"city",night:false};
}
function saveNextScene(){
  if(new URLSearchParams(location.search).has("autotest"))return;
  try { localStorage.setItem(sceneKey,JSON.stringify(nextScene())); } catch {}
}
function setLighting(night){
  G.night=night;
  $("night").textContent=night?"Day view":"Night view";
}
async function switchTheme(id, starting=false) {
  if (!G.ready || G.loading || !Object.hasOwn(THEMES,id) || id===G.theme || fx.aiming()) {
    $("map").value=G.theme;
    return;
  }
  G.loading=true;
  document.querySelector("main").inert=true;
  const resume = G.playing;
  stop();
  $("map").disabled = true;
  say("Loading map…", THEMES[id].name);
  try {
    G.scene = await createPlaza(G.display, G.cell, id);
    G.theme = id;
    if(!starting)saveNextScene();
  } catch (e) {
    console.error(e);
    notify("Could not load " + THEMES[id].name);
  }
  document.querySelector("main").inert=false;
  G.loading=false;
  $("map").disabled = false; $("map").value = G.theme;
  $("mapName").textContent = G.scene.name.toUpperCase();
  describeCrowd();
  if(starting)return;
  G.fit();

  $("overlay").hidden = !!G.st;
  G.panelState = null;
  render();
  if (resume && G.st && !G.st.done) play();
}
$("map").onchange = () => { plog.input("map", { map: $("map").value }, G.st && G.st.t); switchTheme($("map").value); };

/* Role: which side the human plays. ?role=hider in the URL picks it for playtests. */
function savedRole() {
  const url = new URLSearchParams(location.search).get("role");
  let r = url;
  if (!r) try { r = localStorage.getItem("anomaly_role"); } catch (e) { /* storage unavailable */ }
  return r === "hider" && G.canHide ? "hider" : "detector";
}
const hiderMode = () => G.role === "hider";
$("role").onchange = () => {
  try { localStorage.setItem("anomaly_role", $("role").value); } catch (e) { /* storage unavailable */ }
  plog.input("role", { role: $("role").value });
  newGame();
};
function logStatus() {
  const n = plog.stored().length;
  $("logStatus").textContent = (plog.serverMode() ? "Playtest server: every case is saved to anomaly/runs/playtests/. " : "") +
    `${n} ${n === 1 ? "case" : "cases"} kept in this browser.`;
}
$("tester").onchange = () => { plog.setTester($("tester").value.trim()); logStatus(); };
$("logDl").onclick = () => { const n = plog.download(); notify(n ? `Downloaded ${n} play logs` : "No play logs yet"); };
$("logClear").onclick = () => { if (confirm("Delete the play logs kept in this browser?")) { plog.clear(); logStatus(); } };

/* Playlog setup block: everything needed to understand (and replay) a case. */
function logSetup(seed) {
  const g = G.geo;
  return {
    page: "v16", role: G.role, map: G.theme, n_npc: G.nNpc, n_dots: G.st.positions.length, seed, daily: G.daily,
    rules: { ...g.rules, variant: G.options },
    models: { hider: { checkpoint: G.meta.checkpoint, ticks: G.meta.ticks, iteration: G.meta.iteration },
              detector: G.meta.detector ? { checkpoint: G.meta.detector.checkpoint, ticks: G.meta.detector.ticks, iteration: G.meta.detector.iteration } : null },
    geometry: { width: g.width, height: g.height, walls: g.walls, stations: g.stations, pulse_centers: g.pulse_centers, pulse_radius: g.pulse_radius },
    ui: { speed: +$("speed").value, night: !!G.night, full: document.body.classList.contains("full") },
    initial: { positions: G.st.positions, me: G.st.me || null },
  };
}

function describeCrowd() {
  const n = G.nNpc;
  $("nDots").textContent = n + 1;
  $("nNpc").textContent = n;
  const g = G.geo.rules.guesses;
  $("nGuess").textContent = `${g} ${g === 1 ? "guess" : "guesses"}`;
  $("chance").textContent = Math.round(100 * g / (n + 1));
  $("stationList").textContent = Object.keys(G.geo.stations).map(stationTitle).join(", ");
  $("pulseR").textContent = G.geo.pulse_radius;
  $("dwellN").textContent = G.geo.rules.dwell_required;
  $("extractN").textContent = G.geo.rules.extraction_ticks;
  career();
  const tr = G.trained || [5];
  $("crowdNote").textContent = tr.includes(n + 1) ? "" :
    ` The Hider was trained with ${tr.map((d) => d - 1).join(", ")} NPCs; with ${n} it plays the same policy on an untrained crowd size.`;
}

async function newGame(daily=false) {
  if (!G.ready || G.loading || fx.aiming()) return;
  fx.resetEffects();
  G.cursor=null; G.revealAt=-Infinity; G.replaying=false; G.daily=daily===true?new Date().toISOString().slice(0,10):null;
  if(G.daily)$("crowd").value="4";
  clearTimeout(G.reportTimer);
  clearTimeout(G.messageTimer);
  $("banner").hidden=true;
  $("dossier").close();
  $("report").hidden=true;
  $("live").hidden=$("reviewPlay").hidden=true;
  $("btnNew").disabled=false;
  $("daily").disabled=false;
  stop();
  if(G.st){
    const next=nextScene();
    await switchTheme(next.theme,true);
    setLighting(next.night);
  }
  const want = parseInt($("crowd").value, 10);
  if (want !== G.nNpc) {  // crowd size changes take effect at a new game
    G.nNpc = want;
    G.geo = JSON.parse(G.game.configure(want));

    try { localStorage.setItem("anomaly_crowd", String(want)); } catch (e) { /* storage unavailable */ }
    describeCrowd();
  }
  let seed = parseInt($("seed").value, 10);
  if (!Number.isFinite(seed) || $("seed").dataset.auto !== "0") {
    seed = Math.floor(Math.random() * 1e9);
    $("seed").value = seed; $("seed").dataset.auto = "1";
  }
  if(G.daily){
    seed=Number(G.daily.replaceAll("-",""));
    $("seed").value=seed;
    $("seed").dataset.auto="1";
  }
  G.seed=seed;
  G.role = $("role").value === "hider" && G.canHide ? "hider" : "detector";
  document.body.dataset.role = G.role;
  G.game.set_role(G.role);
  G.st = JSON.parse(G.game.new(seed));
  G.view.reset(G.display);
  G.frames=[G.st];
  G.hist = [G.st.positions];
  G.prev = G.st.positions; G.tickAt = 0; G.tickDur = 1;
  G.dir = G.st.positions.map((_, i) => (i % 3 - 1)*.5); G.moving = G.st.positions.map(() => false);
  G.face = G.dir.slice(); G.walkW = G.dir.map(() => 0); G.odo = G.dir.map(() => 0); G.drawn = null; G.chatCache = []; G.lastDraw = 0; G.speech = [];
  G.sel = hiderMode() ? G.st.me.slot : -1; G.pending = null;
  G.target=-1; G.hoverPulse=false; G.goal=null; G.step=null;
  saveNextScene();
  plog.start(logSetup(seed));
  G.scored = true;
  report.reset();
  timeline();
  if(G.daily)notify("Daily case · "+G.daily+" UTC");
  else if(hiderMode())notify("You are "+nameOf(G.st.me.slot)+" · mission: "+G.st.me.mission.map(stationTitle).join(" → "),3200);
  $("overlay").hidden = true;
  $("btnPlay").disabled = $("btnStep").disabled = $("aPlay").disabled = false;
  G.audioStarted = false;
  SND.setState(0, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  render();
}

function tick() {
  if (!G.st || G.st.done || G.cursor!=null || fx.aiming()) return;
  const act = G.pending || { kind: "observe", arg: -1 };
  G.pending = null;
  const before = G.st.positions, nEvents = G.st.events.length, t = G.st.t;
  let human;
  if (hiderMode()) {
    const m = nextMove();
    human = { move: m, goal: G.goal, keyed: G.step != null };
    G.step = null;
    G.st = JSON.parse(G.game.move(m));
  } else {
    human = { kind: act.kind, arg: act.arg };
    G.st = JSON.parse(G.game.step(act.kind, act.arg));
  }
  plog.tick({ t, human, ai: G.st.ai || null, positions: G.st.positions, events: G.st.events.slice(nEvents),
              me: G.st.me ? { progress: G.st.me.progress, dwell: G.st.me.dwell, extract_left: G.st.me.extract_left } : undefined });
  G.hist.push(G.st.positions);
  G.frames.push(G.st);

  timeline();
  G.prev = G.drawn && G.drawnK === G.frames.length - 2 && G.drawn.length === before.length ? G.drawn : before;
  G.st.positions.forEach(([x, y], i) => {
    const dx = x - before[i][0], dy = y - before[i][1];
    G.moving[i] = dx !== 0 || dy !== 0;
    if (dx || dy) G.dir[i] = Math.atan2(dx,dy);
  });
  G.tickAt = performance.now();
  // Visual only: while playing, a move lasts the whole tick interval, so runners walk without stop-and-go.
  G.tickDur = G.playing ? 1000 / +$("speed").value : 260;
  fx.arrivals(G.geo.stations,before,G.st.positions,G.tickAt + G.tickDur);
  // sound: public state only (tick, guesses, positions, public events)
  SND.setState(G.st.t, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  SND.steps(G.st.positions.map(([,y], i) => [y, i]).filter((_, i) => G.moving[i]), G.display.width, G.tickDur / 1000);
  G.st.events.slice(nEvents).forEach((e) => SND.event(e));
  if (G.st.done) { stop(); finish(); }
  else if (hiderMode()) announceAI(G.st.events.slice(nEvents));
  else if (act.kind==="accuse") notify(nameOf(act.arg)+" cleared · "+G.st.guesses+" left");
  render();
}

function play() {
  if (!G.st || G.st.done || fx.aiming() || G.cursor!=null || G.playing) return;
  if (!G.audioStarted) { SND.start(); G.audioStarted = true; }
  SND.setState(G.st.t,G.geo.rules.horizon,G.st.guesses,G.geo.rules.guesses);
  audio.pressure(G.st.guesses===1);
  G.playing = true; $("btnPlay").textContent = "❚❚ Pause"; playIcon(); SND.setPaused(false);
  plog.input("play", {}, G.st.t);
  const loop = () => { if (!G.playing) return; tick(); if (G.playing) G.timer = setTimeout(loop, 1000 / +$("speed").value); };
  G.timer = setTimeout(loop, 1000 / +$("speed").value);
}
function stop() { if (G.playing) plog.input("pause", {}, G.st && G.st.t); audio.pressure(false); G.playing = false; clearTimeout(G.timer); $("btnPlay").textContent = "▶ Play"; playIcon(); SND.setPaused(true); }
function playIcon() { $("aPlay").classList.toggle("on", G.playing); $("aPlay").querySelector("span").textContent = G.playing ? "Pause" : "Play"; }

/* queue an action for the next tick; when paused, take that tick right away */
function submit(kind, arg) {
  if (!G.st || G.st.done) return;
  G.pending = { kind, arg };
  if (!G.playing) tick(); else render();
}

function notify(text,ms=2100) {
  clearTimeout(G.messageTimer);
  $("banner").textContent=text;
  $("banner").hidden=false;
  G.messageTimer=setTimeout(()=>$("banner").hidden=true,ms);
}

const report=createCaseReport(G,nameOf);

function finish() {
  const {won,title}=hiderMode()?hiderReport():report.finish();
  const r=G.st.reveal;
  plog.end({ status: "finished", won, title, terminal: { tick: r.tick, outcome: r.outcome, payoff: r.payoff },
             revelation: { hider_slot: r.hider_slot, mission: r.mission, progress: r.progress, credit_ticks: r.credit_ticks, t_c: r.t_c, path: r.path } });
  logStatus();
  SND.end(won);
  $("btnPlay").disabled=$("btnStep").disabled=$("aPlay").disabled=true;
  $("report").hidden=false;
  $("rewind").textContent="Replay";
  G.revealAt=performance.now();
  notify(hiderMode()?title:title+" · "+nameOf(G.st.reveal.hider_slot),1650);
  if(G.scored)G.reportTimer=setTimeout(showReport,1650);
}
function showReport() {
  clearTimeout(G.reportTimer);
  G.replaying=false;
  G.revealAt=-Infinity;
  timeline();render();
  if(!$("dossier").open)$("dossier").showModal();
}
function timeline() {
  const last=G.frames.length-1, review=G.cursor!=null;
  $("timeline").max=last;
  $("timeline").min=G.st.done?0:Math.max(0,last-G.options.rewind_ticks);
  $("timeline").value=review?G.cursor:last;
  $("timeline").disabled=$("rewind").disabled=!last||fx.aiming();
  $("rewind").textContent=G.st.done?"Replay":"↶ "+(last===1?"1 tick":Math.min(G.options.rewind_ticks,last)+" ticks");
  $("live").hidden=!review;
  $("live").textContent=G.st.done?"End":"Live";
  $("reviewPlay").hidden=!review;
  $("reviewPlay").textContent=G.replaying?"Pause":"▶ Review";
  $("btnPlay").disabled=$("btnStep").disabled=$("aPlay").disabled=review||G.st.done||fx.aiming();
  updateBar();
}
function review(frame, playing=false){
  if (!G.st||fx.aiming())return;
  clearTimeout(G.reportTimer);
  stop();
  fx.resetEffects();
  $("banner").hidden=true;
  G.cursor=frame;
  plog.input("review", { frame, playing }, G.st.t);
  G.speech=[];
  G.replaying=playing;
  G.frameTime=performance.now();
  G.revealAt=-Infinity;
  G.tickAt=-Infinity;
  timeline();render();
}
$("rewind").onclick=()=>review(+$("timeline").min,true);
$("reviewPlay").onclick=()=>review(G.cursor===G.frames.length-1?+$("timeline").min:G.cursor,!G.replaying);
$("live").onclick=()=>review(null);
$("timeline").oninput=()=>review(+$("timeline").value);
$("report").onclick=showReport;
$("replay").onclick=()=>{ $("dossier").close();review(0,true); };
$("again").onclick=()=>newGame();
$("daily").onclick=()=>newGame(true);
$("night").onclick=()=>{
  setLighting(!G.night);
  if(G.st)saveNextScene();
  if(G.st)render();
};

/* ------------------------------------------------------------------ input */
$("btnNew").onclick = newGame;
const soundLabel = () => { $("btnSound").textContent = SND.on ? "🔊 Sound" : "🔇 Sound"; $("btnSound").classList.toggle("active", SND.on); };
$("btnSound").onclick = () => { SND.toggle(); audio.mute(); soundLabel(); plog.input("sound", { on: SND.on }, G.st && G.st.t); };
$("speed").addEventListener("change", () => plog.input("speed", { speed: +$("speed").value }, G.st && G.st.t));
soundLabel();
$("ovBtn").onclick = newGame;
$("btnPlay").onclick = () => (G.playing ? stop() : play());
$("btnStep").onclick = () => { stop(); tick(); };
$("seed").oninput = () => { $("seed").dataset.auto = "0"; };
$("crowd").onchange = () => {
  if (G.st && !G.st.done && +$("crowd").value !== G.nNpc) $("hint").textContent = `Crowd size ${$("crowd").value} NPCs applies when you start a new game.`;
  else if (!G.st || G.st.done) newGame();
};
function cellFromEvent(e) {
  const [u,v]=G.view.point(e).map(Math.floor);
  return [G.geo.width-1-v,u];
}
function tileOf([x, y]) {
  const distances = G.geo.pulse_centers.map(([px,py]) => (px-x)**2+(py-y)**2);
  return distances.indexOf(Math.min(...distances));
}

/* ------------------------------------------------------------------ selection + action bar (no pop-up menu) */
/* Tap a runner: it becomes the target for Accuse / Track, and a pulse hits the area around it.
   Tap the ground: aim a pulse there (tap again to clear). The game keeps running. */
function pick(e) {
  if (fx.aiming() || G.cursor!=null || !G.st || G.st.done) return;
  const p = cellFromEvent(e), st = G.st;
  const outside = p[0]<0||p[1]<0||p[0]>=G.geo.width||p[1]>=G.geo.height;
  if (hiderMode()) return outside ? undefined : hiderPick(p);
  // Hit-test in display space against the drawn body (feet at row+0.89, head ~1.05 rows above), not the ground cell.
  let dot = -1, bd = e.pointerType === "mouse" ? 0.75 : 1.1;
  const [u, v] = G.view.point(e);
  (G.drawn || st.positions).map(displayCell).forEach(([x, y], s) => {
    const dy = v < y - .16 ? v - (y - .16) : v > y + .89 ? v - (y + .89) : 0;
    const d = Math.hypot(u - (x + .5), dy * 1.4);
    if (d < bd) { bd = d; dot = s; }
  });
  if (dot < 0 && outside) return;
  if (dot >= 0) { G.view.follow(); G.sel = dot; G.target = -1; }
  else { const t = tileOf(p); G.sel = -1; G.target = G.target === t ? -1 : t; }
  plog.input(dot >= 0 ? "select" : "aim", dot >= 0 ? { slot: dot } : { tile: G.target, cell: p }, st.t);
  updateBar(); render();
}
const pulseTile = () => !G.st ? -1 : G.sel >= 0 ? tileOf(G.st.positions[G.sel]) : G.target;

function actionState() {
  const st = G.st, R = G.geo.rules, off = !st || st.done || G.cursor!=null || fx.aiming();
  const sel = G.sel, cleared = sel >= 0 && st && st.cleared.includes(sel), tile = pulseTile();
  const pulseWhy = st.charges <= 0 ? "No pulse charges left" : st.pulse_cd > 0 ? `Pulse cooldown ${st.pulse_cd}` : tile < 0 ? "Tap a runner or the ground first" : "";
  return {
    accuse: { why: off ? "-" : st.guesses <= 0 ? "No guesses left" : sel < 0 ? "Tap a runner first" : cleared ? `${nameOf(sel)} is already cleared` : "",
              badge: st ? String(st.guesses) : "", cd: false, ok: `Accuse ${nameOf(sel)} · ${st.guesses} ${st.guesses === 1 ? "guess" : "guesses"} left` },
    track:  { why: off ? "-" : !R.track ? "Not available" : st.tracked >= 0 ? "A track is running" : st.track_cd > 0 ? `Track cooldown ${st.track_cd}` : sel < 0 ? "Tap a runner first" : "",
              badge: st.tracked >= 0 ? "on" : st.track_cd > 0 ? String(st.track_cd) : "", cd: st.track_cd > 0, ok: `Track ${nameOf(sel)} for ${R.track_duration} ticks` },
    push:   { why: off ? "-" : pulseWhy, badge: st.pulse_cd > 0 ? String(st.pulse_cd) : String(st.charges), cd: st.pulse_cd > 0, ok: `Push pulse · ${st.charges} left` },
    pull:   { why: off ? "-" : !R.pull ? "Not available" : pulseWhy, badge: st.pulse_cd > 0 ? String(st.pulse_cd) : String(st.charges), cd: st.pulse_cd > 0, ok: `Pull pulse · ${st.charges} left` },
  };
}
const ACT = { accuse: "aAccuse", push: "aPush" };
function updateBar() {
  if (!G.st) return;
  const hm = hiderMode();
  for (const id of Object.values(ACT)) $(id).hidden = hm;
  $("aStay").hidden = !hm;
  if (hm) return hiderBar();
  const s = actionState(), st = G.st;
  for (const [k, id] of Object.entries(ACT)) {
    const b = $(id), a = s[k];
    b.disabled = !!a.why;
    b.title = a.why && a.why !== "-" ? a.why : a.ok;
    const badge = b.querySelector(".badge");
    badge.textContent = a.badge; badge.classList.toggle("cd", a.cd);
  }
  const t = $("target");
  if (G.cursor!=null) t.textContent = "Review · actions are off";
  else if (st.done) t.textContent = "Case closed";
  else if (G.pending) t.textContent = `Queued for next tick: ${G.pending.kind} ${G.pending.kind === "track" || G.pending.kind === "accuse" ? nameOf(G.pending.arg) : "near the " + nearStation(G.pending.arg)}`;
  else if (G.sel >= 0) t.innerHTML = `<span class="chip" style="background:${slotColor(G.sel)}"></span> <b>${nameOf(G.sel)}</b>${st.cleared.includes(G.sel) ? " · cleared" : ""} · pulse hits the area around them`;
  else if (G.target >= 0) t.textContent = `Pulse aimed near the ${nearStation(G.target)}`;
  else t.textContent = "Tap to select. Scroll or pinch to zoom.";
}

function hiderBar() {
  const st = G.st, me = st.me, t = $("target");
  $("aStay").disabled = st.done || G.cursor != null;
  if (G.cursor != null) { t.textContent = "Review · moves are off"; return; }
  if (st.done) { t.textContent = "Case closed"; return; }
  const next = me.progress < me.mission.length ? me.mission[me.progress] : null;
  const head = `<span class="chip" style="background:${slotColor(me.slot)}"></span> You are <b>${nameOf(me.slot)}</b> · `;
  if (!next) t.innerHTML = head + `<b>escape in ${me.extract_left}</b> · stay hidden`;
  else t.innerHTML = head + `next: <b>${stationTitle(next)}</b> (${me.progress + 1}/3)` +
    (me.dwell ? ` · dwell ${me.dwell}/${G.geo.rules.dwell_required}` : "") + (G.goal ? " · walking" : " · tap where to go");
}

function act(kind) {
  if (!G.st || hiderMode() || actionState()[kind].why) return;
  plog.input("action", { kind, slot: G.sel, tile: pulseTile(), playing: G.playing }, G.st.t);
  const resume = G.playing;
  if (kind === "accuse") {
    stop();
    const arg = G.sel;
    if (G.st.guesses === 1) {
      const dialog = $("confirmLast");
      dialog.returnValue = "cancel";
      $("confirmName").textContent = "Accuse " + nameOf(arg) + "?";
      dialog.onclose = () => {
        plog.input("confirm_last", { slot: arg, fired: dialog.returnValue === "fire" }, G.st.t);
        if (dialog.returnValue === "fire") fire(arg, resume);
        else if (resume) play();
      };
      dialog.showModal();
      return;
    }
    return fire(arg, resume);
  }
  const arg = kind === "track" ? G.sel : pulseTile();
  if (kind !== "track") G.target = -1;
  submit(kind, arg);
  updateBar();
}
function fire(arg,resume) {
    $("btnNew").disabled=$("daily").disabled=true;
    // Keep the simulation paused until impact, then apply exactly one normal action.
    $("btnPlay").disabled = $("btnStep").disabled = $("aPlay").disabled = true;
    audio.trigger(matchMedia("(prefers-reduced-motion: reduce)").matches ? .14 : .754);
    fx.aim(arg, () => {
      $("btnPlay").disabled = $("btnStep").disabled = $("aPlay").disabled = false;
      $("btnNew").disabled=$("daily").disabled=false;
      submit("accuse",arg);
      if (resume && !G.st.done) play();
      timeline();
    });
    timeline();
}
for (const [k, id] of Object.entries(ACT)) {
  $(id).onclick = () => act(k);
  if (k === "push") {
    $(id).onpointerenter = () => { G.hoverPulse = true; render(); };
    $(id).onpointerleave = () => { G.hoverPulse = false; render(); };
  }
}
$("aPlay").onclick = () => $("btnPlay").click();

/* ------------------------------------------------------------------ playing as the Hider
   Tap a cell: your runner walks there, one step per tick (shortest path around walls), then stays. Tap yourself or
   press Stay to hold still (stand on a station for its dwell count). Arrow keys / WASD (+ Q E Z C diagonals) take a
   single step on the next tick. The AI Detector only ever sees the public observation (positions, its own actions). */
const MOVES = [[0, 0], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];
function distField(goal) {
  const W = G.geo.width, H = G.geo.height, wall = new Set(G.geo.walls.map(([x, y]) => y * W + x));
  const d = new Array(W * H).fill(Infinity), q = [goal];
  d[goal[1] * W + goal[0]] = 0;
  while (q.length) {
    const [x, y] = q.shift(), k = d[y * W + x];
    for (const [dx, dy] of MOVES.slice(1)) {
      const nx = x + dx, ny = y + dy, j = ny * W + nx;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H || wall.has(j) || d[j] <= k + 1) continue;
      if (dx && dy && (wall.has(y * W + nx) || wall.has(ny * W + x))) continue;  // no corner cutting
      d[j] = k + 1; q.push([nx, ny]);
    }
  }
  return d;
}
function nextMove() {
  const me = G.st.me, [x, y] = G.st.positions[me.slot];
  if (G.step != null) return me.legal[G.step] ? G.step : 0;
  if (!G.goal) return 0;
  if (G.goal[0] === x && G.goal[1] === y) { G.goal = null; return 0; }
  const d = distField(G.goal), W = G.geo.width;
  let best = 0, bd = d[y * W + x];
  MOVES.forEach(([dx, dy], m) => {
    if (!m || !me.legal[m]) return;
    const v = d[(y + dy) * W + x + dx] + (dx && dy ? 0.01 : 0);  // prefer straight steps on ties
    if (v < bd) { bd = v; best = m; }
  });
  if (!best) G.goal = null;  // unreachable or blocked: stop
  return best;
}
function hiderPick(p) {
  const me = G.st.me, [x, y] = G.st.positions[me.slot];
  const W = G.geo.width;
  if ((p[0] === x && p[1] === y) || G.geo.walls.some(([wx, wy]) => wx === p[0] && wy === p[1])) {
    G.goal = null; plog.input("stay", {}, G.st.t);
  } else {
    G.goal = p; plog.input("goal", { cell: p }, G.st.t);
    if (distField(p)[y * W + x] === Infinity) { G.goal = null; notify("You cannot get there"); }
  }
  updateBar(); render();
}
function stepKey(m) {
  if (!G.st || G.st.done || G.cursor != null || !hiderMode()) return;
  G.goal = null; G.step = m;
  plog.input("key_step", { move: m }, G.st.t);
  if (!G.playing) tick(); else updateBar();
}
$("aStay").onclick = () => { if (hiderMode() && G.st && !G.st.done) stepKey(0); };
function announceAI(events) {
  const me = G.st.me.slot;
  for (const e of events) {
    if (e.type === "pulse") notify(`Detector ${e.mode || "push"} pulse near the ${nearStation(e.center)}`);
    else if (e.type === "track") notify(e.slot === me ? "⚠ The Detector is tracking you!" : `Detector tracks ${nameOf(e.slot)}`, 2600);
    else if (e.type === "accuse_wrong") notify(`Detector accused ${nameOf(e.slot)}: wrong · ${G.st.guesses} left`, 2600);
  }
}
const HREC = "anomaly_hider_record";
function hiderRecord() { try { return Object.assign({ cases: 0, escapes: 0, streak: 0 }, JSON.parse(localStorage.getItem(HREC))); } catch (e) { return { cases: 0, escapes: 0, streak: 0 }; } }
function hiderReport() {
  const r = G.st.reveal, ev = G.st.events;
  const won = r.outcome === "EXTRACTED" || r.outcome === "OUT_OF_GUESSES";
  const title = { EXTRACTED: "You escaped!", OUT_OF_GUESSES: "Detector's last shot missed: you win", DETECTED: "Caught by the Detector",
                  DEADLINE_MISSION_FAILED: "Time ran out: mission failed" }[r.outcome];
  const rec = hiderRecord();
  if (G.scored && (!G.daily || !rec[G.daily])) {
    rec.cases++; rec.escapes += Number(won); rec.streak = won ? rec.streak + 1 : 0;
    if (G.daily) rec[G.daily] = true;
    try { localStorage.setItem(HREC, JSON.stringify(rec)); } catch (e) { /* storage unavailable */ }
  }
  $("verdict").textContent = title;
  $("verdict").className = won ? "success" : "loss";
  const tracked = ev.filter((e) => e.type === "track" && e.slot === r.hider_slot).map((e) => "T" + e.t);
  const shots = ev.filter((e) => e.type.startsWith("accuse"));
  $("findings").innerHTML = `<p>You were <b>${nameOf(r.hider_slot)}</b> · tick ${r.tick}</p>` +
    `<h3>Your mission · ${r.progress}/3</h3><ol>` + r.mission.map((id, i) => `<li>${stationTitle(id)}${i < r.progress ? " ✓ · tick " + r.credit_ticks[i] : " · incomplete"}</li>`).join("") + "</ol>" +
    `<h3>The Detector</h3><p>${shots.length} accusation${shots.length === 1 ? "" : "s"}${shots.length ? " (" + shots.map((e) => nameOf(e.slot) + " T" + e.t).join(", ") + ")" : ""} · ` +
    `${ev.filter((e) => e.type === "pulse").length} pulses · ${tracked.length ? "tracked you at " + tracked.join(", ") : "never tracked you"}</p>` +
    `<p>Hider record: ${rec.escapes} wins / ${rec.cases} cases · ${rec.streak} streak</p>`;
  return { won, title };
}

/* Full screen: the board fills the screen with the action bar at the bottom. Uses the Fullscreen API where it exists
   (Android, desktop) and a fixed full-window layout everywhere (iPhone Safari has no page fullscreen). */
const phoneLandscape=matchMedia("(pointer:coarse) and (orientation:landscape) and (max-height:600px)");
let autoFull=false;
function setFull(on, automatic=false) {
  autoFull=automatic && on;
  document.body.classList.toggle("full", on);
  $("aFull").querySelector("span").textContent = on ? "Exit" : "Full";
  $("aFull").title = on ? "Leave full screen (F)" : "Full screen (F)";
  if (on && !automatic && document.documentElement.requestFullscreen && !document.fullscreenElement) {
    document.documentElement.requestFullscreen({ navigationUI: "hide" }).then(() => {
      if(document.fullscreenElement && matchMedia("(pointer:coarse)").matches)
        screen.orientation?.lock?.("landscape").catch(()=>{});
    }).catch(() => {});
  } else if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  if(!on && screen.orientation?.unlock){
    try { screen.orientation.unlock(); } catch { /* unavailable in some mobile browsers */ }
  }
  if (G.fit) G.fit();
}
// Rotation alone cannot request native fullscreen. Use the same edge-to-edge layout.
function matchRotation(){
  if(phoneLandscape.matches && !document.body.classList.contains("full"))setFull(true,true);
  else if(!phoneLandscape.matches && autoFull)setFull(false);
}
phoneLandscape.addEventListener("change",matchRotation);
matchRotation();
$("aFull").onclick = () => { const on = !document.body.classList.contains("full"); plog.input("full", { on }, G.st && G.st.t); setFull(on); };
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && document.body.classList.contains("full")) setFull(false); });

$("arena").addEventListener("click", pick);
$("arena").addEventListener("contextmenu",e=>{
  e.preventDefault();
  if(!G.st || G.st.done || G.cursor!=null || fx.aiming() || hiderMode())return;
  const [x,y]=cellFromEvent(e);
  const slot=G.st.positions.findIndex(p=>p[0]===x && p[1]===y);
  if(slot>=0){G.sel=slot;G.target=-1;const mark=report.toggleMark(slot);plog.input("mark",{slot,mark,via:"right-click"},G.st.t);updateBar();render();}
});
document.addEventListener("keydown", (e) => {  // Space = play / pause, M = sound, F = full screen, A / T / P / L = actions
  if (G.loading || e.target.closest("input,select,textarea,dialog") || fx.aiming() || e.ctrlKey || e.metaKey || e.altKey) return;
  if (G.cursor!=null && e.key===" ") { e.preventDefault(); $("reviewPlay").click(); return; }
  if (e.key === " ") { e.preventDefault(); $("btnPlay").click(); }
  const k = e.key.toLowerCase();
  if (k === "m") $("btnSound").click();
  if (k === "f") $("aFull").click();
  if (k === "escape" && document.body.classList.contains("full")) setFull(false);
  if (hiderMode()) {
    const m = { arrowup: 1, w: 1, arrowright: 3, d: 3, arrowdown: 5, x: 5, arrowleft: 7, a: 7, e: 2, c: 4, z: 6, q: 8, s: 0, ".": 0 }[k];
    // Screen up points along world +x after the quarter turn.
    if (m !== undefined) { e.preventDefault(); stepKey(m===0?0:1+(m+1)%8); }
    return;
  }
  const a = { a: "accuse", t: "track", p: "push", l: "pull" }[k];
  if (a) act(a);
});

/* ------------------------------------------------------------------ drawing */
const extraColors = ["#13c3ea", "#b055d6", "#bc6744"];
const slotColor = s => s < 8 ? css("--slot-"+(s+1)) : extraColors[s-8] || css("--dot-extra");

// A split shoe sole, toe pointing up. Mirror the arch for the other foot.
const sole = new Path2D("M-5 1 C-9 -8 -5 -15 1 -14 C8 -13 8 -5 4 1 Z M-4 5 L4 5 Q7 14 0 14 Q-6 14 -4 5 Z");
function footprints(ctx, points, cell, color, size, opacity, progress, end=points.length-1) {
  ctx.save();
  ctx.fillStyle=color;
  ctx.strokeStyle=G.night?"#e2f4ff":"#142033";
  ctx.lineWidth=1.9;
  ctx.lineJoin="round";
  for(let i=1;i<=end;i++){
    const [ax,ay]=points[i-1], [bx,by]=points[i];
    const dx=bx-ax, dy=by-ay;
    if(!dx && !dy)continue;
    const age=points.length-1-i;
    ctx.globalAlpha=opacity*(.45+.55*Math.exp(-age/18));
    // Fixed landings per segment keep the gait stable when the history window slides.
    ctx.save();
    ctx.translate((ax+.5)*cell,(ay+.5)*cell);
    ctx.rotate(Math.atan2(dx,-dy));
    const stride=Math.hypot(dx,dy)*cell;
    for(const side of [-1,1]){
      const phase=side < 0 ? .25 : .75;
      if(!age && phase>progress)break;
      ctx.save();
      ctx.translate(side*cell*.16,-phase*stride);
      ctx.rotate(side*.1);
      ctx.scale(side*cell*size/60,cell*size/60);
      ctx.stroke(sole);
      ctx.fill(sole);
      ctx.restore();
    }
    ctx.restore();
  }
  ctx.restore();
}

function render() {
  if(!G.st || G.loading)return;
  const geo=G.display, reviewing=G.cursor!=null, k=G.cursor??G.frames.length-1;
  const st=G.frames[k], c=$("arena"), ctx=c.getContext("2d"), cs=G.cell;
  const cleared=new Set(st.cleared);
  const now=performance.now();
  const glide=G.replaying&&k>0?Math.min(1,(now-G.frameTime)/(G.st.done?140:320)):1;
  const f=reviewing?glide:Math.min(1,Math.max(0,(fx.motionTime(now)-G.tickAt)/G.tickDur));
  const origin=reviewing?G.hist[Math.max(0,k-1)]:G.prev;
  const worldAt=i=>origin[i].map((v,j)=>v+(st.positions[i][j]-v)*f);
  const at=i=>displayCell(worldAt(i));
  const reveal=G.st.done?G.st.reveal:null;
  const zoom=fx.camera(now,at,reveal && !reviewing?reveal.hider_slot:-1,G.revealAt);
  const view=G.view.frame(geo,st,at,G.sel,zoom);
  ctx.save();
  ctx.scale(view.scale,view.scale);
  ctx.translate(-view.x*cs,-view.y*cs);
  if(zoom)ctx.filter="saturate(22%) brightness(74%)";
  ctx.drawImage(G.night?G.scene.night:G.scene.background,-G.scene.fullPad*cs,-G.scene.padY*cs);
  ctx.filter="none";
  G.scene.ambient(ctx,fx.motionTime(now),G.night);
  const me = st.me;  // only in role "hider": the human's own private view
  const mission = reveal ? reveal.mission : me ? me.mission : [];
  Object.entries(geo.stations).forEach(([n, [x, y]]) => {  // crisp station names (+ mission order: own, or after the reveal)
    const mi = mission.indexOf(n);
    const credited = mi>=0 && (reveal ? reveal.credit_ticks[mi]<k : mi<me.progress);
    const nextStop = !reveal && me && mi===me.progress;
    const lit = credited || fx.station(ctx,n,x,y,cs,fx.motionTime(now));
    ctx.font = `700 ${cs * 0.42}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    const label = (mi >= 0 ? `${credited?"✓ ":""}${mi + 1}. ` : "") + stationTitle(n);
    const w = ctx.measureText(label).width + 8, h = cs * 0.55;
    const lx = Math.min(Math.max((x + .5) * cs, w / 2 + 2), c.width - w / 2 - 2), ly = Math.max(h + 1, y * cs - cs * 0.66);
    ctx.fillStyle = lit ? "#ffda62" : nextStop ? "#9ff0cf" : mi >= 0 ? "#fac4cc" : "rgba(28,28,34,0.72)"; rr(ctx, lx - w / 2, ly - h, w, h, 5); ctx.fill();
    if (nextStop) { ctx.strokeStyle = "#0d6b4c"; ctx.lineWidth = 2.5; ctx.stroke(); }
    ctx.fillStyle = lit || mi >= 0 ? "#1c1c22" : "#fff4cc"; ctx.fillText(label, lx, ly - 1);
  });
  // pulse area preview: the aimed ground spot, or the selected runner's area while a pulse button is hovered
  const aimTile = reviewing || G.st.done ? -1 : G.hoverPulse ? pulseTile() : G.target;
  if (aimTile >= 0) {
    const [px, py] = geo.pulse_centers[aimTile], r = geo.pulse_radius;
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
  const lastTrack = st.events.filter(e=>e.type==="track").pop();
  const hiderSlot = reveal ? reveal.hider_slot : -1;
  const history = (slot,from)=>G.hist.slice(from,k+1).map(frame=>displayCell(frame[slot]));
  if(!reveal && G.sel>=0){
    // The active track below draws its own steps. Keep the earlier selection trail.
    const start=Math.max(0,k-TRAIL);
    const end=st.tracked===G.sel && lastTrack ? lastTrack.t : k;
    footprints(ctx,history(G.sel,start),cs,slotColor(G.sel),.91,.92,f,end-start);
  }
  if(st.tracked>=0 && lastTrack && st.tracked!==hiderSlot){
    footprints(ctx,history(st.tracked,lastTrack.t),cs,slotColor(st.tracked),1,1,f);
  }
  if(reveal){
    footprints(ctx,reveal.path.slice(0,k+1).map(displayCell),cs,G.night?"#ff92a7":"#cf224c",1.05,1,f);
  }
  const dir=reviewing?st.positions.map(([x,y],i)=>{
    const [a,b]=G.hist[Math.max(0,k-1)][i];return Math.atan2(x-a,y-b);
  }):G.dir;
  const walking=reviewing?st.positions.map(([x,y],i)=>origin[i][0]!==x||origin[i][1]!==y):G.moving;
  const anim = animate3d(now, k, worldAt, dir, walking, f, reviewing);
  G.scene.crowd(ctx,st.positions.length,at,anim.face.map(angle=>angle+Math.PI/2),G.walkW,G.odo,fx.motionTime(now),anim.gest);
  const order = st.positions.map((_, i) => i).sort((p, q) => at(p)[1] - at(q)[1]);  // draw back-to-front
  order.forEach((s) => {
    const [fx, fy] = at(s);
    const cx = (fx + .5) * cs, cy = (fy + .5) * cs, r = cs * 0.34, cl = cleared.has(s);
    const bx = cx + cs*.32, by = cy - cs*.55;
    ctx.beginPath();ctx.arc(bx,by,cs*.28,0,Math.PI*2);
    ctx.fillStyle=cl?"#666":"#142539";ctx.fill();
    ctx.strokeStyle=report.color(s)||slotColor(s);ctx.lineWidth=report.color(s)?6:3;ctx.stroke();
    ctx.fillStyle="#fff";ctx.font="800 "+cs*.36+"px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillText(nameOf(s)[0],bx,by);
    if(report.color(s)){
      ctx.strokeStyle=report.color(s);ctx.lineWidth=4;
      ctx.beginPath();ctx.ellipse(cx,cy+.32*cs,.48*cs,.21*cs,0,0,Math.PI*2);ctx.stroke();
    }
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
      ctx.strokeStyle="#b32851";ctx.lineWidth=7;ctx.beginPath();ctx.arc(cx,cy,r+6,0,Math.PI*2);ctx.stroke();
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(cx, cy, r + 5, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = css("--text-primary"); ctx.beginPath(); ctx.arc(cx + r + 4, cy - r - 4, cs * 0.17, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = css("--surface-1"); ctx.font = `800 ${cs * 0.22}px system-ui`; ctx.textBaseline = "middle"; ctx.fillText("★", cx + r + 4, cy - r - 3);  // not "H": that is a runner initial
    }
    if (me && s === me.slot && !reveal) {  // the human Hider's own runner
      ctx.strokeStyle = "#ffd34d"; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(cx, cy + cs * .18, r + 7, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = "#ffd34d"; ctx.font = `800 ${cs * .26}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText("YOU", cx, cy + r + cs * .22);
    }
    if (s === G.sel && !(me && s === me.slot)) { ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(cx, cy, r + 9, 0, 2 * Math.PI); ctx.stroke(); }
  });
  if (me && G.goal && !reviewing && !G.st.done) {  // where the human Hider is walking to
    const [gx, gy] = displayCell(G.goal);
    ctx.strokeStyle = "#ffd34d"; ctx.lineWidth = 2.5; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc((gx + .5) * cs, (gy + .5) * cs, cs * .36, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#ffd34d"; ctx.beginPath(); ctx.arc((gx + .5) * cs, (gy + .5) * cs, cs * .08, 0, 2 * Math.PI); ctx.fill();
  }
  bubbles(ctx, anim.say, at, cs, now, view);
  fx.crosshair(ctx,at,cs,now);
  ctx.restore();
  if(G.panelState!==st || G.panelSelection!==G.sel || G.panelCursor!==G.cursor || G.panelPending!==G.pending || G.panelTarget!==G.target){
    G.panelState=st; G.panelSelection=G.sel; G.panelCursor=G.cursor; G.panelPending=G.pending; G.panelTarget=G.target;
    renderPanel(st); updateBar();
  }
}

/* ------------------------------------------------------------------ crowd life (visual only, public positions only)
   Smooth turning, walk/idle blending and small talk never touch the simulator or the RNG. Small talk depends only on
   public positions in the recorded frames, so it says nothing about who the Hider is. */
const GREET = ["Hi!", "Hey!", "Hello!", "Oh, hi!", "Yo!", "Hey there"];
const TALK = ["Nice day", "Ha ha!", "Really?", "Mm-hm", "Same here", "No way!", "Busy today", "Love it", "Totally", "Hmm…"];
const hash = (a, b, c) => (Math.imul(a + 1, 73856093) ^ Math.imul(b + 1, 19349663) ^ Math.imul(c + 1, 83492791)) >>> 0;
/* chats[k][i] = {p: partner, n: ticks chatting, still} for runners within 2 cells of each other in frames k-1 and k */
function chatsAt(k) {
  if (G.chatCache[k]) return G.chatCache[k];
  const out = [];
  if (k > 0 && G.hist[k] && G.hist[k - 1]) {
    const now = G.hist[k], prev = G.hist[k - 1], still = now.map((p, i) => p[0] === prev[i][0] && p[1] === prev[i][1]);
    const dist = (f, i, j) => Math.hypot(f[i][0] - f[j][0], f[i][1] - f[j][1]);
    const pairs = [];
    for (let i = 0; i < now.length; i++) for (let j = i + 1; j < now.length; j++) {
      const d = dist(now, i, j);
      if (d > 0 && d <= 2 && dist(prev, i, j) <= 2) pairs.push([d, i, j]);
    }
    pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const before = chatsAt(k - 1);
    for (const [, i, j] of pairs) {
      if (out[i] || out[j]) continue;
      const n = before[i] && before[i].p === j ? before[i].n + 1 : 0;
      out[i] = { p: j, n, still: still[i] && still[j] }; out[j] = { p: i, n, still: still[i] && still[j] };
    }
  }
  return (G.chatCache[k] = out);
}
const angDiff = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
function animate3d(now, k, at, dir, walking, f, reviewing) {
  const n = G.st.positions.length, dt = Math.min(100, Math.max(0, now - (G.lastDraw || now)));
  G.lastDraw = now;
  const pos = Array.from({ length: n }, (_, i) => at(i));
  const chats = chatsAt(k), start = reviewing ? G.frameTime : G.tickAt;
  const gest = [], say = [];
  let busy = false;
  const turn = 1 - Math.exp(-dt / 110), blend = 1 - Math.exp(-dt / 140);
  for (let i = 0; i < n; i++) {
    if (G.drawn && G.drawn[i]) G.odo[i] += Math.hypot(pos[i][0] - G.drawn[i][0], pos[i][1] - G.drawn[i][1]);
    const c = chats[i];
    let want = dir[i];
    if (c) {
      const [px, py] = pos[c.p];
      const lag = i < c.p ? 0 : 260;  // the partner answers a moment later
      if (c.still) want = Math.atan2(px - pos[i][0], py - pos[i][1]);  // standing: face each other and gesture
      if (c.still) gest[i] = { clip: c.n === 0 ? ((i + k) % 2 ? "interact-left" : "interact-right") : (hash(Math.min(i, c.p), Math.max(i, c.p), k) + i) % 2 ? "emote-yes" : "emote-no", at: start + 120 + lag };
      const h = hash(i, c.p, k), dx = pos[i][1] - py;
      const place = { side: Math.abs(dx) > .3 ? Math.sign(dx) : i < c.p ? -1 : 1, up: Math.abs(dx) <= .3 && i > c.p ? 1 : 0 };
      if (c.n === 0) say[i] = { text: GREET[h % GREET.length], at: start + 120 + lag, ...place };
      else if ((c.n + (i < c.p ? 0 : 1)) % 2 === 0) say[i] = { text: TALK[h % TALK.length], at: start + 200, ...place };
      if (now - start < 2200) busy = true;
    }
    const d = angDiff(G.face[i], want);
    G.face[i] = Math.abs(d) < 0.002 ? want : G.face[i] + d * turn;
    const target = walking[i] && f < 1 ? 1 : 0;
    G.walkW[i] += (target - G.walkW[i]) * blend;
    if (Math.abs(target - G.walkW[i]) < 0.01) G.walkW[i] = target; else busy = true;
    if (G.face[i] !== want) busy = true;
  }
  // a bubble stays up for its whole life, even after the next tick
  G.speech = G.speech || [];
  say.forEach((b, i) => { if (b && (!G.speech[i] || G.speech[i].k !== k)) G.speech[i] = { ...b, k }; });
  G.speech.forEach((b, i) => { if (b && now - b.at > 1700) G.speech[i] = null; else if (b) busy = true; });
  G.drawn = pos; G.drawnK = k; G.animBusy = busy;
  return { face: G.face, gest, say: G.speech };
}
function bubbles(ctx, say, at, cs, now, view) {
  say.forEach((b, i) => {
    if (!b) return;
    const t = now - b.at, life = 1700;
    if (t < 0 || t > life) return;
    const a = Math.min(1, t / 140, (life - t) / 260);
    ctx.save(); ctx.globalAlpha = a;
    ctx.font = `700 ${cs * .38}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const w = ctx.measureText(b.text).width + cs * .36, h = cs * .56;
    const [x, y] = at(i), head = (x + .5) * cs;
    // beside the head, on the side away from the partner; stacked if both share a column
    const cx = Math.min((view.x + view.w) * cs - w / 2, Math.max(w / 2 + view.x * cs, head + b.side * (w / 2 - cs * .12)));
    const top = (y - .55) * cs - b.up * (h + 3) - (1 - Math.min(1, t / 160)) * 6;
    const tail = Math.max(cx - w / 2 + 8, Math.min(cx + w / 2 - 8, head));
    ctx.fillStyle = "#fffdf6"; ctx.strokeStyle = "#1c1c22"; ctx.lineWidth = 1.5;
    rr(ctx, cx - w / 2, top - h, w, h, h / 2); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(tail - 5, top - 1); ctx.lineTo(tail, top + 8); ctx.lineTo(tail + 5, top - 1); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#1c1c22"; ctx.fillText(b.text, cx, top - h / 2 + .5);
    ctx.restore();
  });
}

function renderPanel(st) {
  const R=G.geo.rules, left=R.horizon-st.t;
  const urgent=left<=10?"red":(left<=30||st.guesses===1)?"amber":"normal";
  document.body.dataset.alert=G.st.done?"normal":urgent;
  const replay=G.cursor!=null;
  $("clock").textContent=replay?(G.st.done?"Mission replay":"Review")+" · "+G.cursor+" / "+(G.frames.length-1):
    G.st.done?"Case closed":(st.guesses===1?"Last chance · ":"")+left+" ticks left";
  if(replay&&G.st.done){
    const r=G.st.reveal;
    $("clock").textContent+=" · "+nameOf(r.hider_slot)+" · "+r.credit_ticks.filter(t=>t<G.cursor).length+"/3";
  }
  $("hTick").textContent = `${st.t}/${R.horizon}`;
  const guesses=G.st.done && G.st.reveal.outcome==="DETECTED" && st.done?Math.max(0,st.guesses-1):st.guesses;
  $("hGuess").textContent = guesses;
  $("hGuess").dataset.rounds="▮".repeat(guesses);
  $("timeLeft").value=left/R.horizon;
  $("hCharge").textContent = st.charges;
  $("hPcd").textContent = st.pulse_cd;
  $("hTcd").textContent = st.tracked >= 0 ? "on" : st.track_cd;
  $("selInfo").innerHTML = G.sel >= 0
    ? `<span class="chip" style="background:${slotColor(G.sel)}"></span> ${nameOf(G.sel)}${st.cleared.includes(G.sel) ? " (cleared)" : ""} · footprints from the last ${TRAIL} ticks`
    : "Select a runner to see footprints or accuse. Select the ground to aim a push pulse.";
  if (hiderMode() && st.me) {
    const me = st.me, need = G.geo.rules.dwell_required;
    $("selInfo").innerHTML = "You are the Hider. Tap where to walk; tap yourself or <b>Stay</b> to stand still. Arrow keys / WASD step once.";
    $("missionInfo").innerHTML = me.mission.map((id, i) => `<li class="${i < me.progress ? "done" : i === me.progress ? "now" : ""}">${stationTitle(id)}` +
      (i < me.progress ? " ✓" : i === me.progress && me.dwell ? ` · ${me.dwell}/${need}` : "") + "</li>").join("") +
      `<li class="${me.progress >= me.mission.length ? "now" : ""}">Escape: survive ${G.geo.rules.extraction_ticks} ticks` +
      (me.progress >= me.mission.length ? ` · ${me.extract_left} left` : "") + "</li>";
    const hr = hiderRecord();
    $("score").textContent = `Hider · ${hr.escapes}/${hr.cases} wins`;
  } else if (!hiderMode()) career();
  $("pending").textContent = G.pending ? `Queued for next tick: ${G.pending.kind} ${G.pending.arg}` : "";
  $("hint").textContent = replay ? "Recorded footage · Your live case is paused." : G.st.done?"Open Report to see the mission and your deductions.":hiderMode()?"Tap where to walk  ·  Stay holds still  ·  arrows / WASD step  ·  Space play / pause":"Tap a runner or the ground, then an action below  ·  Space play / pause  ·  F full screen";
  const ol = $("events");
  ol.innerHTML = st.events.length ? "" : "<li class='muted'>No events yet</li>";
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
  return stationTitle(best);
}

function rr(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

/* ?autotest: play one game with random legal actions and report in the title (used by the local smoke test) */
async function autotest() {
  $("seed").value = 12345; $("seed").dataset.auto = "0";
  await newGame();
  G.scored = false;
  let n = 0;
  if (hiderMode()) {  // walk the mission like a greedy Hider; the AI Detector acts on its own
    while (!G.st.done && n < 400) {
      const me = G.st.me;
      G.goal = me.progress < me.mission.length ? G.geo.stations[me.mission[me.progress]] : null;
      tick(); n++;
    }
    document.title = `AUTOTEST ${G.st.done ? "OK" : "INCOMPLETE"} hider ${G.st.reveal ? G.st.reveal.outcome : ""} t=${G.st.t} events=${G.st.events.length} logs=${plog.stored().length}`;
    return;
  }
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

// Review consumes stored public frames only. Never call the simulator while scrubbing.
let lastFrame=0,lastTick=-1;
function animate(now){
  if(G.st && !G.loading && !document.hidden){
    if(G.replaying && now-G.frameTime>=(G.st.done?140:320)){
      G.frameTime=now;
      if(G.cursor<G.frames.length-1)G.cursor++;
      if(G.cursor===G.frames.length-1)G.replaying=false;
      timeline();
      render();
    }
    const cinematic=fx.active() || now-G.revealAt<1700;
    const moving=G.replaying||now-G.tickAt<G.tickDur || lastTick!==G.tickAt || G.animBusy;
    const ambient=G.playing&&!matchMedia("(prefers-reduced-motion: reduce)").matches;
    if(now-lastFrame>=(cinematic||moving?14:85) && (cinematic||moving||ambient)){
      fx.advance(now);
      render();lastFrame=now;
      if(now-G.tickAt>=G.tickDur)lastTick=G.tickAt;
    }
  }
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
boot();
