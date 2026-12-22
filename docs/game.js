import * as audio from "./audio.js";
import {career,createNotebook} from "./casebook.js";
import {createPlaza,stationTitle} from "./plaza.js";
import * as fx from "./effects.js";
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
  pending: null, previewTile: -1, scored: true, ready: false,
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
    G.options = await (await fetch("rules.json")).json();
    py.FS.writeFile("/home/pyodide/plaza_game.py",await (await fetch("plaza_game.py")).text());
    py.globals.set("variant",JSON.stringify(G.options));
    const cfgText = await (await fetch("model/config.json")).text();
    const weights = new Uint8Array(await (await fetch("model/hider.npz")).arrayBuffer());
    py.globals.set("cfg_text", cfgText);
    py.globals.set("weights_js", weights);
    await py.runPythonAsync(`
import sys, json
sys.path.insert(0, "/home/pyodide")
from plaza_game import PlazaGame
game = PlazaGame(json.loads(cfg_text), weights_js.to_py().tobytes(), json.loads(variant))
`);
    G.py = py;
    G.game = py.globals.get("game");
    G.nNpc = savedCrowd();
    $("crowd").value = String(G.nNpc);
    G.geo = JSON.parse(G.game.configure(G.nNpc));

    G.trained = meta.trained_dots || [5];
    describeCrowd();
    const c = $("arena");
    G.cell = 60;
    say("City Plaza", "Preparing the 3D scene…");
    G.scene = await createPlaza(G.geo,G.cell);
    c.width = G.scene.background.width;
    c.height = G.scene.background.height;
    // Crop only the decorative edges on narrow screens.
    function fit(){
      const pad=G.geo.width>15?5:window.innerWidth>1080?5.5:window.innerWidth>810?3.5:1.5;
      G.scene.padX=pad;
      c.width=G.cell*(G.geo.width+2*pad);
      if(G.st)render();
    }
    fit();
    window.addEventListener("resize",fit);
    $("about").innerHTML = `Hider: PPO + league self-play, ${meta.ticks.toLocaleString()} training ticks, ` +
      `${meta.params.toLocaleString()} weights (NumPy port verified against PyTorch, max logit diff ${meta.verify_max_logit_diff.toExponential(1)}). ` +
      `Plaza variant · Your last incorrect guess ends the case. ` +
      `3D assets by <a href="https://kenney.nl">Kenney</a> (CC0). ` +
      `<a href="https://github.com/ngdvan/intruder">Source</a>.`;
    G.ready = true;
    career();
    if (new URLSearchParams(location.search).has("autotest")) autotest();
    else newGame();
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

function newGame(daily=false) {
  if (!G.ready || fx.aiming()) return;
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
  G.st = JSON.parse(G.game.new(seed));
  G.frames=[G.st];
  G.hist = [G.st.positions];
  G.prev = G.st.positions; G.tickAt = 0; G.tickDur = 1;
  G.dir = G.st.positions.map((_, i) => (i % 3 - 1)*.5); G.moving = G.st.positions.map(() => false);
  G.sel = -1; G.pending = null; G.previewTile = -1;
  $("menu").hidden=true; MENU.open=false; MENU.resume=false;
  G.scored = true;
  book.reset();
  timeline();
  if(G.daily)notify("Daily case · "+G.daily+" UTC");
  $("overlay").hidden = true;
  $("btnPlay").disabled = false; $("btnStep").disabled = false;
  G.audioStarted = false;
  SND.setState(0, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  render();
}

function tick() {
  if (!G.st || G.st.done || G.cursor!=null || fx.aiming()) return;
  const act = G.pending || { kind: "observe", arg: -1 };
  G.pending = null;
  const before = G.st.positions, nEvents = G.st.events.length;
  G.st = JSON.parse(G.game.step(act.kind, act.arg));
  G.hist.push(G.st.positions);
  G.frames.push(G.st);
  if(!G.st.done || !["DETECTED","OUT_OF_GUESSES"].includes(G.st.reveal.outcome)) book.observe(before);
  book.update();
  timeline();
  G.prev = before;
  G.st.positions.forEach(([x, y], i) => {
    const dx = x - before[i][0], dy = y - before[i][1];
    G.moving[i] = dx !== 0 || dy !== 0;
    if (dx || dy) G.dir[i] = Math.atan2(dx,dy);
  });
  G.tickAt = performance.now();
  G.tickDur = G.playing ? Math.min(600, Math.max(120, 700 / +$("speed").value)) : 220;
  fx.arrivals(G.geo.stations,before,G.st.positions,G.tickAt + G.tickDur);
  // sound: public state only (tick, guesses, positions, public events)
  SND.setState(G.st.t, G.geo.rules.horizon, G.st.guesses, G.geo.rules.guesses);
  SND.steps(G.st.positions.map(([x], i) => [x, i]).filter((_, i) => G.moving[i]), G.geo.width, G.tickDur / 1000);
  G.st.events.slice(nEvents).forEach((e) => SND.event(e));
  if (G.st.done) { stop(); finish(); }
  else if (act.kind==="accuse") notify(nameOf(act.arg)+" cleared · "+G.st.guesses+" left");
  render();
}

function play() {
  if (!G.st || G.st.done || fx.aiming() || G.cursor!=null || G.playing) return;
  if (!G.audioStarted) { SND.start(); G.audioStarted = true; }
  SND.setState(G.st.t,G.geo.rules.horizon,G.st.guesses,G.geo.rules.guesses);
  audio.pressure(G.st.guesses===1);
  G.playing = true; $("btnPlay").textContent = "❚❚ Pause"; SND.setPaused(false);
  const loop = () => { if (!G.playing) return; tick(); if (G.playing) G.timer = setTimeout(loop, 1000 / +$("speed").value); };
  G.timer = setTimeout(loop, 1000 / +$("speed").value);
}
function stop() { audio.pressure(false); G.playing = false; clearTimeout(G.timer); $("btnPlay").textContent = "▶ Play"; SND.setPaused(true); }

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

const book=createNotebook(G,nameOf,slot=>{
  if(fx.aiming())return;
  stop(); G.sel=slot; book.update();render();
},notify);

function finish() {
  const {won,title}=book.finish();
  SND.end(won);
  $("btnPlay").disabled=$("btnStep").disabled=true;
  $("report").hidden=false;
  $("rewind").textContent="Replay";
  G.revealAt=performance.now();
  notify(title+" · "+nameOf(G.st.reveal.hider_slot),1650);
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
  $("btnPlay").disabled=$("btnStep").disabled=review||G.st.done||fx.aiming();
}
function review(frame, playing=false){
  if (!G.st||fx.aiming())return;
  clearTimeout(G.reportTimer);
  stop();closeMenu(false);
  fx.resetEffects();
  $("banner").hidden=true;
  G.cursor=frame;
  G.replaying=playing;
  G.frameTime=performance.now();
  G.revealAt=-Infinity;
  G.tickAt=-Infinity;
  timeline();book.update();render();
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
  G.night=!G.night;
  $("night").textContent=G.night?"Day view":"Night view";
  if(G.st)render();
};

/* ------------------------------------------------------------------ input */
$("btnNew").onclick = newGame;
const soundLabel = () => { $("btnSound").textContent = SND.on ? "🔊 Sound" : "🔇 Sound"; $("btnSound").classList.toggle("active", SND.on); };
$("btnSound").onclick = () => { SND.toggle(); audio.mute(); soundLabel(); };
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
  const c = $("arena"), r = c.getBoundingClientRect();
  return [Math.floor((e.clientX - r.left) * (c.width / r.width) / G.cell)-G.scene.padX, Math.floor((e.clientY - r.top) * (c.height / r.height) / G.cell)-G.scene.padY];
}
function tileOf([x, y]) {
  const distances = G.geo.pulse_centers.map(([px,py]) => (px-x)**2+(py-y)**2);
  return distances.indexOf(Math.min(...distances));
}

/* ------------------------------------------------------------------ click menu: every action is chosen here */
const MENU = { open: false, resume: false, tile: -1 };

function openMenu(e) {
  if (fx.aiming() || G.cursor!=null) return;
  const st = G.st;
  if (!st || st.done) return;
  const p = cellFromEvent(e);
  if(p[0]<0||p[1]<0||p[0]>=G.geo.width||p[1]>=G.geo.height)return;
  let dot = -1, bd = 1.6;  // nearest dot within ~1.5 cells (easier on touch screens)
  st.positions.forEach(([x, y], s) => { const d = Math.hypot(x - p[0], y - p[1]); if (d < bd) { bd = d; dot = s; } });
  if (dot >= 0) { G.sel = dot; book.update(); }
  const tile = tileOf(dot >= 0 ? st.positions[dot] : p);
  MENU.tile = tile;
  if (!MENU.open) MENU.resume = G.playing;
  stop();
  const R = G.geo.rules, cleared = dot >= 0 && st.cleared.includes(dot);
  const pulseWhy = st.charges <= 0 ? "no charges left" : st.pulse_cd > 0 ? `cooldown ${st.pulse_cd}` : "";
  const items = [];
  if (dot >= 0) {
    items.push({ head: `<span class="chip" style="background:${slotColor(dot)}"></span> ${nameOf(dot)}${cleared ? " · cleared" : ""}` });
    items.push({label:"Notebook",kind:"inspect",arg:dot,note:"Mark / predict"});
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
  if(kind==="inspect"){
    $("inspector").scrollIntoView({block:"nearest"});
    $("pin").focus({preventScroll:true});
    return;
  }
  if(kind==="accuse" && G.st.guesses===1){
    const dialog=$("confirmLast");
    dialog.returnValue="cancel";
    $("confirmName").textContent="Accuse "+nameOf(arg)+"?";
    dialog.onclose=()=>{
      if(dialog.returnValue==="fire")fire(arg,resume);
      else if(resume)play();
    };
    dialog.showModal();
    return;
  }
  if (kind === "accuse") return fire(arg,resume);
  if (kind !== "close") submit(kind, arg);
  if (resume && G.st && !G.st.done) play();
}
function fire(arg,resume) {
    $("btnNew").disabled=$("daily").disabled=true;
    $("inspector").inert=true;
    // Keep the simulation paused until impact, then apply exactly one normal action.
    $("btnPlay").disabled = $("btnStep").disabled = true;
    audio.trigger(matchMedia("(prefers-reduced-motion: reduce)").matches ? .14 : .754);
    fx.aim(arg, () => {
      $("btnPlay").disabled = $("btnStep").disabled = false;
      $("btnNew").disabled=$("daily").disabled=false;
      $("inspector").inert=false;
      submit("accuse",arg);
      if (resume && !G.st.done) play();
    });
    timeline();
}

$("arena").addEventListener("click", (e) => { e.stopPropagation(); openMenu(e); });
$("arena").addEventListener("contextmenu",e=>{
  e.preventDefault();
  if(!G.st || G.st.done || G.cursor!=null || fx.aiming())return;
  const [x,y]=cellFromEvent(e);
  const slot=G.st.positions.findIndex(p=>p[0]===x && p[1]===y);
  if(slot>=0){G.sel=slot;book.mark(slot,"High");render();}
});
document.addEventListener("click", (e) => {  // click outside closes the menu (a toolbar button handles play itself)
  if (MENU.open && !$("menu").contains(e.target)) closeMenu(!e.target.closest("button"));
});
document.addEventListener("keydown", (e) => {  // Space = play / pause, M = sound on / off
  if (e.target.closest("input,select,textarea,dialog") || fx.aiming()) return;
  if (G.cursor!=null && e.key===" ") { e.preventDefault(); $("reviewPlay").click(); return; }
  if (e.key === " ") { e.preventDefault(); if (MENU.open) closeMenu(false); $("btnPlay").click(); }
  if (e.key === "m" || e.key === "M") $("btnSound").click();
});

/* ------------------------------------------------------------------ drawing */
/* 8 validated categorical hues for dots 0-7; dots 8+ are neutral grey (their name badge tells them apart) */
const slotColor = (s) => (s < 8 ? css(`--slot-${s + 1}`) : css("--dot-extra"));

function render() {
  if(!G.st)return;
  const geo=G.geo, reviewing=G.cursor!=null, k=G.cursor??G.frames.length-1;
  const st=G.frames[k], c=$("arena"), ctx=c.getContext("2d"), cs=G.cell;
  const cleared=new Set(st.cleared);
  const now=performance.now();
  const glide=G.replaying&&k>0?Math.min(1,(now-G.frameTime)/(G.st.done?140:320)):1;
  const f=reviewing?glide:Math.min(1,Math.max(0,(fx.motionTime(now)-G.tickAt)/G.tickDur));
  const origin=reviewing?G.hist[Math.max(0,k-1)]:G.prev;
  const at=i=>origin[i].map((v,j)=>v+(st.positions[i][j]-v)*f);
  const reveal=G.st.done?G.st.reveal:null;
  const zoom=fx.camera(now,at,reveal && !reviewing?reveal.hider_slot:-1,G.revealAt);
  ctx.save();
  if(zoom){
    const [x,y]=zoom.point;
    const z=zoom.scale;
    ctx.translate(Math.min(0,Math.max(c.width*(1-z),c.width/2-(x+.5+G.scene.padX)*cs*z)),
                  Math.min(0,Math.max(c.height*(1-z),c.height/2-(y+.5+G.scene.padY)*cs*z)));
    ctx.scale(z,z);
    ctx.filter="saturate(22%) brightness(74%)";
  }
  ctx.drawImage(G.night?G.scene.night:G.scene.background,(G.scene.padX-G.scene.fullPad)*cs,0);
  ctx.filter="none";
  ctx.translate(G.scene.padX*cs,G.scene.padY*cs);
  G.scene.ambient(ctx,fx.motionTime(now),G.night);
  const mission = reveal ? reveal.mission : [];
  Object.entries(geo.stations).forEach(([n, [x, y]]) => {  // crisp station names (+ mission order after the reveal)
    const mi = mission.indexOf(n);
    const credited = mi>=0 && reveal.credit_ticks[mi]<k;
    const lit = credited || fx.station(ctx,n,x,y,cs,fx.motionTime(now));
    ctx.font = `700 ${cs * 0.42}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    const label = (mi >= 0 ? `${credited?"✓ ":""}${mi + 1}. ` : "") + stationTitle(n);
    const w = ctx.measureText(label).width + 8, h = cs * 0.55;
    const lx = Math.min(Math.max((x + .5) * cs, w / 2 + 2), c.width - w / 2 - 2), ly = Math.max(h + 1, y * cs - cs * 0.66);
    ctx.fillStyle = lit ? "#ffda62" : mi >= 0 ? "#fac4cc" : "rgba(28,28,34,0.72)"; rr(ctx, lx - w / 2, ly - h, w, h, 5); ctx.fill();
    ctx.fillStyle = lit || mi >= 0 ? "#1c1c22" : "#fff4cc"; ctx.fillText(label, lx, ly - 1);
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
    const pts = path || G.hist.slice(from,k+1).map((f) => f[slot]);
    if (pts.length < 2) return;
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.setLineDash(dash || []);
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo((x + .5) * cs, (y + .5) * cs) : ctx.moveTo((x + .5) * cs, (y + .5) * cs)));
    ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]);
  };
  const lastTrack = st.events.filter((e) => e.type === "track").pop();
  const hiderSlot = reveal ? reveal.hider_slot : -1;
  if (reveal) trail(reveal.hider_slot, 0, G.night?"#ff92a7":"#b32851", 5, 0.95, [], reveal.path.slice(0,k+1));

  if (st.tracked >= 0 && lastTrack) trail(st.tracked, lastTrack.t, slotColor(st.tracked), 4, 0.9);
  if (!reveal && G.sel >= 0) trail(G.sel, Math.max(0, k - TRAIL), slotColor(G.sel), 2.5, 0.75);
  const dir=reviewing?st.positions.map(([x,y],i)=>{
    const [a,b]=G.hist[Math.max(0,k-1)][i];return Math.atan2(x-a,y-b);
  }):G.dir;
  const walking=reviewing?st.positions.map(([x,y],i)=>origin[i][0]!==x||origin[i][1]!==y):G.moving;
  G.scene.crowd(ctx,st.positions.length,at,dir,walking,f,fx.motionTime(now));
  const order = st.positions.map((_, i) => i).sort((p, q) => at(p)[1] - at(q)[1]);  // draw back-to-front
  order.forEach((s) => {
    const [fx, fy] = at(s);
    const cx = (fx + .5) * cs, cy = (fy + .5) * cs, r = cs * 0.34, cl = cleared.has(s);
    const bx = cx + cs*.32, by = cy - cs*.55;
    ctx.beginPath();ctx.arc(bx,by,cs*.28,0,Math.PI*2);
    ctx.fillStyle=cl?"#666":"#142539";ctx.fill();
    ctx.strokeStyle=book.color(s)||slotColor(s);ctx.lineWidth=book.color(s)?6:3;ctx.stroke();
    ctx.fillStyle="#fff";ctx.font="800 "+cs*.36+"px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillText(nameOf(s)[0],bx,by);
    if(book.color(s)){
      ctx.strokeStyle=book.color(s);ctx.lineWidth=4;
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
    if (s === G.sel) { ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(cx, cy, r + 9, 0, 2 * Math.PI); ctx.stroke(); }
  });
  fx.crosshair(ctx,at,cs,now);
  ctx.restore();
  if(G.panelState!==st || G.panelSelection!==G.sel || G.panelCursor!==G.cursor || G.panelPending!==G.pending){
    G.panelState=st; G.panelSelection=G.sel; G.panelCursor=G.cursor; G.panelPending=G.pending;
    renderPanel(st);
  }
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
    ? `<span class="chip" style="background:${slotColor(G.sel)}"></span> ${nameOf(G.sel)}${st.cleared.includes(G.sel) ? " (cleared)" : ""} · trail = last ${TRAIL} ticks`
    : "Select a runner to track or accuse. Select the ground to send a pulse.";
  $("pending").textContent = G.pending ? `Queued for next tick: ${G.pending.kind} ${G.pending.arg}` : "";
  $("hint").textContent = replay ? "Recorded footage · Your live case is paused." : G.st.done?"Open Report to see the mission and your deductions.":"Space   Play / pause     ·     M   Sound     ·     Select a runner or the ground for actions";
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

// Review consumes stored public frames only. Never call the simulator while scrubbing.
let lastFrame=0,lastTick=-1;
function animate(now){
  if(G.st && !document.hidden){
    if(G.replaying && now-G.frameTime>=(G.st.done?140:320)){
      G.frameTime=now;
      if(G.cursor<G.frames.length-1)G.cursor++;
      if(G.cursor===G.frames.length-1)G.replaying=false;
      timeline();
      render();
    }
    const cinematic=fx.active() || now-G.revealAt<1700;
    const moving=G.replaying||now-G.tickAt<G.tickDur || lastTick!==G.tickAt;
    const ambient=G.playing&&!matchMedia("(prefers-reduced-motion: reduce)").matches;
    if(now-lastFrame>=(cinematic||moving?32:85) && (cinematic||moving||ambient)){
      fx.advance(now);
      render();lastFrame=now;
      if(now-G.tickAt>=G.tickDur)lastTick=G.tickAt;
    }
  }
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
boot();
