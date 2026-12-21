/* Original pixel art for the ANOMALY play page, generated in code (no external assets).
   License: CC0 / public domain — written for this project.

   The scene is drawn at 10 px per grid cell (W*10 x H*10 buffer) and scaled up with smoothing off. */
"use strict";

const PX = (() => {
  const P = 10; // art pixels per grid cell

  // deterministic hash -> [0, 1)
  const hash = (a, b, c = 0) => {
    let h = (a * 374761393 + b * 668265263 + c * 2147483647) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  const shade = (hex, f) => {  // f < 1 darker, > 1 lighter
    const n = parseInt(hex.slice(1), 16);
    const ch = (v) => Math.max(0, Math.min(255, Math.round(f >= 1 ? v + (255 - v) * (f - 1) : v * f)));
    return "#" + [n >> 16, (n >> 8) & 255, n & 255].map((v) => ch(v).toString(16).padStart(2, "0")).join("");
  };


  /* ---------------------------------------------------------------- station landmarks (12x12; k = outline) */
  const STATION_ART = {
    A: { title: "Fountain", pal: { s: "#d9d3c7", S: "#a39d91", w: "#4aa3df", W: "#d8f1ff", b: "#2f7fbf" }, grid: [
      "....W..W....",
      ".....WW.....",
      "....W.bW....",
      ".....SS.....",
      ".kkkkkkkkkk.",
      "kssssssssssk",
      "kSwwWwwwbwSk",
      "kSwbwwwWwwSk",
      "kSwWwwbwwwSk",
      "kssssssssssk",
      ".kSSSSSSSSk.",
      "..kkkkkkkk.."] },
    B: { title: "Café", pal: { r: "#d64545", w: "#f4efe6", p: "#6b4a2e", t: "#b07d4f", T: "#7d5533", c: "#ffffff" }, grid: [
      "...kkkkkk...",
      "..krwrwrwrk.",
      ".krwrwrwrwrk",
      "kkkkkkkkkkkk",
      ".....pp.....",
      ".....pp.....",
      "..c..pp..c..",
      ".kttttttttk.",
      ".kTTTTTTTTk.",
      "..kp....pk..",
      "..kp....pk..",
      "...k....k..."] },
    C: { title: "Newsstand", pal: { g: "#2f8f5b", G: "#226b43", b: "#8b5e34", i: "#2a2622", y: "#f2c94c", n: "#efebe0", m: "#6b4a2e" }, grid: [
      ".kkkkkkkkkk.",
      "kggGggGggGgk",
      "kGGGGGGGGGGk",
      ".kbbbbbbbbk.",
      ".kbiiiiiibk.",
      ".kbiynniybk.",
      ".kbiiiiiibk.",
      ".kmmmmmmmmk.",
      ".knnynnynnk.",
      ".kbbbbbbbbk.",
      ".kbkkkkkkbk.",
      ".kk......kk."] },
    D: { title: "Statue", pal: { a: "#7fa79a", A: "#5b8174", y: "#f2c94c", p: "#ddd7cb", P: "#a59f93" }, grid: [
      "........y...",
      ".......kyk..",
      ".....kk.ak..",
      "....kaakak..",
      "....kaAak...",
      "...kaaAak...",
      "...kaAAak...",
      "...kaAAak...",
      "...kaakak...",
      ".kkkkkkkkkk.",
      ".kppppppppk.",
      ".kPPPPPPPPk."] },
    E: { title: "Bus Stop", pal: { r: "#3d5a80", l: "#a9d6e5", n: "#8b5a2b", N: "#5f3d1d", b: "#257de0", w: "#ffffff" }, grid: [
      "kkkkkkkkkkbb",
      "krrrrrrrrkbw",
      "kkkkkkkkkkbb",
      "kllllllllk.k",
      "kl.ll.ll.k.k",
      "kllllllllk.k",
      "kl..l..llk.k",
      "knnnnnnnnk.k",
      "kNNNNNNNNk.k",
      "kk......kk.k",
      "k........k.k",
      "k........k.k"] },
    F: { title: "Ice Cream", pal: { p: "#f48fb1", y: "#ffe082", w: "#fffaf0", c: "#ee7fac", m: "#8fd3b6", C: "#c98b4f", o: "#3a3a3a" }, grid: [
      "...kkkkkk...",
      "..kpypypyk..",
      ".kpypypypyk.",
      "kkkkkkkkkkkk",
      ".....kk.....",
      ".kkkkkkkkkk.",
      ".kwcwwmwwyk.",
      ".kwCwwCwwCk.",
      ".kwwwwwwwwk.",
      ".kkkkkkkkkk.",
      "..kok..kok..",
      "...k....k..."] },
  };
  Object.values(STATION_ART).forEach((a) => console.assert(a.grid.length === 12 && a.grid.every((r) => r.length === 12), a.title));

  /* ---------------------------------------------------------------- scene: plaza, hedge planters, station pads */
  function buildScene(geo) {
    const W = geo.width, H = geo.height;
    const cv = document.createElement("canvas");
    cv.width = W * P; cv.height = H * P;
    const g = cv.getContext("2d");
    const px = (x, y, c) => { g.fillStyle = c; g.fillRect(x, y, 1, 1); };
    const wall = new Set(geo.walls.map(([x, y]) => x + "," + y));
    const isWall = (x, y) => wall.has(x + "," + y);

    // paving stones: warm grey slabs, mortar lines, specks and the odd crack
    const stones = ["#b9b2a6", "#b4ac9f", "#bfb8ac", "#aea698", "#b7b0a2"];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const base = stones[Math.floor(hash(x, y) * stones.length)];
      g.fillStyle = base; g.fillRect(x * P, y * P, P, P);
      g.fillStyle = "#978f82"; g.fillRect(x * P + P - 1, y * P, 1, P); g.fillRect(x * P, y * P + P - 1, P, 1);
      g.fillStyle = shade(base, 1.08); g.fillRect(x * P, y * P, P - 1, 1);
      for (let i = 0; i < 4; i++) {
        const sx = Math.floor(hash(x, y, i + 1) * 8), sy = Math.floor(hash(y, x, i + 7) * 8);
        px(x * P + sx, y * P + sy, hash(x, y, i + 20) < 0.5 ? shade(base, 0.9) : shade(base, 1.1));
      }
      if (hash(x, y, 99) < 0.06) {  // crack
        let cx = x * P + 2 + Math.floor(hash(x, y, 98) * 5), cy = y * P + 2;
        for (let i = 0; i < 5; i++) { px(cx, cy, "#8a8275"); cx += hash(x, y, 50 + i) < 0.5 ? 1 : 0; cy += 1; }
      }
    }
    // soft drop shadows under the planters (offset down-right)
    g.fillStyle = "rgba(40,30,20,0.28)";
    geo.walls.forEach(([x, y]) => g.fillRect(x * P + 2, y * P + 3, P, P));

    // hedge planters: stone rim on exposed edges, leafy hedge inside, a few flowers
    geo.walls.forEach(([x, y]) => {
      const X = x * P, Y = y * P;
      const up = isWall(x, y - 1), dn = isWall(x, y + 1), lf = isWall(x - 1, y), rt = isWall(x + 1, y);
      g.fillStyle = "#3e7a39"; g.fillRect(X, Y, P, P);
      for (let j = 0; j < P; j++) for (let i = 0; i < P; i++) {
        const r = hash(X + i, Y + j, 5);
        if (r < 0.22) px(X + i, Y + j, "#52964a");
        else if (r < 0.34) px(X + i, Y + j, "#2f6129");
        else if (r < 0.355) px(X + i, Y + j, hash(X + i, Y + j, 6) < 0.5 ? "#f2c94c" : "#ee8fb4");
      }
      const rim = "#8f8b84", hi = "#cfcac1", lo = "#615d57";
      if (!up) { g.fillStyle = hi; g.fillRect(X, Y, P, 1); g.fillStyle = rim; g.fillRect(X, Y + 1, P, 1); }
      if (!dn) { g.fillStyle = rim; g.fillRect(X, Y + P - 2, P, 1); g.fillStyle = lo; g.fillRect(X, Y + P - 1, P, 1); }
      if (!lf) { g.fillStyle = hi; g.fillRect(X, Y, 1, P); g.fillStyle = rim; g.fillRect(X + 1, Y + (up ? 0 : 1), 1, P - (up ? 0 : 1) - (dn ? 0 : 1)); }
      if (!rt) { g.fillStyle = rim; g.fillRect(X + P - 2, Y + (up ? 0 : 1), 1, P - (up ? 0 : 1) - (dn ? 0 : 1)); g.fillStyle = lo; g.fillRect(X + P - 1, Y, 1, P); }
    });

    // stations: a soft amber pad on the paving, then the landmark's own pixel art (12x12, overhangs the cell by 1 px)
    Object.entries(geo.stations).forEach(([name, [x, y]]) => {
      const cx = x * P + 4.5, cy = y * P + 4.5;
      for (let j = -2; j <= P + 1; j++) for (let i = -2; i <= P + 1; i++) {
        const d = Math.hypot(x * P + i - cx, y * P + j - cy);
        if (d <= 6.4) { g.fillStyle = d <= 5.2 ? "rgba(255,196,64,0.30)" : "rgba(255,196,64,0.14)"; g.fillRect(x * P + i, y * P + j, 1, 1); }
      }
      const art = STATION_ART[name];
      if (!art) return;
      g.fillStyle = "rgba(40,30,20,0.25)";  // contact shadow
      g.fillRect(x * P, y * P + 9, 11, 2);
      art.grid.forEach((row, j) => row.split("").forEach((ch, i) => {
        if (ch !== ".") px(x * P - 1 + i, y * P - 2 + j, art.pal[ch] || "#1c1c22");
      }));
    });
    return cv;
  }

  /* ---------------------------------------------------------------- runner sprites (8x8, facing up, + outline) */
  const IDLE = ["...ss...", "..hhhh..", "..hhhh..", ".cccccc.", "cdccccdc", "s.cccc.s", "..pppp..", "..p..p.."];
  const RUN = ["...ss.s.", "..hhhhc.", "..hhhh..", ".cccccc.", "cdccccd.", "c.cccc..", "s.pppp..", ".....p.."];
  const mirror = (g) => g.map((r) => r.split("").reverse().join(""));
  const rot = (g) => g[0].split("").map((_, i) => g.map((r) => r[i]).reverse().join(""));  // 90° clockwise
  const FRAMES = [IDLE, RUN, mirror(RUN)];
  const HAIR = ["#3b2416", "#1d1b1b", "#c8962e", "#7a3e1d", "#5f5a55", "#a8452a"];
  const SKIN = ["#f1c8a0", "#c68a5e", "#8d5a3b", "#e8b48a", "#d9a074"];
  const cache = new Map();

  /** dir: 0 up, 1 right, 2 down, 3 left; frame: 0 idle, 1/2 running */
  function runner(slot, shirt, dir, frame, gray) {
    const key = [slot, shirt, dir, frame, gray].join("|");
    if (cache.has(key)) return cache.get(key);
    let grid = FRAMES[frame];
    for (let i = 0; i < dir; i++) grid = rot(grid);
    const shirtC = gray ? "#9b9b9b" : shirt;
    const col = { s: SKIN[slot % SKIN.length], h: HAIR[(slot * 7 + 3) % HAIR.length], c: shirtC, d: shade(shirtC, 0.72), p: "#2b2f4a" };
    const cv = document.createElement("canvas");
    cv.width = 10; cv.height = 10;
    const g = cv.getContext("2d");
    const filled = (x, y) => x >= 0 && y >= 0 && x < 8 && y < 8 && grid[y][x] !== ".";
    for (let y = -1; y <= 8; y++) for (let x = -1; x <= 8; x++) {
      if (filled(x, y)) { g.fillStyle = col[grid[y][x]]; g.fillRect(x + 1, y + 1, 1, 1); }
      else if (filled(x - 1, y) || filled(x + 1, y) || filled(x, y - 1) || filled(x, y + 1)) {
        g.fillStyle = "#1c1c22"; g.fillRect(x + 1, y + 1, 1, 1);  // outline
      }
    }
    cache.set(key, cv);
    return cv;
  }

  const dirOf = (dx, dy, prev) => {
    if (dx === 0 && dy === 0) return prev;
    if (Math.abs(dx) >= Math.abs(dy)) return dx > 0 ? 1 : 3;
    return dy < 0 ? 0 : 2;
  };

  const stationTitle = (n) => (STATION_ART[n] ? STATION_ART[n].title : n);
  return { P, buildScene, runner, dirOf, stationTitle };
})();
