/* Original pixel art for the ANOMALY play page, generated in code (no external assets).
   License: CC0 / public domain — written for this project.

   The scene is drawn at 10 px per grid cell into a 240x180 buffer and scaled up with smoothing off. */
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

    // station pads: metal ring, glowing amber core, halo on the paving
    Object.values(geo.stations).forEach(([x, y]) => {
      const cx = x * P + 4.5, cy = y * P + 4.5;
      for (let j = -1; j <= P; j++) for (let i = -1; i <= P; i++) {
        const d = Math.hypot(x * P + i - cx, y * P + j - cy);
        let c = null;
        if (d <= 1.6) c = "#fff1b8";
        else if (d <= 2.6) c = "#ffd25e";
        else if (d <= 3.4) c = "#f2a600";
        else if (d <= 4.4) c = d <= 3.9 ? "#3d3d46" : "#5c5c68";
        else if (d <= 5.6) { g.fillStyle = "rgba(242,166,0,0.22)"; g.fillRect(x * P + i, y * P + j, 1, 1); }
        if (c) px(x * P + i, y * P + j, c);
      }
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

  return { P, buildScene, runner, dirOf };
})();
