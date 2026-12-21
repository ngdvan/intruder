/* ANOMALY play page sound: footsteps, adaptive music and effects, all synthesized with the Web Audio API
   (no audio files). License: CC0 / public domain — written for this project.

   Intensity is a function of PUBLIC game state only (tick / horizon, guesses left), so the audio never hints at
   which runner is the Hider. */
"use strict";

const SND = (() => {
  let ctx = null, master, music, sfx, noiseBuf, timer = null;
  let on = true;
  try { on = localStorage.getItem("anomaly_sound") !== "off"; } catch (e) { /* storage unavailable */ }
  const S = { playing: false, paused: false, intensity: 0, step: 0, nextAt: 0 };

  function init() {
    if (ctx) return true;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    ctx = new AC();
    master = ctx.createGain(); master.gain.value = on ? 0.8 : 0; master.connect(ctx.destination);
    const comp = ctx.createDynamicsCompressor(); comp.connect(master);
    music = ctx.createGain(); music.gain.value = 0.55; music.connect(comp);
    sfx = ctx.createGain(); sfx.gain.value = 0.9; sfx.connect(comp);
    noiseBuf = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const d = noiseBuf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    return true;
  }

  /* ---------------------------------------------------------------- building blocks */
  const env = (g, t, a, peak, dec) => {  // attack -> exponential decay
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + a);
    g.gain.exponentialRampToValueAtTime(0.0001, t + a + dec);
  };
  function tone(dest, t, { type = "sine", f = 440, f2 = null, a = 0.005, peak = 0.2, dec = 0.2, cut = null, q = 1, pan = 0, detune = 0 }) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type; o.frequency.setValueAtTime(f, t); o.detune.value = detune;
    if (f2) o.frequency.exponentialRampToValueAtTime(f2, t + a + dec);
    let node = o;
    if (cut) { const fl = ctx.createBiquadFilter(); fl.type = "lowpass"; fl.frequency.value = cut; fl.Q.value = q; o.connect(fl); node = fl; }
    node.connect(g);
    const p = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    if (p) { p.pan.value = pan; g.connect(p); p.connect(dest); } else g.connect(dest);
    env(g, t, a, peak, dec);
    o.start(t); o.stop(t + a + dec + 0.05);
  }
  function noise(dest, t, { type = "bandpass", f = 1000, f2 = null, q = 1, a = 0.002, peak = 0.2, dec = 0.05, pan = 0, rate = 1 }) {
    const s = ctx.createBufferSource(), fl = ctx.createBiquadFilter(), g = ctx.createGain();
    s.buffer = noiseBuf; s.playbackRate.value = rate;
    fl.type = type; fl.frequency.setValueAtTime(f, t); fl.Q.value = q;
    if (f2) fl.frequency.exponentialRampToValueAtTime(f2, t + a + dec);
    s.connect(fl); fl.connect(g);
    const p = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    if (p) { p.pan.value = pan; g.connect(p); p.connect(dest); } else g.connect(dest);
    env(g, t, a, peak, dec);
    s.start(t, Math.random() * 0.5); s.stop(t + a + dec + 0.05);
  }
  const hz = (midi) => 440 * Math.pow(2, (midi - 69) / 12);

  /* ---------------------------------------------------------------- music: 16-step sequencer, A minor */
  const BASS = [45, 45, 57, 45, 48, 45, 52, 45, 45, 45, 57, 45, 43, 43, 50, 43];   // A2 .. G2 turnaround
  const ARP = [69, 72, 76, 72, 69, 72, 76, 79, 67, 71, 74, 71, 67, 71, 74, 77];
  const tempo = () => 84 + 64 * S.intensity;                                        // BPM
  function schedule() {
    if (!S.playing) return;
    while (S.nextAt < ctx.currentTime + 0.12) {
      playStep(S.step % 16, S.nextAt);
      S.nextAt += 60 / tempo() / 4;
      S.step++;
    }
  }
  function playStep(i, t) {
    const k = S.intensity, beat = i % 4 === 0, bar = Math.floor(S.step / 16);
    // drone pad, re-struck each bar: low A with a fifth; the filter opens as time runs out
    if (i === 0) {
      const len = 16 * 60 / tempo() / 4;
      [33, 40].forEach((m, j) => tone(music, t, { type: "sawtooth", f: hz(m), a: 0.3, peak: 0.05, dec: len, cut: 220 + 900 * k, detune: j ? 6 : -6 }));
      if (k > 0.8) tone(music, t, { type: "sawtooth", f: hz(46), a: 0.4, peak: 0.025, dec: len, cut: 500 + 900 * k });  // Bb: dissonant b2
    }
    // bass ostinato (8ths early, 16ths late)
    if (i % 2 === 0 || k > 0.55)
      tone(music, t, { type: "sawtooth", f: hz(BASS[i] - 12), a: 0.004, peak: 0.13, dec: 0.16, cut: 300 + 1500 * k, q: 6 });
    // kick on beats once things get going
    if (beat && k > 0.12) tone(music, t, { f: 120, f2: 40, a: 0.002, peak: 0.5 + 0.3 * k, dec: 0.18 });
    // snare-ish noise on 2 and 4 later on
    if ((i === 4 || i === 12) && k > 0.45) noise(music, t, { f: 1800, q: 0.7, peak: 0.12 + 0.1 * k, dec: 0.12 });
    // hats: 8ths after a third of the game, 16ths near the end
    if ((k > 0.3 && i % 2 === 0) || k > 0.7) noise(music, t, { type: "highpass", f: 7000, peak: i % 4 === 2 ? 0.07 : 0.04, dec: 0.03, pan: 0.3 });
    // arpeggio enters halfway, an octave up in the last fifth
    if (k > 0.5 && (i % 2 === 0 || k > 0.75))
      tone(music, t, { type: "square", f: hz(ARP[(i + bar * 3) % 16] + (k > 0.8 ? 12 : 0)), a: 0.003, peak: 0.035, dec: 0.12, cut: 2400, pan: -0.25 });
    // ticking clock in the last 40%
    if (k > 0.6 && i % 4 === 2) tone(music, t, { type: "triangle", f: 2093, a: 0.001, peak: 0.05, dec: 0.03, pan: 0.4 });
    // heartbeat in the final stretch (lub-dub every beat)
    if (k > 0.85 && beat) {
      tone(music, t, { f: 70, f2: 45, a: 0.004, peak: 0.45, dec: 0.12 });
      tone(music, t + 0.14, { f: 62, f2: 40, a: 0.004, peak: 0.3, dec: 0.12 });
    }
  }

  /* ---------------------------------------------------------------- public api */
  return {
    get on() { return on; },
    toggle() {
      on = !on;
      try { localStorage.setItem("anomaly_sound", on ? "on" : "off"); } catch (e) { /* storage unavailable */ }
      if (ctx) master.gain.setTargetAtTime(on ? 0.8 : 0, ctx.currentTime, 0.05);
      if (on && ctx && ctx.state === "suspended") ctx.resume();
      return on;
    },
    /* call from a user gesture (New game) so browsers allow audio */
    start() {
      if (!init()) return;
      if (ctx.state === "suspended") ctx.resume();
      S.playing = true; S.paused = false; S.intensity = 0; S.step = 0; S.nextAt = ctx.currentTime + 0.1;
      music.gain.setTargetAtTime(0.55, ctx.currentTime, 0.1);
      clearInterval(timer); timer = setInterval(schedule, 25);
    },
    /* public state only: tick, horizon, guesses left / max */
    setState(t, horizon, guessesLeft, guessesMax) {
      const time = Math.min(1, t / horizon);
      const g = guessesMax > 0 ? 1 - guessesLeft / guessesMax : 0;   // pressure from used-up guesses
      S.intensity = Math.min(1, time * 0.9 + 0.12 * g * time + 0.02);
    },
    setPaused(p) {
      if (!ctx || !S.playing) return;
      S.paused = p;
      music.gain.setTargetAtTime(p ? 0.2 : 0.55, ctx.currentTime, 0.15);
    },
    /* footsteps: two light taps per moving runner per tick, panned by x; spread over the glide `dur` seconds */
    steps(moves, width, dur) {
      if (!ctx || !on || ctx.state !== "running") return;
      const t0 = ctx.currentTime + 0.01, n = moves.length;
      if (!n) return;
      const peak = Math.min(0.12, 0.22 / Math.sqrt(n));
      moves.slice(0, 12).forEach(([x, slot], j) => {
        const pan = width > 1 ? (x / (width - 1)) * 1.4 - 0.7 : 0;
        const base = 900 + ((slot * 137) % 500);                       // each runner has its own shoe
        const off = (j / n) * dur * 0.15 + Math.random() * 0.02;
        for (let k = 0; k < 2; k++)
          noise(sfx, t0 + off + k * dur * 0.5, { f: base * (k ? 0.85 : 1), q: 2.5, a: 0.002, peak, dec: 0.045, pan });
      });
    },
    event(e) {
      if (!ctx || !on || ctx.state !== "running") return;
      const t = ctx.currentTime + 0.01;
      if (e.type === "pulse") {
        const pull = e.mode === "pull";
        noise(sfx, t, { type: "bandpass", f: pull ? 300 : 3000, f2: pull ? 3000 : 250, q: 1.5, a: 0.02, peak: 0.5, dec: 0.45 });
        tone(sfx, t, { type: "sine", f: pull ? 110 : 330, f2: pull ? 330 : 90, a: 0.01, peak: 0.3, dec: 0.4 });
      } else if (e.type === "track") {
        [0, 0.09].forEach((d, i) => tone(sfx, t + d, { type: "triangle", f: i ? 1568 : 1175, a: 0.003, peak: 0.15, dec: 0.12 }));
      } else if (e.type === "accuse_wrong") {
        tone(sfx, t, { type: "sawtooth", f: 140, f2: 90, a: 0.005, peak: 0.25, dec: 0.4, cut: 900 });
        tone(sfx, t, { type: "square", f: 147, f2: 95, a: 0.005, peak: 0.12, dec: 0.4, cut: 700 });
      }
    },
    end(win) {
      if (!ctx) return;
      S.playing = false; clearInterval(timer);
      music.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.2);
      if (!on) return;
      const t = ctx.currentTime + 0.05;
      const notes = win ? [69, 73, 76, 81] : [69, 68, 65, 57];          // A major arpeggio / falling minor
      notes.forEach((m, i) => tone(sfx, t + i * 0.13, { type: win ? "triangle" : "sawtooth", f: hz(m), a: 0.01, peak: 0.22,
        dec: i === 3 ? 0.9 : 0.25, cut: win ? null : 1200 }));
    },
  };
})();
