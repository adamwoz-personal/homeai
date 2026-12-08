// Copyright (c) 2026 Adam Wosotowsky
// SPDX-License-Identifier: BUSL-1.1
// Licensed under the Business Source License 1.1; see LICENSE at the
// repository root. Converts to Apache-2.0 on 2030-09-15.
//
// Jarvis's face for the phone (plans/ANDROID_APP_V1_PLAN.md step 5): a port of homeai/avatar/{scene,face}.py and the
// draw step of facegl.py to WebGL2. The geometry is not rebuilt here: tools/avatar/export_web.py bakes the desktop's
// buffers (face points, hair strands, rig fields) and shaders into face.json + face.bin, so the phone draws exactly
// what the desktop draws. Keep the numbers below in step with the Python; tests/test_avatar_web.py checks them.
//
// Runs in a browser (the app's WebView, headless Chromium for the golden test) and in node (logic tests).

"use strict";

// ---- scene.py ------------------------------------------------------------------------------------------------
const VISEME_OPEN = { rest: 0.0, PP: 0.0, FF: 0.15, TH: 0.3, DD: 0.3, SH: 0.35, RR: 0.4, KK: 0.35, OU: 0.55, AA: 1.0,
  EH: 0.7, IH: 0.5 };
const LOOK = { idle: [[0.20, 0.75, 1.00], 0.35], listening: [[0.35, 0.95, 1.00], 0.85],
  thinking: [[0.55, 0.55, 1.00], 0.55], speaking: [[0.25, 0.85, 1.00], 0.70], followup: [[0.35, 0.95, 0.85], 0.60],
  sleep: [[0.15, 0.35, 0.60], 0.12], muted: [[1.00, 0.30, 0.25], 0.40], offline: [[0.45, 0.45, 0.45], 0.10],
  generating: [[0.90, 0.70, 0.30], 0.55], mode_switching: [[0.90, 0.70, 0.30], 0.45], busy: [[0.55, 0.45, 0.85], 0.18] };
const MOTION = { listening: [1.0, 0.0, 0.0], thinking: [0.0, 1.0, 0.0], followup: [0.0, 0.0, 1.0],
  mode_switching: [0.0, 0.0, 1.0] };
// The phone's frame rates: like the desktop's FPS table while something happens, lower when still (battery).
const PHONE_FPS = { speaking: 60, listening: 60, thinking: 60, idle: 20, offline: 10, sleep: 10 };
const MOTION_OMEGA = 6.0, SWIRL_RATE = 1.6, RING_PERIOD_S = 1.6, COLOUR_OMEGA = 8.0, STALE_S = 1.0;
const LEVEL_FLOOR = 0.15, LOOKAHEAD_S = 0.040, JAW_OMEGA = 45.0;
const TWO_PI = 2 * Math.PI;
const NO_LEVEL = 0.6;       // a timeline without a loudness envelope (typed reply, no voice): voiced throughout

// ---- face.py -------------------------------------------------------------------------------------------------
function spring(x, v, target, omega, dt) {
  if (dt <= 0) return [x, v];
  const d = x - target, e = Math.exp(-omega * dt);
  return [target + (d + (v + omega * d) * dt) * e, (v - omega * (v + omega * d) * dt) * e];
}

const MOUTH_PARAMS = ["jaw_open", "lips_close", "lips_round", "lips_wide", "lip_bite", "teeth_show"];
const VISEME_PARAMS = {
  rest: {}, PP: { lips_close: 1.0 }, FF: { lip_bite: 1.0, jaw_open: 0.10, teeth_show: 0.8 },
  TH: { jaw_open: 0.25, teeth_show: 0.7 }, DD: { jaw_open: 0.30, lips_wide: 0.25, teeth_show: 0.6 },
  SH: { jaw_open: 0.22, lips_round: 0.6, teeth_show: 0.5 }, RR: { jaw_open: 0.30, lips_round: 0.45 },
  KK: { jaw_open: 0.40 }, OU: { jaw_open: 0.35, lips_round: 1.0 }, AA: { jaw_open: 1.00, teeth_show: 0.3 },
  EH: { jaw_open: 0.60, lips_wide: 0.35, teeth_show: 0.5 }, IH: { jaw_open: 0.30, lips_wide: 0.85, teeth_show: 0.8 },
};
const CLOSURES = new Set(["PP", "FF"]);
const HOLD_S = 0.040, JAW_LEAD_S = 0.040, LIP_LEAD_S = 0.060, LEVEL_ONLY_JAW = 0.7;
const OMEGA = { jaw_open: 50.0, lips_close: 60.0, lips_round: 45.0, lips_wide: 45.0, lip_bite: 60.0, teeth_show: 30.0,
  gaze_x: 45.0, gaze_y: 45.0, brow_raise: 14.0, brow_frown: 14.0, head_yaw: 3.0, head_pitch: 3.0, head_roll: 3.0,
  bright: 5.0, grey: 5.0, hair_amp: 4.0, hair_speed: 3.0, eye_tint: 5.0 };
const EYES_CLOSE_OMEGA = 5.0, EYES_OPEN_OMEGA = 16.0;
const HAIR_PHASE_WRAP = TWO_PI * 1000;
const BLINK_EVERY_S = [3.0, 6.0], BLINK_CLOSE_S = 0.07, BLINK_HOLD_S = 0.03, BLINK_OPEN_S = 0.12, DOUBLE_BLINK = 0.15;
const BLINK_S = BLINK_CLOSE_S + BLINK_HOLD_S + BLINK_OPEN_S;
const GAZE_LIMIT = 1.0, HEAD_LIMIT = 0.2;

function sf(o = {}) {
  return Object.assign({ eyes: 0.0, gaze: [0.0, 0.0, 0.25, 0.15, 0.7, 2.5], brows: [0.0, 0.0], head: [0.0, 0.0, 0.0],
    drift: 1.0, breathe: [0.012, 4.0], bright: 1.0, grey: 0.0, hair: [0.6, 1.0], eye_tint: 0.25 }, o);
}
const FACE_STATES = {
  idle: sf(),
  listening: sf({ eyes: -0.18, gaze: [0.0, 0.0, 0.04, 0.03, 0.8, 2.0], brows: [0.35, 0.0], hair: [1.6, 1.25], eye_tint: 0.55 }),
  thinking: sf({ gaze: [0.5, 0.55, 0.08, 0.06, 1.2, 2.8], brows: [0.15, 0.35], head: [0.0, -0.03, -0.03], hair: [1.0, 0.9],
    eye_tint: 0.9 }),
  speaking: sf({ gaze: [0.0, 0.0, 0.12, 0.08, 1.0, 3.0], drift: 0.6, hair: [1.2, 1.0], eye_tint: 0.35 }),
  followup: sf({ eyes: -0.08, gaze: [0.0, 0.0, 0.05, 0.03, 1.0, 2.5], brows: [0.2, 0.0], head: [0.0, 0.0, 0.07],
    hair: [1.0, 1.1], eye_tint: 0.5 }),
  sleep: sf({ eyes: 1.0, drift: 0.2, breathe: [0.02, 7.0], bright: 0.35, hair: [0.15, 0.5], eye_tint: 0.0 }),
  offline: sf({ eyes: 1.0, drift: 0.0, breathe: [0.0, 1.0], bright: 0.35, grey: 1.0, hair: [0.0, 0.3], eye_tint: 0.0 }),
  busy: sf({ eyes: 0.6, drift: 0.2, bright: 0.35, grey: 0.6, hair: [0.1, 0.4] }),
  mode_switching: sf({ gaze: [0.0, 0.3, 0.1, 0.05, 1.0, 2.0], bright: 0.7, hair: [0.8, 1.0], eye_tint: 0.7 }),
  muted: sf({ bright: 0.8, eye_tint: 0.6 }),
  generating: sf({ gaze: [0.4, 0.2, 0.1, 0.1, 1.0, 2.0], hair: [1.0, 1.0], eye_tint: 0.8 }),
};

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

function holdFilter(keys, holdS = HOLD_S) {
  const out = [];
  for (let i = 0; i < keys.length; i++) {
    const [t, cls, w] = keys[i];
    const nxt = i + 1 < keys.length ? keys[i + 1][0] : Infinity;
    if (out.length && nxt - t < holdS && !CLOSURES.has(cls)) continue;
    if (out.length && out[out.length - 1][1] === cls) {
      const last = out[out.length - 1];
      out[out.length - 1] = [last[0], cls, Math.max(last[2], w)];
      continue;
    }
    out.push([t, cls, w]);
  }
  return out;
}

function bisectRight(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (x < a[mid]) hi = mid; else lo = mid + 1; }
  return lo;
}

class Utterance {
  // data: the desktop's ``utterance`` event payload, or the phone's ``avatar.timeline`` body, plus ``start``.
  constructor(data, start) {
    this.start = start;
    const level = data.level || [];
    this.levelHz = data.level_hz || 60.0;
    const duration = (data.duration_ms != null ? data.duration_ms : level.length / this.levelHz * 1000) / 1000;
    this.end = start + duration;
    this.level = level;
    const bands = data.bands || {};
    this.low = bands.low || [];
    this.high = bands.high || [];
    const vis = data.visemes || [];
    this.visT = vis.map(v => v[0] / 1000);
    this.visOpen = vis.map(v => (v[1] in VISEME_OPEN ? VISEME_OPEN[v[1]] : 0.5) * v[2]);
    const held = holdFilter(vis.map(v => [v[0] / 1000, String(v[1]), Number(v[2])]));
    this.mouthT = held.map(k => k[0]); this.mouthCls = held.map(k => k[1]); this.mouthW = held.map(k => k[2]);
  }
  _sample(values, t) {
    const i = Math.floor((t - this.start) * this.levelHz);
    return i >= 0 && i < values.length ? values[i] / 255 : 0.0;
  }
  levelAt(t) { return this.level.length ? this._sample(this.level, t) : NO_LEVEL; }
  bandsAt(t) { return [this._sample(this.low, t), this._sample(this.high, t)]; }
  opennessAt(t) {
    const level = this.levelAt(t);
    if (!this.visT.length) return level;
    const i = bisectRight(this.visT, t - this.start) - 1;
    const shape = i >= 0 ? this.visOpen[i] : 0.0;
    if (level < LEVEL_FLOOR) return 0.0;
    return shape * (0.5 + 0.5 * level);
  }
}

function visemeAt(utterances, t) {
  for (const u of utterances) {
    if (u.start <= t && t < u.end) {
      const level = u.levelAt(t);
      if (!u.mouthT.length) return [null, 0.0, level, false];
      const i = bisectRight(u.mouthT, t - u.start) - 1;
      if (i < 0) return ["rest", 0.0, level, true];
      return [u.mouthCls[i], u.mouthW[i], level, true];
    }
  }
  return null;
}

function mouthTargets(utterances, t) {
  const out = {};
  for (const k of MOUTH_PARAMS) out[k] = 0.0;
  const jaw = visemeAt(utterances, t + JAW_LEAD_S);
  if (jaw !== null) {
    const [cls, w, level, has] = jaw;
    if (!has) out.jaw_open = LEVEL_ONLY_JAW * level;
    else if (level >= LEVEL_FLOOR) {
      const p = VISEME_PARAMS[cls] || VISEME_PARAMS.EH;
      out.jaw_open = (p.jaw_open || 0.0) * w * (0.5 + 0.5 * level);
      out.teeth_show = (p.teeth_show || 0.0) * w;
    }
  }
  const lips = visemeAt(utterances, t + LIP_LEAD_S);
  if (lips !== null && lips[3]) {
    const [cls, w] = lips;
    const p = VISEME_PARAMS[cls] || VISEME_PARAMS.EH;
    for (const k of ["lips_close", "lips_round", "lips_wide", "lip_bite"]) out[k] = (p[k] || 0.0) * (CLOSURES.has(cls) ? 1.0 : w);
  }
  out.jaw_open *= (1.0 - out.lips_close) * (1.0 - 0.7 * out.lip_bite);
  return out;
}

function blinkProfile(since) {
  if (since < 0) return 0.0;
  if (since < BLINK_CLOSE_S) { const x = since / BLINK_CLOSE_S; return x * x * (3 - 2 * x); }
  since -= BLINK_CLOSE_S;
  if (since < BLINK_HOLD_S) return 1.0;
  since -= BLINK_HOLD_S;
  if (since < BLINK_OPEN_S) { const x = 1 - since / BLINK_OPEN_S; return x * x * (3 - 2 * x); }
  return 0.0;
}

// Seeded PRNG (mulberry32): blinks and glances are random but repeatable; not Python's sequence.
function rng(seed) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return { random: next, uniform: (lo, hi) => lo + (hi - lo) * next() };
}

class FaceMotion {
  constructor(seed = 7) {
    this.rng = rng(seed);
    this.x = {}; this.v = {};
    for (const k in OMEGA) { this.x[k] = 0.0; this.v[k] = 0.0; }
    this.x.bright = 1.0;
    this.eyes = 0.0; this.eyesV = 0.0;
    this.blinkAt = null; this.nextBlink = null; this.nextSaccade = null;
    this.saccade = [0.0, 0.0]; this.side = 1.0; this.hairPhase = 0.0; this.state = null;
  }
  step(name, target, dt) {
    [this.x[name], this.v[name]] = spring(this.x[name], this.v[name], target, OMEGA[name], dt);
    return this.x[name];
  }
  nextBlinkAfter(now) { return now + this.rng.uniform(BLINK_EVERY_S[0], BLINK_EVERY_S[1]); }
  blinks(now, eyesTarget) {
    if (this.nextBlink === null) this.nextBlink = this.nextBlinkAfter(now);
    if (eyesTarget >= 0.5) { this.blinkAt = null; this.nextBlink = this.nextBlinkAfter(now); return 0.0; }
    if (now >= this.nextBlink) {
      this.blinkAt = this.nextBlink;
      const double = this.rng.random() < DOUBLE_BLINK;
      this.nextBlink = double ? this.blinkAt + BLINK_S + 0.08 : this.nextBlinkAfter(this.blinkAt);
    }
    return this.blinkAt !== null ? blinkProfile(now - this.blinkAt) : 0.0;
  }
  gaze(now, s, changed) {
    const [cx, cy, jx, jy, lo, hi] = s.gaze;
    if (changed || this.nextSaccade === null || now >= this.nextSaccade) {
      this.side = s.gaze[0] ? -this.side : 1.0;
      this.saccade = [this.side * cx + this.rng.uniform(-jx, jx), cy + this.rng.uniform(-jy, jy)];
      this.nextSaccade = now + this.rng.uniform(lo, hi);
    }
    return this.saccade;
  }
  update(now, dt, state, utterances = [], level = 0.0, low = 0.0) {
    const s = FACE_STATES[state] || FACE_STATES.idle;
    const changed = state !== this.state;
    this.state = state;
    const out = {};
    const mt = mouthTargets(utterances, now);
    for (const k of MOUTH_PARAMS) out[k] = this.step(k, mt[k], dt);
    const omega = s.eyes > this.eyes ? EYES_CLOSE_OMEGA : EYES_OPEN_OMEGA;
    [this.eyes, this.eyesV] = spring(this.eyes, this.eyesV, s.eyes, omega, dt);
    const blink = this.blinks(now, s.eyes);
    const lids = this.eyes + (1.0 - this.eyes) * blink;
    out.blink_l = out.blink_r = clamp(lids, -0.3, 1.0);
    const [gx, gy] = this.gaze(now, s, changed);
    out.gaze_x = clamp(this.step("gaze_x", gx, dt), -GAZE_LIMIT, GAZE_LIMIT);
    out.gaze_y = clamp(this.step("gaze_y", gy, dt), -GAZE_LIMIT, GAZE_LIMIT);
    out.brow_raise = this.step("brow_raise", clamp(s.brows[0] + 0.6 * low, 0.0, 1.0), dt);
    out.brow_frown = this.step("brow_frown", s.brows[1], dt);
    const [yaw, pitch, roll] = s.head;
    const d = s.drift, [amp, period] = s.breathe;
    const sway = [0.035 * Math.sin(0.23 * now) + 0.015 * Math.sin(0.61 * now + 1.0),
      0.020 * Math.sin(0.19 * now + 2.0) + amp * Math.sin(TWO_PI * now / period),
      0.012 * Math.sin(0.17 * now + 0.5)];
    out.head_yaw = clamp(this.step("head_yaw", yaw + sway[0] * d, dt), -HEAD_LIMIT, HEAD_LIMIT);
    out.head_pitch = clamp(this.step("head_pitch", pitch + sway[1], dt), -HEAD_LIMIT, HEAD_LIMIT);
    out.head_roll = clamp(this.step("head_roll", roll + sway[2] * d, dt), -HEAD_LIMIT, HEAD_LIMIT);
    out.bright = this.step("bright", s.bright, dt);
    out.grey = this.step("grey", s.grey, dt);
    out.eye_tint = this.step("eye_tint", s.eye_tint, dt);
    const [speed, hamp] = s.hair;
    out.hair_amp = this.step("hair_amp", hamp, dt);
    this.hairPhase = (this.hairPhase + this.step("hair_speed", speed, dt) * dt) % HAIR_PHASE_WRAP;
    out.hair_phase = this.hairPhase;
    out.glow = clamp(0.4 * level + 0.6 * out.jaw_open, 0.0, 1.0);
    return out;
  }
}

// The phone's scene: the desktop Scene without captions, sleep, recording or local modes (the app shows text).
class Scene {
  constructor(seed = 7) {
    this.state = "idle";
    this.utterances = [];
    this.open = 0.0; this.openV = 0.0;
    this.colour = LOOK.idle[0].slice(); this.hair = LOOK.idle[0].slice(); this.glow = LOOK.idle[1];
    this.motion = [0.0, 0.0, 0.0]; this.swirl = 0.0; this.last = null;
    this.face = new FaceMotion(seed);
  }
  setState(name) { if (name in LOOK) this.state = name; }
  play(data, start) {
    this.latest = new Utterance(data, start);
    this.utterances.push(this.latest); this.utterances.sort((a, b) => a.start - b.start);
  }
  /** Move the latest reply's timing by dt seconds (the phone learns when its audio really started only later). */
  shiftLast(dt) {
    if (!this.latest || !this.utterances.includes(this.latest)) return;
    this.latest.start += dt; this.latest.end += dt;
    this.utterances.sort((a, b) => a.start - b.start);
  }
  stop() { this.utterances = []; this.latest = null; }
  speakingAt(t) { return this.utterances.some(u => u.start <= t && t < u.end); }
  openTarget(t) { for (const u of this.utterances) if (u.start <= t && t < u.end) return u.opennessAt(t); return 0.0; }
  bandsAt(t) { for (const u of this.utterances) if (u.start <= t && t < u.end) return u.bandsAt(t); return [0.0, 0.0]; }
  fps(now) { return this.utterances.length ? 60 : (PHONE_FPS[this.state] || 30); }
  frame(now) {
    const dt = this.last === null ? 0.0 : Math.min(Math.max(now - this.last, 0.0), 0.25);
    this.last = now;
    this.utterances = this.utterances.filter(u => now < u.end + STALE_S);
    const shown = this.state;
    [this.open, this.openV] = spring(this.open, this.openV, this.openTarget(now + LOOKAHEAD_S), JAW_OMEGA, dt);
    const openness = clamp(this.open, 0.0, 1.0);
    const [low, high] = this.bandsAt(now + LOOKAHEAD_S);
    const [colour, glow] = LOOK[shown] || LOOK.idle;
    const k = 1 - Math.exp(-COLOUR_OMEGA * dt);
    this.colour = this.colour.map((c, i) => c + (colour[i] - c) * k);
    this.hair = this.hair.map((c, i) => c + (colour[i] - c) * k);
    this.glow += (glow - this.glow) * k;
    const km = 1 - Math.exp(-MOTION_OMEGA * dt);
    const goal = MOTION[shown] || [0.0, 0.0, 0.0];
    this.motion = this.motion.map((m, i) => m + (goal[i] - m) * km);
    const [ripple, swirl, ringAmp] = this.motion;
    this.swirl = (this.swirl + SWIRL_RATE * swirl * dt) % TWO_PI;
    let level = 0.0;
    for (const u of this.utterances) if (u.start <= now && now < u.end) { level = u.levelAt(now); break; }
    const params = this.face.update(now, dt, shown, this.utterances, level, low);
    return { state: shown, openness, colour: this.colour, hair_colour: this.hair, params, low, high,
      ripple, swirl: this.swirl, ring: ringAmp > 0.01 ? (now % RING_PERIOD_S) / RING_PERIOD_S : -1.0,
      ring_amp: ringAmp, base_glow: this.glow };
  }
}

// ---- facegl.py: hair helpers ---------------------------------------------------------------------------------
class HairWave {
  constructor() { this.wave = 0.0; this.last = null; }
  advance(hairPhase, ripple) {
    if (this.last !== null) {
      const step = (((hairPhase - this.last) % HAIR_PHASE_WRAP) + HAIR_PHASE_WRAP) % HAIR_PHASE_WRAP;
      this.wave = (((this.wave + step * (1.0 - 2.0 * ripple)) % TWO_PI) + TWO_PI) % TWO_PI;
    }
    this.last = hairPhase;
    return this.wave;
  }
}

class HairPulse {
  constructor(samples, hz, swellOmega) {
    this.samples = samples; this.hz = hz; this.swellOmega = swellOmega;
    this.ring = new Float32Array(samples * 4);
    this.reset();
  }
  reset() { this.ring.fill(0); this.head = 0; this.tick = null; this.swell = 0.0; }
  advance(t, low, high, openness) {
    const tick = Math.floor(t * this.hz);
    if (this.tick === null || tick < this.tick) { this.reset(); this.tick = tick - 1; }
    const steps = Math.min(tick - this.tick, this.samples);
    this.tick = tick;
    const k = 1.0 - Math.fround(Math.exp(-this.swellOmega / this.hz));
    for (let i = 0; i < steps; i++) {
      this.swell += (low - this.swell) * k;
      this.head = (this.head + 1) % this.samples;
      this.ring.set([low, high, openness, this.swell], this.head * 4);
    }
    return steps > 0;
  }
}

function view(side, w, h, zoom) {
  const sy = 2.0 * zoom / side;
  return [sy * h / Math.max(w, 1), sy, side / 2, side - 1.0 / sy];
}

// ---- the renderer (facegl.FaceRenderer.draw) -------------------------------------------------------------------
function es(src, fragment) {
  // GLSL 330 -> GLSL ES 3.00: the shaders are otherwise the desktop's, unchanged.
  const body = src.replace(/^\s*#version 330\s*\n/, "");
  return "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n" + body;
}

class Renderer {
  constructor(gl, meta, bin) {
    this.gl = gl; this.m = meta;
    const f32 = (o) => new Float32Array(bin, o.offset, o.count);
    const i32 = (o) => new Int32Array(bin, o.offset, o.count);
    this.rest = f32(meta.arrays.rest);
    this.fields = f32(meta.arrays.fields);
    this.verts = new Float32Array(this.rest.length);
    const c = meta.constants;
    this.wave = new HairWave();
    this.pulse = new HairPulse(c.HAIR_PULSE_SAMPLES, c.HAIR_PULSE_HZ, c.HAIR_SWELL_OMEGA);
    gl.enable(gl.BLEND);
    this.faceProg = this.program(meta.shaders.face_vertex, meta.shaders.dot_fragment);
    this.faceVao = gl.createVertexArray();
    gl.bindVertexArray(this.faceVao);
    this.attribI(this.faceProg, "idx", i32(meta.arrays.face_idx), 3);
    this.attribs(this.faceProg, f32(meta.arrays.face_attrs), [["w", 3], ["col", 3], ["size", 1], ["phase", 1],
      ["layer", 1], ["rigid", 2]]);
    this.facePoints = meta.arrays.face_idx.count / 3;
    this.hairProg = null;
    if (meta.arrays.hair && meta.arrays.hair.count) {
      this.hairProg = this.program(meta.shaders.hair_vertex, meta.shaders.dot_fragment);
      this.hairVao = gl.createVertexArray();
      gl.bindVertexArray(this.hairVao);
      this.attribs(this.hairProg, f32(meta.arrays.hair), [["root", 2], ["side", 1], ["len", 1], ["s", 1], ["phase", 1],
        ["size", 1], ["aim", 2], ["droop", 1], ["bend", 1]]);
      this.hairPoints = meta.arrays.hair.count / 11;
      this.pulseTex = this.texture(c.HAIR_PULSE_SAMPLES, gl.RGBA32F, gl.RGBA);
    }
    gl.bindVertexArray(null);
    this.vertsTex = this.texture(this.rest.length / 2, gl.RG32F, gl.RG);
  }
  program(vs, fs) {
    const gl = this.gl;
    const make = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("shader: " + gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, es(vs))); gl.attachShader(p, make(gl.FRAGMENT_SHADER, es(fs, true)));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("link: " + gl.getProgramInfoLog(p));
    p.u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const info = gl.getActiveUniform(p, i); p.u[info.name] = { loc: gl.getUniformLocation(p, info.name), type: info.type }; }
    return p;
  }
  attribI(prog, name, data, n) {
    const gl = this.gl, loc = gl.getAttribLocation(prog, name);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    if (loc < 0) return;
    gl.enableVertexAttribArray(loc); gl.vertexAttribIPointer(loc, n, gl.INT, 0, 0);
  }
  attribs(prog, data, layout) {
    const gl = this.gl;
    const stride = layout.reduce((a, l) => a + l[1], 0) * 4;
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    let off = 0;
    for (const [name, n] of layout) {
      const loc = gl.getAttribLocation(prog, name);
      if (loc >= 0) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, stride, off); }
      off += n * 4;
    }
  }
  texture(width, internal, format) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    t.width = width; t.internal = internal; t.format = format;
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, 1, 0, format, gl.FLOAT, null);
    return t;
  }
  upload(t, data) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, t.width, 1, t.format, gl.FLOAT, data);
  }
  set(prog, name, value) {
    const u = prog.u[name] || prog.u[name + "[0]"];
    if (!u) return;
    const gl = this.gl;
    if (u.type === gl.INT || u.type === gl.SAMPLER_2D) { gl.uniform1i(u.loc, value); return; }
    if (typeof value === "number") gl.uniform1f(u.loc, value);
    else if (value.length === 2) gl.uniform2f(u.loc, value[0], value[1]);
    else if (value.length === 3) gl.uniform3f(u.loc, value[0], value[1], value[2]);
    else gl.uniform4f(u.loc, value[0], value[1], value[2], value[3]);
  }
  deform(params) {
    const names = this.m.field_names, n = this.rest.length;
    this.verts.set(this.rest);
    for (let i = 0; i < names.length; i++) {
      const v = params[names[i]] || 0.0;
      if (!v) continue;
      const vf = Math.fround(v), base = i * n;
      for (let j = 0; j < n; j++) this.verts[j] = Math.fround(this.verts[j] + vf * this.fields[base + j]);
    }
    return this.verts;
  }
  teeth(verts, teethShow) {
    const faceH = this.m.geo.face_h;
    const gap = verts[14 * 2 + 1] - verts[13 * 2 + 1];
    const x = clamp((gap / faceH - 0.008) / 0.025, 0.0, 1.0);
    return teethShow * x * x * (3 - 2 * x);
  }
  // frame: Scene.frame() (or a golden frame from Python); pulseRing: optional {ring, head} to draw as given.
  draw(frame, t, w, h, pulseRing = null) {
    const gl = this.gl, m = this.m, c = m.constants, p = frame.params;
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.blendFunc(gl.ONE, gl.ONE);
    const verts = this.deform(p);
    this.upload(this.vertsTex, verts);
    const pxPerImg = h * m.zoom / m.side;
    const common = { pivot: m.geo.pivot, depth: c.HEAD_DEPTH * m.geo.face_h,
      head: [p.head_yaw || 0.0, p.head_pitch || 0.0, p.head_roll || 0.0], view: view(m.side, w, h, m.zoom),
      low: frame.low, high: frame.high };
    if (this.hairProg) {
      let head;
      if (pulseRing) { this.upload(this.pulseTex, pulseRing.ring); head = pulseRing.head; }
      else {
        if (this.pulse.advance(t, frame.low, frame.high, frame.openness)) this.upload(this.pulseTex, this.pulse.ring);
        head = this.pulse.head;
      }
      gl.useProgram(this.hairProg);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.pulseTex);
      const hp = p.hair_phase || 0.0;
      const u = Object.assign({}, common, { spread: c.HAIR_SPREAD, drop: c.HAIR_DROP, gravity: c.HAIR_GRAVITY,
        point_px: Math.max(1.5, 1.6 * pxPerImg * m.spacing), hair_phase: hp, hair_amp: p.hair_amp != null ? p.hair_amp : 1.0,
        hair_wave: frame.hair_wave != null ? frame.hair_wave : this.wave.advance(hp, frame.ripple),
        swirl: frame.swirl, ripple: frame.ripple, ring: frame.ring, ring_amp: frame.ring_amp, glow: frame.base_glow,
        pulse: 1, pulse_head: head, face_h: m.geo.face_h, hair_wind_amount: c.HAIR_WIND,
        pulse_per_px: c.HAIR_PULSE_HZ / (c.HAIR_PULSE_SPEED * m.geo.face_h),
        colour: frame.hair_colour || frame.colour });
      for (const k in u) this.set(this.hairProg, k, u[k]);
      gl.bindVertexArray(this.hairVao);
      gl.drawArrays(gl.POINTS, 0, this.hairPoints);
    }
    const teeth = this.teeth(verts, p.teeth_show || 0.0);
    gl.useProgram(this.faceProg);
    const u = Object.assign({}, common, { t, point_px: Math.max(1.5, c.DOT_SPRITE * pxPerImg * m.spacing),
      bright: p.bright != null ? p.bright : 1.0, grey: p.grey || 0.0, glow: p.glow || 0.0, teeth, shimmer: c.SHIMMER_PX,
      lids: [p.blink_r || 0.0, p.blink_l || 0.0], eye_window_r: m.windows[0], eye_window_l: m.windows[1],
      eye_tint: [frame.colour[0], frame.colour[1], frame.colour[2], p.eye_tint || 0.0], verts: 0 });
    for (const k in u) this.set(this.faceProg, k, u[k]);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.vertsTex);
    gl.bindVertexArray(this.faceVao);
    gl.drawArrays(gl.POINTS, 0, this.facePoints);
    gl.bindVertexArray(null);
  }
}

// ---- the page's controller: what the app calls ----------------------------------------------------------------
/** Draw times and CPU cost of the last ~600 drawn frames (debug builds read it through jarvis.stats()). */
class FrameStats {
  constructor(size = 600) { this.size = size; this.t = []; this.cpu = []; }
  add(t, cpuMs) {
    this.t.push(t); this.cpu.push(cpuMs);
    if (this.t.length > this.size) { this.t.shift(); this.cpu.shift(); }
  }
  reset() { this.t = []; this.cpu = []; }
  /** fps over the recorded span, frame gaps (ms) at p50/p95/max, CPU ms per draw at p50/p95. */
  summary() {
    const n = this.t.length;
    if (n < 2) return { frames: n, fps: 0, gap_p50: 0, gap_p95: 0, gap_max: 0, cpu_p50: 0, cpu_p95: 0 };
    const gaps = [];
    for (let i = 1; i < n; i++) gaps.push((this.t[i] - this.t[i - 1]) * 1000);
    const q = (a, f) => { const b = [...a].sort((x, y) => x - y); return b[Math.min(b.length - 1, Math.floor(f * b.length))]; };
    return { frames: n, fps: (n - 1) / (this.t[n - 1] - this.t[0]), gap_p50: q(gaps, 0.5), gap_p95: q(gaps, 0.95),
      gap_max: Math.max(...gaps), cpu_p50: q(this.cpu, 0.5), cpu_p95: q(this.cpu, 0.95) };
  }
}

class Avatar {
  constructor(canvas, meta, bin, now = () => performance.now() / 1000) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: false });
    if (!this.gl) throw new Error("no WebGL2");
    this.renderer = new Renderer(this.gl, meta, bin);
    this.scene = new Scene();
    this.now = now;
    this.running = false;
    this.lastDraw = -1;
    this.stats = new FrameStats();
  }
  setState(name) { this.scene.setState(name); }
  // timeline: the ``avatar.timeline`` body; delayS: how long until its audio starts (0 = now).
  play(timeline, delayS = 0) {
    this.scene.setState("speaking");
    const start = this.now() + delayS;
    this.scene.play(timeline, start);
    const end = start + (timeline.duration_ms || 0) / 1000;
    clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => { if (!this.scene.speakingAt(this.now())) this.scene.setState("idle"); },
      Math.max(0, (end - this.now()) * 1000 + 300));
  }
  shift(dt) {
    this.scene.shiftLast(dt);
    const u = this.scene.latest;
    if (!u) return;
    clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => { if (!this.scene.speakingAt(this.now())) this.scene.setState("idle"); },
      Math.max(0, (u.end - this.now()) * 1000 + 300));
  }
  stop() { this.scene.stop(); this.scene.setState("idle"); }
  start() {
    if (this.running) return;
    this.running = true;
    const tick = () => {
      if (!this.running) return;
      const t = this.now();
      if (t - this.lastDraw >= 1 / this.scene.fps(t) - 0.002) {
        this.lastDraw = t;
        this.resize();
        const c0 = performance.now();
        const frame = this.scene.frame(t);
        this.renderer.draw(frame, t, this.canvas.width, this.canvas.height);
        this.stats.add(t, performance.now() - c0);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  pause() { this.running = false; }
  resize() {
    const r = window.devicePixelRatio || 1;
    const w = Math.round(this.canvas.clientWidth * r), h = Math.round(this.canvas.clientHeight * r);
    if (w && h && (this.canvas.width !== w || this.canvas.height !== h)) { this.canvas.width = w; this.canvas.height = h; }
  }
}

async function loadFace(base) {
  const meta = await (await fetch(base + "face.json")).json();
  const bin = await (await fetch(base + "face.bin")).arrayBuffer();
  return [meta, bin];
}

// Every face.py constant the port copies; tests/test_avatar_web.py compares them with Python's.
const LIMITS = { HOLD_S, JAW_LEAD_S, LIP_LEAD_S, LEVEL_FLOOR, LEVEL_ONLY_JAW, EYES_CLOSE_OMEGA, EYES_OPEN_OMEGA,
  HAIR_PHASE_WRAP, BLINK_CLOSE_S, BLINK_HOLD_S, BLINK_OPEN_S, DOUBLE_BLINK, GAZE_LIMIT, HEAD_LIMIT,
  BLINK_EVERY_S, MOUTH_PARAMS };

const exported = { LIMITS, FrameStats, spring, holdFilter, mouthTargets, blinkProfile, Utterance, FaceMotion, Scene, HairWave, HairPulse,
  view, es, Renderer, Avatar, loadFace, VISEME_OPEN, FACE_STATES, LOOK, MOTION, OMEGA, VISEME_PARAMS };
if (typeof module !== "undefined") module.exports = exported;
else globalThis.HomeAIAvatar = exported;
