// Runs avatar.js's motion logic on inputs from stdin (JSON) and prints the results, so tests/test_avatar_web.py can
// hold it to the Python it was ported from. Usage: node avatar_web/check_logic.js < cases.json
"use strict";
const A = require("./avatar.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = { tables: { VISEME_OPEN: A.VISEME_OPEN, FACE_STATES: A.FACE_STATES, LOOK: A.LOOK, MOTION: A.MOTION,
  OMEGA: A.OMEGA, VISEME_PARAMS: A.VISEME_PARAMS, LIMITS: A.LIMITS } };
out.spring = input.spring.map(([x, v, t, w, dt]) => A.spring(x, v, t, w, dt));
out.hold = input.hold.map(keys => A.holdFilter(keys));
out.blink = input.blink.map(s => A.blinkProfile(s));
out.mouth = input.mouth.map(({ utterances, t }) => A.mouthTargets(utterances.map(u => new A.Utterance(u, u.start)), t));
out.openness = input.mouth.map(({ utterances, t }) => new A.Utterance(utterances[0], utterances[0].start).opennessAt(t));
const wave = new A.HairWave();
out.wave = input.wave.map(([p, r]) => wave.advance(p, r));
const pulse = new A.HairPulse(input.pulse.samples, input.pulse.hz, input.pulse.omega);
out.pulse = input.pulse.steps.map(([t, lo, hi, op]) => { pulse.advance(t, lo, hi, op); return [pulse.head, Array.from(pulse.ring)]; });
out.view = input.view.map(([s, w, h, z]) => A.view(s, w, h, z));
// the phone scene, without speech: settles to each state's colour and motion
const scene = new A.Scene();
out.scene = input.scene.map(([state, t]) => { scene.setState(state); const f = scene.frame(t); return [f.colour, f.ripple, f.ring_amp, f.base_glow, f.params.bright, f.params.grey]; });
const s2 = new A.Scene();
s2.play({ duration_ms: 1000, visemes: [[0, "AA", 1.0], [500, "PP", 1.0], [900, "rest", 0.0]] }, 10.0);
out.speech = [9.9, 10.2, 10.3, 10.6, 10.7, 11.5].map(t => { const f = s2.frame(t); return [f.openness, f.params.jaw_open, f.params.lips_close]; });
const fs = new A.FrameStats(4);
input.stats.forEach(([t, c]) => fs.add(t, c));
out.stats = fs.summary();
// a reply told to start at 10.0 and corrected 0.09 s later moves its whole mouth with it
const s3 = new A.Scene(), s4 = new A.Scene();
const tl = { duration_ms: 1000, visemes: [[0, "AA", 1.0], [500, "PP", 1.0], [900, "rest", 0.0]] };
s3.play(tl, 10.0); s3.shiftLast(0.09); s4.play(tl, 10.09);
out.shift = [10.05, 10.3, 10.62, 11.05, 11.08].map(t => [s3.openTarget(t), s4.openTarget(t), s3.speakingAt(t), s4.speakingAt(t)]);
console.log(JSON.stringify(out));
