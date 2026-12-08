# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The phone's face (avatar_web/avatar.js) against the desktop Python it was ported from (ANDROID_APP_V1_PLAN step 5).

- Logic: the same inputs through Python and through node give the same numbers (springs, viseme hold, mouth targets,
  blinks, hair wave and pulse, view, every state table).
- Export: face.json/face.bin hold exactly FaceRenderer's buffers.
- Pixels: tools/avatar/golden_web.py renders the face tour both ways (skipped without EGL or headless Chromium).
"""
from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from homeai.avatar import face, facegl, scene, tour, web_export

REPO = Path(__file__).resolve().parents[1]


def utt(start, visemes, level=None, duration_ms=1000):
    d = {"start": start, "start_mono": start, "duration_ms": duration_ms, "visemes": visemes, "level_hz": 60}
    if level is not None:
        d["level"] = level
    return d


CASES = {
    "stats": [[0.0, 99.0], [0.1, 1.0], [0.15, 3.0], [0.2, 9.0], [0.3, 2.0]],
    "spring": [[0.0, 0.0, 1.0, 45.0, 0.016], [0.5, 2.0, 0.0, 6.0, 0.1], [1.0, 0.0, 1.0, 50.0, 0.0],
               [0.2, -1.0, 0.7, 3.0, 0.25]],
    "hold": [[[0.0, "AA", 1.0], [0.1, "EH", 0.8], [0.12, "IH", 1.0], [0.3, "rest", 0.0]],
             [[0.0, "AA", 1.0], [0.02, "EH", 0.8], [0.1, "PP", 1.0], [0.11, "AA", 0.8], [0.2, "AA", 1.0]],
             [[0.0, "FF", 1.0], [0.01, "DD", 1.0], [0.3, "rest", 0.0]], []],
    "blink": [-0.1, 0.0, 0.03, 0.07, 0.09, 0.12, 0.2, 0.3],
    "mouth": [{"utterances": [utt(10.0, [[0, "AA", 1.0], [300, "PP", 1.0], [500, "OU", 0.8], [800, "rest", 0.0]],
                                  level=[200] * 60)], "t": t} for t in (9.9, 10.0, 10.1, 10.27, 10.45, 10.6, 10.9)]
             + [{"utterances": [utt(0.0, [], level=[120] * 60)], "t": 0.5},
                {"utterances": [utt(0.0, [[0, "EH", 1.0]], level=[10] * 60)], "t": 0.5}],
    "wave": [[0.0, 0.0], [0.5, 0.0], [1.0, 1.0], [6283.0, 0.3], [0.2, 0.5]],
    "pulse": {"samples": facegl.HAIR_PULSE_SAMPLES, "hz": facegl.HAIR_PULSE_HZ, "omega": facegl.HAIR_SWELL_OMEGA,
              "steps": [[1.0, 0.5, 0.2, 0.3], [1.05, 0.9, 0.1, 0.6], [1.2, 0.0, 0.0, 0.0], [0.5, 0.3, 0.3, 0.3],
                        [9.0, 0.7, 0.4, 0.2]]},
    "view": [[1024.0, 256, 256, 0.86], [1024.0, 1080, 900, 0.86], [512.0, 400, 300, 1.0]],
    "scene": [["idle", 0.0], ["idle", 0.1], ["thinking", 0.2], ["thinking", 2.2], ["listening", 4.0],
              ["offline", 6.0], ["idle", 9.0]],
}


@pytest.fixture(scope="module")
def js():
    if not shutil.which("node"):
        pytest.skip("no node")
    out = subprocess.run(["node", str(REPO / "avatar_web" / "check_logic.js")], input=json.dumps(CASES),
                         capture_output=True, text=True, timeout=60, check=True)
    return json.loads(out.stdout)


def close(a, b, tol=1e-6):
    if isinstance(a, dict):
        assert set(a) == set(b), (sorted(a), sorted(b))
        for k in a:
            close(a[k], b[k], tol)
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), (a, b)
        for x, y in zip(a, b):
            close(x, y, tol)
        return
    if isinstance(a, str) or a is None:
        assert a == b, (a, b)
        return
    assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def py_utterance(d):
    return scene.Utterance.from_event(d)


def test_tables_match(js):
    t = js["tables"]
    close(scene.VISEME_OPEN, t["VISEME_OPEN"])
    close({k: [list(c), g] for k, (c, g) in scene.LOOK.items()}, t["LOOK"])
    close({k: list(v) for k, v in scene.MOTION.items()}, t["MOTION"])
    close(face.OMEGA, t["OMEGA"])
    close(face.VISEME_PARAMS, t["VISEME_PARAMS"])
    close({k: dataclasses.asdict(v) for k, v in face.FACE_STATES.items()}, t["FACE_STATES"])
    close({k: getattr(face, k) for k in t["LIMITS"]}, t["LIMITS"])


def test_motion_maths_match(js):
    close([list(face.spring(*c)) for c in CASES["spring"]], js["spring"])
    close([[list(k) for k in face.hold_filter([tuple(k) for k in keys])] for keys in CASES["hold"]], js["hold"])
    close([face.blink_profile(s) for s in CASES["blink"]], js["blink"])


def test_mouth_matches(js):
    for case, got, opened in zip(CASES["mouth"], js["mouth"], js["openness"]):
        us = [py_utterance(u) for u in case["utterances"]]
        close(face.mouth_targets(us, case["t"]), got)
        close(us[0].openness_at(case["t"]), opened)


def test_hair_wave_pulse_and_view_match(js):
    w = facegl.HairWave()
    close([w.advance(p, r) for p, r in CASES["wave"]], js["wave"])
    p = facegl.HairPulse()
    want = []
    for t, lo, hi, op in CASES["pulse"]["steps"]:
        p.advance(t, lo, hi, op)
        want.append([p.head, p.ring.reshape(-1).tolist()])
    close(want, js["pulse"], tol=1e-5)
    close([list(facegl.view(s, (w_, h), z)) for s, w_, h, z in CASES["view"]], js["view"])


def test_phone_scene_settles_like_the_desktop(js):
    """Colour, motion and glow ease to each state's values at the desktop's rates (rng-free parts)."""
    s = scene.Scene(state="idle", connected=True)
    s._colour = s._hair = scene.LOOK["idle"][0]                   # the phone starts idle, not offline
    s._glow = scene.LOOK["idle"][1]
    want = []
    for state, t in CASES["scene"]:
        s.state = state
        f = s.frame(t)
        want.append([list(f.colour), f.ripple, f.ring_amp, f.base_glow, f.params["bright"], f.params["grey"]])
    close(want, js["scene"])


def test_phone_speech_opens_and_closes_the_mouth(js):
    openness = [o for o, _, _ in js["speech"]]
    jaw = [j for _, j, _ in js["speech"]]
    closed = [c for _, _, c in js["speech"]]
    assert openness[0] == 0.0 and jaw[2] > 0.3                    # before: shut; "AA" without a level: open
    assert closed[4] > 0.5                                        # "PP": lips together
    assert jaw[-1] < 0.05                                         # after: shut again


def test_frame_stats_keep_the_last_frames_and_measure_them(js):
    # 5 frames into a 4-frame window: the 0.0 s frame drops; gaps 50, 50, 100 ms
    s = js["stats"]
    assert s["frames"] == 4
    close(s["fps"], 3 / 0.2)
    close([s["gap_p50"], s["gap_p95"], s["gap_max"]], [50.0, 100.0, 100.0])
    close([s["cpu_p50"], s["cpu_p95"]], [3.0, 9.0])


def test_a_shifted_reply_moves_its_whole_mouth(js):
    rows = js["shift"]
    for a, b, sa, sb in rows:
        close(a, b)
        assert sa == sb
    assert rows[0][2] is False and rows[1][2] is True and rows[-1][2] is True   # starts and ends 90 ms later


def test_export_holds_the_renderers_buffers():
    asset = tour.golden_asset()
    meta, blob = web_export.build(asset)
    idx, attrs = facegl.face_buffers(asset)

    def arr(name, dtype):
        a = meta["arrays"][name]
        return np.frombuffer(blob, dtype=dtype, count=a["count"], offset=a["offset"])
    assert np.array_equal(arr("face_idx", "<i4"), idx.reshape(-1))
    assert np.array_equal(arr("face_attrs", "<f4"), attrs.reshape(-1).astype("<f4"))
    spacing = facegl.point_spacing(asset.xy)
    assert np.array_equal(arr("hair", "<f4"), facegl.asset_hair(asset, spacing).reshape(-1).astype("<f4"))
    assert meta["field_names"] == sorted(asset.fields)
    assert len(arr("fields", "<f4")) == len(asset.fields) * asset.verts.size
    assert meta["shaders"]["face_vertex"] == facegl.FACE_VERTEX
    assert set(meta["constants"]) == set(web_export.CONSTANTS)
    json.dumps(meta)                                                # plain JSON


def test_golden_frames_match_the_desktop():
    pytest.importorskip("moderngl")
    import importlib.util
    spec = importlib.util.spec_from_file_location("golden_web", REPO / "tools" / "avatar" / "golden_web.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    try:
        g.chrome()
        asset = tour.golden_asset()
        face_only = g.compare(asset, hair=False)                   # the strict desktop tolerance
        result = g.compare(asset)                                  # with hair: blurred, light, nearest pose
    except SystemExit as exc:
        pytest.skip(str(exc))
    except Exception as exc:  # noqa: BLE001
        if "EGL" in str(exc) or "egl" in str(exc):
            pytest.skip(f"no headless GL: {exc}")
        raise
    bad = {p: r for res in (face_only, result) for p, r in res["poses"].items() if not r["ok"]}
    assert not bad, bad


def test_the_hair_judge_catches_a_wrong_pose():
    import importlib.util
    spec = importlib.util.spec_from_file_location("golden_web", REPO / "tools" / "avatar" / "golden_web.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    rng = np.random.default_rng(0)
    a = (140 + rng.random((40, 40, 3)) * 20).astype(np.uint8)
    b = a + 2                                                       # close enough on its own ...
    ours = {"rest": a, "AA": b}
    assert g.judge(ours, {"rest": a}, "rest", True)["ok"]
    wrong = g.judge(ours, {"rest": b}, "rest", True)                # ... but it is AA's picture
    assert wrong["mean"] <= g.BLUR_MEAN and abs(wrong["light"] - 1) <= g.LIGHT_TOL
    assert not wrong["ok"] and wrong["nearest"] == "AA"
    dark = (rng.random((40, 40, 3)) * 20).astype(np.uint8)
    dim = g.judge({"rest": dark}, {"rest": (dark * 0.9).astype(np.uint8)}, "rest", True)
    assert dim["mean"] <= g.BLUR_MEAN and not dim["ok"] and dim["light"] < 0.95
