# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Does the phone draw the same face as the desktop? (ANDROID_APP_V1_PLAN step 5)

Renders the face tour (homeai.avatar.tour.FACE_TOUR: every viseme, blink, sleep, thinking, offline, the hair pulse)
twice from the same frames: once with the desktop renderer (moderngl, headless EGL), once with avatar_web/avatar.js in
headless Chromium (WebGL2 on SwiftShader) from the exported face.json/face.bin. Each pair is compared with
``tour.compare`` (the desktop golden test's tolerance).

Usage:
  .venv/bin/python tools/avatar/golden_web.py                 # synthetic test face (what tests use)
  .venv/bin/python tools/avatar/golden_web.py --current       # Adam's current face asset
  .venv/bin/python tools/avatar/golden_web.py --save DIR      # also write both renders as PNGs
Prints one line per pose and exits 1 if any differs. Results: ~/homeai-bench/avatar-web-golden-<time>.json.
"""
from __future__ import annotations

import argparse
import base64
import functools
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from homeai.avatar import tour, web_export  # noqa: E402

# --no-sandbox: Ubuntu blocks the user namespaces Chromium's sandbox needs; the page is our own local content.
CHROME_GLOB = "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"
SIZE = tour.FACE_GOLDEN_SIZE

PAGE = """<!doctype html><html><body><canvas id="c" width="{w}" height="{h}"></canvas><pre id="out">pending</pre>
<script src="avatar.js"></script><script>
(async () => {{
  const out = document.getElementById("out");
  try {{
    const [meta, bin] = await HomeAIAvatar.loadFace("./");
    const frames = await (await fetch("frames.json")).json();
    const canvas = document.getElementById("c");
    const gl = canvas.getContext("webgl2", {{antialias: false, preserveDrawingBuffer: true}});
    const r = new HomeAIAvatar.Renderer(gl, meta, bin);
    const res = {{}};
    for (const f of frames) {{
      r.draw(f.frame, f.frame.t, {w}, {h}, {{ring: new Float32Array(f.pulse_ring), head: f.pulse_head}});
      const px = new Uint8Array({w} * {h} * 4);
      gl.readPixels(0, 0, {w}, {h}, gl.RGBA, gl.UNSIGNED_BYTE, px);
      let s = ""; for (let i = 0; i < px.length; i += 8192) s += String.fromCharCode.apply(null, px.subarray(i, i + 8192));
      res[f.pose] = btoa(s);
    }}
    out.textContent = JSON.stringify({{ok: true, renders: res, renderer: gl.getParameter(gl.RENDERER)}});
  }} catch (e) {{ out.textContent = JSON.stringify({{ok: false, error: String(e && e.stack || e)}}); }}
}})();
</script></body></html>"""


def chrome() -> str:
    found = sorted((Path.home() / ".cache" / "ms-playwright").glob(CHROME_GLOB))
    if not found:
        raise SystemExit("no headless Chromium under ~/.cache/ms-playwright")
    return str(found[-1])


def desktop(asset, poses, hair: bool = True) -> tuple[dict, list]:
    """Desktop renders and the frames that made them, as tour.render_face does."""
    from homeai.avatar import gl
    from homeai.avatar.facegl import FaceRenderer

    ctx, fbo = gl.headless(SIZE)
    renderer = FaceRenderer(ctx, asset, hair=hair)
    out, frames = {}, []
    try:
        for name in poses:
            scene, t = tour.staged_face(name)
            frame = scene.frame(t)
            renderer.pulse.reset()
            if name == "pulse" and hair:
                tour.speech_burst(renderer.pulse, t, tour.PULSE_POSE_DELAY_S)
            # draw advances the pulse to t; record the ring it drew with
            renderer.draw(frame, t, SIZE)
            rgb = np.frombuffer(fbo.read(components=3), dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
            out[name] = np.flipud(rgb).copy()
            frames.append({"pose": name, "frame": web_export.frame_json(frame, t, renderer.wave.wave),
                           "pulse_ring": renderer.pulse.ring.reshape(-1).tolist(), "pulse_head": renderer.pulse.head})
    finally:
        renderer.release()
        ctx.release()
    return out, frames


def browser(asset, frames, hair: bool = True) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        web_export.write(asset, d, hair=hair)
        shutil.copy(REPO / "avatar_web" / "avatar.js", d / "avatar.js")
        (d / "frames.json").write_text(json.dumps(frames))
        (d / "golden.html").write_text(PAGE.format(w=SIZE[0], h=SIZE[1]))
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
        handler.log_message = lambda *a: None
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            dom = subprocess.run([chrome(), "--headless", "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                  "--ignore-gpu-blocklist", "--virtual-time-budget=60000", "--dump-dom",
                                  f"http://127.0.0.1:{server.server_address[1]}/golden.html"],
                                 capture_output=True, text=True, timeout=300).stdout
        finally:
            server.shutdown()
    start, end = dom.find('<pre id="out">') + len('<pre id="out">'), dom.rfind("</pre>")
    if dom.find("<pre id=\"out\">") < 0 or dom[start:end].strip() in ("", "pending"):
        raise RuntimeError(f"page did not finish: {dom[:300]!r}")
    data = json.loads(dom[start:end].replace("&quot;", '"').replace("&amp;", "&"))
    if not data.get("ok"):
        raise RuntimeError(data.get("error", "page failed"))
    out = {}
    for pose, b64 in data["renders"].items():
        rgba = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4)
        out[pose] = np.flipud(rgba[:, :, :3]).copy()
    return out, data.get("renderer", "")


BLUR_MEAN = 2.5       # hair only: see judge()
LIGHT_TOL = 0.02


def blur(a: np.ndarray) -> np.ndarray:
    """3x3 box blur: where a dot lands to the pixel stops mattering; a missing or moved feature still does."""
    f = a.astype(np.float32)
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = sum(p[dy:dy + f.shape[0], dx:dx + f.shape[1]] for dy in range(3) for dx in range(3)) / 9
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def judge(ours: dict, theirs: dict, pose: str, hair: bool) -> dict:
    """Without hair: the desktop golden test's own tolerance. With hair (~10^5 overlapping additive dots, each
    rounded to 8 bits by the rasteriser) two correct GL implementations differ: measured 2026-12-07 on the test
    face, AMD vs Mesa software mean 1.1, Mesa software vs this port 2.4, face alone 0.4. So with hair: the blurred
    images within BLUR_MEAN, brightness within LIGHT_TOL, and the phone's picture closer to its own pose's desktop
    picture than to any other pose's (a wrong mouth, blink or state still fails)."""
    a, b = ours[pose], theirs[pose]
    raw = tour.compare(a, b)
    if not hair:
        return {**raw, "raw_mean": raw["mean"]}
    bb = blur(b)
    blurred = tour.compare(blur(a), bb)
    light = float(b.mean() / max(a.mean(), 1e-6))
    dist = {q: tour.compare(blur(ours[q]), bb)["mean"] for q in ours}
    nearest = min(dist, key=dist.get)
    ok = blurred["mean"] <= BLUR_MEAN and blurred["bad_share"] <= tour.MAX_BAD_SHARE \
        and abs(light - 1) <= LIGHT_TOL and nearest == pose
    return {"ok": ok, "mean": blurred["mean"], "bad_share": blurred["bad_share"], "raw_mean": raw["mean"],
            "light": round(light, 4), "nearest": nearest}


def compare(asset, poses=tour.FACE_TOUR, save: Path | None = None, hair: bool = True) -> dict:
    ours, frames = desktop(asset, poses, hair)
    theirs, renderer = browser(asset, frames, hair)
    result = {"renderer": renderer, "poses": {}}
    for pose in poses:
        result["poses"][pose] = judge(ours, theirs, pose, hair)
        if save:
            from PIL import Image
            save.mkdir(parents=True, exist_ok=True)
            Image.fromarray(ours[pose]).save(save / f"{pose}-desktop.png")
            Image.fromarray(theirs[pose]).save(save / f"{pose}-web.png")
    result["ok"] = all(r["ok"] for r in result["poses"].values())
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--current", action="store_true", help="Adam's face asset instead of the synthetic test face")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--no-hair", action="store_true", help="the face alone (to tell face from hair differences)")
    a = ap.parse_args(argv)
    if a.current:
        from homeai.avatar import assets
        asset = assets.load_current()
        if asset is None:
            raise SystemExit("no current face asset")
    else:
        asset = tour.golden_asset()
    result = compare(asset, save=a.save, hair=not a.no_hair)
    for pose, r in result["poses"].items():
        print(f"{'ok  ' if r['ok'] else 'DIFF'} {pose:<10} mean {r['mean']:.2f}  bad {r['bad_share']:.4f}  "
              f"raw {r['raw_mean']:.2f}  light {r.get('light', 1):.3f}  nearest {r.get('nearest', pose)}")
    print(f"renderer: {result['renderer']}")
    out = Path.home() / "homeai-bench" / f"avatar-web-golden-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({**result, "asset": "current" if a.current else "synthetic"}, indent=1))
    print(f"wrote {out}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
