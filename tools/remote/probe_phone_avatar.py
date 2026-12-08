# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""How fast does Jarvis's face draw on the phone? (plans/ANDROID_APP_V1_PLAN.md, open question: 200k hair points)

Needs the *debug* app installed and the phone on USB (adb). Starts the app's face bench (the chat screen's face
box, no link), reaches its WebView over the DevTools socket (debug builds only), and for each state measures
frames per second, frame gaps and CPU per draw from avatar.js's FrameStats. "speaking" plays a synthetic reply
(visemes + 60 Hz loudness) so the mouth, hair wave and pulse all run. Every state is measured --runs times.

Usage: .venv/bin/python tools/remote/probe_phone_avatar.py [--seconds 10] [--runs 3]
Result: ~/homeai-bench/phone-avatar-<time>.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from websockets.sync.client import connect

APP = "org.wosotowsky.homeai"
PORT = 9333
OUT = Path.home() / "homeai-bench"
TARGET_FPS = {"idle": 20, "thinking": 60, "speaking": 60}


def adb(*args: str, check: bool = True) -> str:
    return subprocess.run(["adb", *args], capture_output=True, text=True, timeout=60, check=check).stdout.strip()


def phone() -> dict:
    return {"model": adb("shell", "getprop", "ro.product.model"),
            "android": adb("shell", "getprop", "ro.build.version.release"),
            "webview": next((l.split("=", 1)[1] for l in adb("shell", "dumpsys", "package",
                             "com.google.android.webview").splitlines() if "versionName=" in l), "?"),
            "battery_temp_c": battery_temp()}


def battery_temp() -> float | None:
    for line in adb("shell", "dumpsys", "battery").splitlines():
        if line.strip().startswith("temperature:"):
            return int(line.split(":")[1]) / 10
    return None


def locked() -> bool:
    return "isKeyguardShowing=true" in adb("shell", "dumpsys", "window")


def start_bench() -> int:
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    if locked():
        raise SystemExit("the phone is locked: unlock it (the face only draws on screen), then run again")
    adb("shell", "am", "force-stop", APP)
    adb("shell", "am", "start", "-n", f"{APP}/.MainActivity", "--ez", "face_bench", "true")
    for _ in range(40):
        pid = adb("shell", "pidof", APP, check=False)
        if pid:
            return int(pid.split()[0])
        time.sleep(0.25)
    raise SystemExit("the app did not start")


class Page:
    """The app's WebView over the Chrome DevTools protocol (Runtime.evaluate only)."""

    def __init__(self, pid: int):
        adb("forward", f"tcp:{PORT}", f"localabstract:webview_devtools_remote_{pid}")
        deadline = time.time() + 20
        while True:
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=5))
                page = next(p for p in pages if "avatar/index.html" in p.get("url", ""))
                break
            except Exception:
                if time.time() > deadline:
                    raise SystemExit("no debuggable face page: is the installed app a debug build, screen unlocked?")
                time.sleep(0.5)
        self._conn = connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=10)
        self.ws = self._conn.__enter__()
        self.n = 0

    def eval(self, expr: str):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": "Runtime.evaluate",
                                 "params": {"expression": expr, "returnByValue": True, "awaitPromise": True}}))
        while True:
            msg = json.loads(self.ws.recv(timeout=30))
            if msg.get("id") == self.n:
                r = msg["result"]
                if "exceptionDetails" in r:
                    raise RuntimeError(r["exceptionDetails"].get("text"))
                return r["result"].get("value")

    def close(self):
        self._conn.__exit__(None, None, None)
        adb("forward", "--remove", f"tcp:{PORT}", check=False)


INSPECT = """(() => { const c = document.getElementById('face'); const r = c.getBoundingClientRect();
  const gl = c.getContext('webgl2');
  return { inner: [innerWidth, innerHeight], doc: [document.documentElement.clientWidth,
    document.documentElement.clientHeight], canvas_css: [r.width, r.height], canvas_px: [c.width, c.height],
    dpr: devicePixelRatio, visibility: document.visibilityState, gl: !!gl, gl_error: gl && gl.getError(),
    lost: gl && gl.isContextLost() }; })()"""


def speech(seconds: float) -> dict:
    """A synthetic reply: visemes every 120 ms and a 60 Hz loudness that rises and falls like words."""
    shapes = ["AA", "EH", "OU", "PP", "IH", "FF", "DD", "rest"]
    n = int(seconds * 1000 / 120)
    level = [int(128 + 100 * math.sin(i / 7) * math.sin(i / 31)) for i in range(int(seconds * 60))]
    return {"duration_ms": int(seconds * 1000), "visemes": [[i * 120, shapes[i % len(shapes)], 0.8] for i in range(n)],
            "level_hz": 60, "level": level,
            "bands": {"low": [v // 2 for v in level], "high": [v // 3 for v in level]}}


def measure(page: Page, state: str, seconds: float) -> dict:
    if state == "speaking":
        page.eval(f"jarvis.play({json.dumps(speech(seconds + 2))}, 0)")
    else:
        page.eval(f"jarvis.stop(); jarvis.setState({json.dumps(state)})")
    time.sleep(1.0)                                 # let the state settle
    page.eval("jarvis.stats(true)")
    time.sleep(seconds)
    r = page.eval("jarvis.stats(false)")
    if r["frames"] < 2:
        raise SystemExit(f"{state}: no frames drawn (screen off or locked, or app in the background?)")
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--eval", help="evaluate this JavaScript in the face page, print the result")
    ap.add_argument("--inspect", action="store_true", help="print the page's layout and GL state, measure nothing")
    a = ap.parse_args(argv)
    info = phone()
    page = Page(start_bench())
    try:
        for _ in range(60):
            if page.eval("typeof jarvis !== 'undefined'"):
                break
            time.sleep(0.5)
        else:
            raise SystemExit("the face never became ready")
        time.sleep(2)
        if a.inspect or a.eval:
            print(json.dumps(page.eval(a.eval or INSPECT), indent=1))
            return 0
        size = page.eval(INSPECT)
        if not all(size["canvas_css"]):              # 2026-12-08: a WRAP_CONTENT WebView gave the page 0 px height
            raise SystemExit(f"the face has no size on screen: {size}")
        rows = []
        for run in range(a.runs):
            for state in TARGET_FPS:
                r = measure(page, state, a.seconds)
                r.update(run=run, wanted_fps=TARGET_FPS[state])
                rows.append(r)
                print(f"{state:<9} run {run}  fps {r['fps']:5.1f}/{TARGET_FPS[state]:<2}  gap p50 {r['gap_p50']:5.1f} "
                      f"p95 {r['gap_p95']:5.1f} max {r['gap_max']:6.1f} ms  cpu p50 {r['cpu_p50']:4.1f} "
                      f"p95 {r['cpu_p95']:4.1f} ms  canvas {r['width']}x{r['height']}", flush=True)
    finally:
        page.close()
    info["battery_temp_after_c"] = battery_temp()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"phone-avatar-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"phone": info, "seconds": a.seconds, "rows": rows}, indent=1))
    print(f"battery {info['battery_temp_c']} -> {info['battery_temp_after_c']} C; wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
