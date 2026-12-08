# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Does Jarvis's mouth start with his voice on the phone? (plans/ANDROID_APP_V1_PLAN.md, open question)

Needs the *debug* app, paired and logged in, the phone on USB and unlocked. Types a message into the chat screen
(default "status update": a fixed reply path, no agent tool calls touch the house), waits for the reply's voice,
and reads the app's "HomeAISync offset_ms=" log line: when sample 0 really left the speaker (MediaPlayer's own
timestamp) minus when the mouth started. Positive = voice late. Repeats --runs times.

Usage: .venv/bin/python tools/remote/probe_phone_sync.py [--runs 3] [--text "status update"]
Result: ~/homeai-bench/phone-sync-<time>.json and the offsets on stdout.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

APP = "org.wosotowsky.homeai"
OUT = Path.home() / "homeai-bench"
SYNC = re.compile(r"HomeAISync.*offset_ms=(-?[\d.]+)(?: corrected_ms=(-?[\d.]+))? media_us=(\d+)")


def adb(*args: str, check: bool = True) -> str:
    return subprocess.run(["adb", *args], capture_output=True, text=True, timeout=60, check=check).stdout.strip()


def ui() -> ET.Element:
    adb("shell", "uiautomator", "dump", "/sdcard/homeai-ui.xml")
    root = ET.fromstring(adb("exec-out", "cat", "/sdcard/homeai-ui.xml"))
    adb("shell", "rm", "-f", "/sdcard/homeai-ui.xml", check=False)
    return root


def centre(node: ET.Element) -> tuple[int, int]:
    x1, y1, x2, y2 = map(int, re.findall(r"\d+", node.get("bounds", "")))
    return (x1 + x2) // 2, (y1 + y2) // 2


def find(root: ET.Element, *, text: str | None = None, cls: str | None = None) -> ET.Element | None:
    for n in root.iter("node"):
        if text is not None and n.get("text") != text:
            continue
        if cls is not None and n.get("class") != cls:
            continue
        return n
    return None


def ask(text: str) -> None:
    root = ui()
    field = find(root, cls="android.widget.EditText")
    if field is None:
        raise SystemExit("no chat field on screen: is the app paired, logged in and in front (screen unlocked)?")
    adb("shell", "input", "tap", *map(str, centre(field)))
    adb("shell", "input", "text", text.replace(" ", "%s"))
    time.sleep(0.5)
    send = find(ui(), text="Send")
    if send is None:
        raise SystemExit("no Send button")
    adb("shell", "input", "tap", *map(str, centre(send)))


def wait_sync(timeout_s: float) -> dict | None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for line in adb("logcat", "-d", "-s", "HomeAISync:I").splitlines():
            m = SYNC.search(line)
            if m:
                return {"offset_ms": float(m.group(1)),
                        "corrected_ms": float(m.group(2)) if m.group(2) else 0.0, "media_us": int(m.group(3))}
        time.sleep(0.5)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--text", default="status update")
    ap.add_argument("--wait", type=float, default=40, help="seconds to wait for each reply's voice")
    a = ap.parse_args(argv)
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    if "isKeyguardShowing=true" in adb("shell", "dumpsys", "window"):
        raise SystemExit("the phone is locked: unlock it and run again")
    adb("shell", "am", "start", "-n", f"{APP}/.MainActivity")
    time.sleep(3)
    rows = []
    for run in range(a.runs):
        adb("logcat", "-c")
        ask(a.text)
        r = wait_sync(a.wait)
        if r is None:
            print(f"run {run}: no voice within {a.wait:.0f} s (voice switched off in the app, or no reply?)")
            continue
        rows.append(r)
        print(f"run {run}: voice starts {r['offset_ms']:+.1f} ms after the mouth "
              f"(after a {r['corrected_ms']:+.1f} ms correction)", flush=True)
        time.sleep(25)                                   # let the reply finish before the next
    if rows:
        offs = [r["offset_ms"] for r in rows]
        print(f"median {statistics.median(offs):+.1f} ms, range {min(offs):+.1f}..{max(offs):+.1f}")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"phone-sync-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"text": a.text, "rows": rows}, indent=1))
    print(f"wrote {path}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
