# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Hold-to-talk end to end on the phone (plans/ANDROID_APP_V1_PLAN.md §11): how long from letting go of the button
to hearing Jarvis?

Needs the *debug* app, paired and logged in, the phone on USB and unlocked, Jarvis and homeai-remote running.
Makes a 16 kHz WAV of Piper saying --text, copies it into the app's private files (run-as, debug builds only) and
has the app send it as a held button's recording ("talk_file" hook): AAC encode on the phone, relay, gateway decode,
Jarvis's transcriber, voice. The hook always marks it ``probe``, so Jarvis only reads back what he heard and the agent
is never reached (ROUTING_GUIDE 2026-12-08); the agent's own thinking time is therefore not in voice_ms. Reads the app's "HomeAITalk encode_ms= heard_ms= voice_ms=" line (voice_ms = release to the first sample
leaving the speaker) and what Jarvis heard. Repeats --runs times.

Usage: .venv/bin/python tools/remote/probe_phone_talk.py [--runs 3] [--text "what time is it in London"]
Result: ~/homeai-bench/phone-talk-<time>.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

APP = "org.wosotowsky.homeai"
OUT = Path.home() / "homeai-bench"
LINE = re.compile(r"HomeAITalk.*encode_ms=(\d+) heard_ms=(-?\d+) voice_ms=(\d+)")


def adb(*args: str, check: bool = True, data: bytes | None = None) -> str:
    r = subprocess.run(["adb", *args], input=data, capture_output=True, timeout=60, check=check)
    return r.stdout.decode(errors="replace").strip()


def spoken_wav(text: str) -> bytes:
    """Piper (Jarvis's own voice settings from .env, HOMEAI_TTS_* only) saying ``text``, as 16 kHz mono WAV."""
    env = REPO / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("HOMEAI_TTS_") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    from homeai.config import Config
    from homeai.tts import Speaker
    clip = Speaker(Config().tts, "default").clip(text)
    if clip is None:
        raise SystemExit("no Piper voice (HOMEAI_TTS_ENGINE)")
    pad = b"\x00\x00" * (clip.sample_rate // 4)                    # a quarter second of quiet either side
    pcm = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(clip.sample_rate),
                          "-ac", "1", "-i", "-", "-ar", "16000", "-f", "s16le", "-"], input=pad + clip.pcm + pad,
                         capture_output=True, check=True).stdout
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return buf.getvalue()


def heard_since(since: str) -> str:
    out = subprocess.run(["journalctl", "-u", "homeai", "--since", since, "--no-pager", "-o", "cat"],
                         capture_output=True, text=True).stdout
    found = re.findall(r"app audio heard \([^)]*\): (.*)", out)
    return found[-1] if found else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--text", default="what time is it in London")   # Piper's "status" is heard as "Datas"
    ap.add_argument("--wait", type=float, default=60)
    a = ap.parse_args(argv)
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    if "isKeyguardShowing=true" in adb("shell", "dumpsys", "window"):
        raise SystemExit("the phone is locked: unlock it and run again")
    wav = spoken_wav(a.text)
    # one string, so the redirect runs inside run-as (the app's own sandbox), not in adb's shell
    adb("shell", f"run-as {APP} sh -c 'mkdir -p files && cat > files/talk.wav'", data=wav)
    if adb("shell", f"run-as {APP} sh -c 'wc -c < files/talk.wav'").strip() != str(len(wav)):
        raise SystemExit("could not copy the recording into the app (is it the debug build?)")
    adb("shell", "am", "start", "-n", f"{APP}/.MainActivity")
    time.sleep(3)
    rows = []
    for run in range(a.runs):
        adb("logcat", "-c")
        since = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        adb("shell", "am", "start", "-f", "0x20000000", "-n", f"{APP}/.MainActivity", "--es", "talk_file", "talk.wav")
        deadline, m = time.time() + a.wait, None
        while time.time() < deadline and m is None:
            time.sleep(0.5)
            m = LINE.search(adb("logcat", "-d", "-s", "HomeAITalk:*"))
        if m is None:
            print(f"run {run}: no voice within {a.wait:.0f} s; app log: "
                  f"{adb('logcat', '-d', '-s', 'HomeAITalk:*')[-300:]!r}")
            continue
        r = {"encode_ms": int(m.group(1)), "heard_ms": int(m.group(2)), "voice_ms": int(m.group(3)),
             "heard": heard_since(since)}
        rows.append(r)
        print(f"run {run}: encode {r['encode_ms']} ms, heard {r['heard_ms']} ms, voice {r['voice_ms']} ms "
              f"after release; Jarvis heard {r['heard']!r}", flush=True)
        time.sleep(25)                                           # let the reply finish
    if rows:
        print(f"voice after release: median {statistics.median(r['voice_ms'] for r in rows)} ms")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"phone-talk-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"text": a.text, "rows": rows}, indent=1))
    print(f"wrote {path}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
