# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The app's own Kotlin link code against the real Python relay and gateway (ANDROID_APP_V1_PLAN steps 2-4, 7-8).

Starts, on loopback: the relay (homeai/remote/relay.py) and the gateway (homeai/remote/gateway.py) with fake accounts
and a fake Jarvis (a fixed answer: no agent, no house tools). With ``--piper`` the answer is spoken by the real Piper
voice and encoded to Opus as in production. Then runs ``gradlew :core:run`` in ~/src/homeai-android (Probe.kt), which
pairs, logs in, asks, and prints what came back.

Usage:
  .venv/bin/python tools/remote/probe_kotlin_link.py [--piper] [--android DIR]
Exit 0 when the Kotlin side got the reply, the timeline and (with voice) audio that is Ogg. Results go to
~/homeai-bench/kotlin-link-<time>.txt.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from websockets.asyncio.server import serve  # noqa: E402

from homeai.remote import keys, relay as R  # noqa: E402
from homeai.remote.gateway import Gateway, encode_opus  # noqa: E402

PW = "probe password 1"
ANSWER = "It is sixty degrees and sunny, with a light breeze from the west."


class Accounts:
    def __init__(self):
        self.tokens = {}

    def login(self, user, pw, dev):
        if user == "adam" and pw == PW:
            d, t = os.urandom(16).hex(), os.urandom(32).hex()
            self.tokens[d] = t
            return SimpleNamespace(ok=True, code="ok", retry_after_s=0, username="adam", device_id=d, token=t)
        return SimpleNamespace(ok=False, code="bad_credentials", retry_after_s=0)

    def resume(self, d, t):
        return "adam" if self.tokens.get(d) == t else None

    def logout(self, d):
        return self.tokens.pop(d, None) is not None

    def person(self, user):
        return "Adam", "admin"


def jarvis(piper: bool):
    speaker = None
    if piper:
        # The voice settings Jarvis's service gets from .env (only HOMEAI_TTS_*; nothing else is read or shown).
        env = REPO / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            if line.startswith("HOMEAI_TTS_") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
        from homeai.config import Config
        from homeai.tts import Speaker
        speaker = Speaker(Config().tts, "default")
        if speaker.clip("Testing.") is None:
            raise SystemExit("--piper: no in-process Piper voice (HOMEAI_TTS_ENGINE)")

    def ask(text, name, speech=False):
        clip = speaker.clip(ANSWER) if speaker else None
        sp = {"pcm": clip.pcm, "sample_rate": clip.sample_rate, "visemes": clip.visemes} if clip else \
            {"pcm": b"\0\0" * 22050, "sample_rate": 22050, "visemes": [[0, "AA", 1.0], [900, "rest", 0.0]]}
        return {"text": ANSWER, "verdict": "allow", "ok": True, "speech": sp if speech else None}
    return ask


async def run(android: Path, piper: bool) -> tuple[int, str]:
    key = "p" * 64
    rel = R.Relay(hashlib.sha256(key.encode()).digest())
    server = await serve(rel.handler, "127.0.0.1", 0, process_request=rel.check_request, max_size=R.MAX_FRAME + 17)
    url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    home_priv = os.urandom(32)
    gw = Gateway(url, key, home_priv, Accounts(), jarvis(piper), encode_audio=encode_opus)
    stop = asyncio.Event()
    task = asyncio.ensure_future(gw.run(stop))
    await asyncio.wait_for(gw.connected.wait(), 5)
    pub = keys.noise_public(home_priv).hex()
    proc = await asyncio.create_subprocess_exec(
        str(android / "gradlew"), "-q", ":core:run", f"--args={url} {pub} adam {PW!r} What-is-the-weather voice",
        cwd=android, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await asyncio.wait_for(proc.communicate(), 600)
    stop.set()
    await asyncio.wait_for(task, 5)
    server.close()
    return proc.returncode, out.decode(errors="replace")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--piper", action="store_true", help="speak the answer with the real Piper voice")
    ap.add_argument("--android", type=Path, default=Path.home() / "src" / "homeai-android")
    a = ap.parse_args(argv)
    code, out = asyncio.run(run(a.android, a.piper))
    print(out)
    lines = out.splitlines()
    ok = code == 0 and any(l.startswith("reply ") for l in lines) and any(l.startswith("timeline ") for l in lines) \
        and any(l.startswith("audio ") and "ogg=true" in l for l in lines)
    print("OK" if ok else f"FAILED (exit {code})")
    res = Path.home() / "homeai-bench" / f"kotlin-link-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    res.parent.mkdir(exist_ok=True)
    res.write_text(out + ("\nOK\n" if ok else "\nFAILED\n"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
