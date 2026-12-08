# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Where does a hold-to-talk recording lose words? (ANDROID_APP_V1_PLAN §11; "status update" was heard as "Just
update." on the phone, 2026-12-08)

Sends Jarvis (through the real text socket, so his own transcriber) the same Piper recording several ways: raw
16 kHz PCM, after the app's AAC round trip (32 kbit/s, ffmpeg's encoder standing in for the phone's), and with
different lead-in silence. Prints what was heard and how long each took. Every request is a ``probe``: Jarvis only
transcribes it and reads it back, never reaching the agent (ROUTING_GUIDE 2026-12-08).

Usage: .venv/bin/python tools/remote/probe_talk_transcript.py [--text "what time is it in London"] [--runs 2]
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homeai.remote.gateway import decode_audio  # noqa: E402
from homeai.remote.text_socket import ask_audio  # noqa: E402
from tools.remote.probe_phone_talk import spoken_wav  # noqa: E402


def pcm_of(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav)) as w:
        return w.readframes(w.getnframes())


def aac_round_trip(pcm: bytes, bitrate: str = "32k") -> bytes:
    aac = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1",
                          "-i", "-", "-c:a", "aac", "-b:a", bitrate, "-f", "adts", "-"], input=pcm,
                         capture_output=True, check=True).stdout
    return decode_audio(aac) or b""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text", default="what time is it in London")   # Piper's "status" is heard as "Datas"
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args(argv)
    pcm = pcm_of(spoken_wav(a.text))                      # has 0.25 s of quiet either side
    quiet = b"\x00\x00" * 8000                            # 0.5 s more
    cases = {"raw": pcm, "aac 32k": aac_round_trip(pcm), "aac 64k": aac_round_trip(pcm, "64k"),
             "raw +0.5s lead": quiet + pcm, "aac 32k +0.5s lead": aac_round_trip(quiet + pcm)}
    for name, audio in cases.items():
        for _ in range(a.runs):
            t = time.perf_counter()
            r = ask_audio(audio, "Adam", speech=False, probe=True, timeout_s=120)   # never the agent
            print(f"{name:<20} {(time.perf_counter() - t) * 1000:6.0f} ms  heard {r.get('heard')!r} "
                  f"({r.get('verdict')})", flush=True)
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
