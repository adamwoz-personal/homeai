# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Does an initial prompt of local names help Jarvis's whisper, and does it leak into silence?

Why: on 2026-12-08 Adam's "Sautee Nacoochee" (he owns land there) was heard as "Satay Nakuchi". whisper.cpp's
``--prompt`` biases spelling toward words it has seen, but a prompt can also be echoed back on near-silence, and
the room listener uses the same transcriber. So this runs the live binary and model on the same clips with each
candidate prompt: sentences with the names, everyday sentences (must not change), and silence / quiet room noise
(must stay empty or be dropped as noise). Sentences are Piper's voice, written as Piper should say them; that is a
stand-in for Adam's voice (labelled as such in the result).

Usage: .venv/bin/python tools/bench_whisper_prompt.py [--runs 3] [--prompt "..."]...
Result: ~/homeai-bench/whisper-prompt-<time>.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from homeai.config import Config  # noqa: E402
from homeai.stt import clean_transcript  # noqa: E402
from tools.remote.probe_phone_talk import spoken_wav  # noqa: E402

OUT = Path.home() / "homeai-bench"
DEFAULT_PROMPTS = ["", "Sautee Nacoochee, Lilburn, Georgia."]
# (what Piper is asked to say, what a right transcript contains)
SPEECH = [
    ("What's the weather like in Sautee Nacoochee, Georgia right now?", "sautee nacoochee"),
    ("How far is it from Lilburn to Sautee Nacoochee?", "sautee nacoochee"),
    ("Is there any breaking news in Lilburn this week?", "lilburn"),
    ("What time is it in London?", "what time is it in london"),
    ("Tell me a joke about cats.", "joke about cats"),
    ("Turn the kitchen lights down a little.", "kitchen lights"),
    ("Hey Jarvis, what's the weather?", "hey jarvis"),               # the room's wake check uses this transcriber
    ("Hey Jarvis.", "hey jarvis"),
]


def wav_file(pcm: bytes, d: Path, name: str) -> Path:
    path = d / f"{name}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return path


def pcm_of(wav: bytes) -> bytes:
    import io
    with wave.open(io.BytesIO(wav)) as w:
        return w.readframes(w.getnframes())


def whisper(path: Path, prompt: str) -> tuple[str, float]:
    cfg = Config().stt
    cmd = [str(cfg.binary), "-m", str(cfg.model), "-f", str(path), "-t", str(cfg.threads), "-nt", "--no-prints"]
    if prompt:
        cmd += ["--prompt", prompt]
    t = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=60).stdout
    return clean_transcript(out), (time.perf_counter() - t) * 1000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--prompt", action="append", help="a prompt to try (repeatable); '' = none")
    a = ap.parse_args(argv)
    prompts = a.prompt if a.prompt is not None else DEFAULT_PROMPTS
    rng = np.random.default_rng(0)
    rows = []
    with tempfile.TemporaryDirectory(prefix="homeai-bench-") as tmp:
        d = Path(tmp)
        clips = [(f"speech{i}", wav_file(pcm_of(spoken_wav(text)), d, f"speech{i}"), want)
                 for i, (text, want) in enumerate(SPEECH)]
        clips.append(("silence", wav_file(b"\x00\x00" * 32000, d, "silence"), None))
        hum = (rng.normal(0, 120, 32000)).astype(np.int16).tobytes()        # quiet room noise, ~-48 dBFS
        clips.append(("room noise", wav_file(hum, d, "noise"), None))
        for prompt in prompts:
            for name, path, want in clips:
                for run in range(a.runs):
                    text, ms = whisper(path, prompt)
                    min_chars = Config().stt.min_chars
                    if want is None:
                        ok = len(text) < min_chars                     # dropped as noise
                    else:
                        ok = want in text.lower().replace("-", " ").replace(",", "")
                    rows.append({"prompt": prompt, "clip": name, "run": run, "text": text, "ms": round(ms),
                                 "ok": ok})
                    if run == 0:
                        print(f"{prompt[:24]!r:<27} {name:<10} {'ok ' if ok else 'BAD'} {ms:5.0f} ms  {text!r}",
                              flush=True)
    for prompt in prompts:
        mine = [r for r in rows if r["prompt"] == prompt]
        print(f"prompt {prompt!r}: {sum(r['ok'] for r in mine)}/{len(mine)} ok, "
              f"median {sorted(r['ms'] for r in mine)[len(mine) // 2]} ms")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"whisper-prompt-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"voice": "piper (stand-in for Adam)", "rows": rows}, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
