# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Check the busy-speaker recovery plumbing on this box without making a sound (homeai/audio_out.py).

Why: the unit tests use a fake aplay; this checks the real pieces Jarvis relies on when his speaker is busy
(2026-12-04): pactl answers with JSON sinks, we can tell which sink sits on Jarvis's card, and `aplay -D pipewire`
(with PIPEWIRE_NODE) opens and plays. It plays 0.5 s of SILENCE only, and suspends nothing unless --suspend.

Usage: .venv/bin/python tools/probe_audio_recovery.py [--device plughw:2,0] [--suspend]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homeai import audio_out as A  # noqa: E402
from homeai.hardware import detect_output_device  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--device", default=os.environ.get("HOMEAI_OUTPUT_DEVICE") or detect_output_device())
    ap.add_argument("--suspend", action="store_true", help="also suspend the sink holding the device, if any")
    args = ap.parse_args()
    out = subprocess.run(["pactl", "-f", "json", "list", "sinks"], capture_output=True, text=True, timeout=5)
    print(f"pactl rc={out.returncode}")
    sinks = json.loads(out.stdout or "[]")
    for s in sinks:
        p = s.get("properties") or {}
        print(f"  sink {s.get('name')}  state={s.get('state')}  card={p.get('alsa.card')} dev={p.get('alsa.device')}")
    cd = A.card_device(args.device)
    holder = A.holding_sink(out.stdout, *cd) if cd else None
    print(f"Jarvis's device {args.device} -> card/dev {cd}; held by PipeWire sink: {holder}")
    if holder and args.suspend:
        print(f"suspend {holder}: {A.suspend(holder)}")
    target = holder or (sinks[0]["name"] if sinks else None)
    env = {**os.environ, **A.fallback_env(target)}
    silence = bytes(22050)                      # 0.5 s of S16_LE mono at 22050 Hz
    play = subprocess.run(["aplay", "-q", "-D", A.PIPEWIRE_DEVICE, "-f", "S16_LE", "-r", "22050", "-c", "1"],
                          input=silence, env=env, capture_output=True, timeout=10)
    print(f"aplay -D {A.PIPEWIRE_DEVICE} (PIPEWIRE_NODE={target}) rc={play.returncode} "
          f"{play.stderr.decode(errors='replace').strip()}")
    return 0 if out.returncode == 0 and play.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
