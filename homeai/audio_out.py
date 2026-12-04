# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""When Jarvis's speaker is busy, get it back (plans/SELF_HEALING_PLAN.md §3).

Why: on 2026-12-04 at 10:20 and 10:28 every reply failed with "aplay: audio open error: Device or resource
busy". Jarvis plays straight to the analog output (plughw:2,0), and PipeWire can hold that same device for
desktop audio. The result was a silent Jarvis until Adam rebooted.

Recovery, in order:
  1. Ask PipeWire to suspend the sink that sits on our card and device. That closes the ALSA device and needs no
     root and no restart (a restart could break Jarvis's mic: PortAudio needs PulseAudio at init).
  2. If it's still busy (a desktop app is playing), play through PipeWire to that same sink: Jarvis is heard on
     the same speakers, mixed with the app.
Every recovery is remembered (``Recoveries``) so the status update can say what happened.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

BUSY = "Device or resource busy"
_HW = re.compile(r"^(?:plug)?hw:(?:CARD=)?(\d+)(?:,(?:DEV=)?(\d+))?$")
PIPEWIRE_DEVICE = "pipewire"        # the ALSA plugin device PipeWire installs (`aplay -L`)

Runner = Callable[..., subprocess.CompletedProcess]


def is_busy(error: str) -> bool:
    return BUSY in (error or "")


def card_device(alsa_device: str) -> tuple[str, str] | None:
    """("2", "0") for "plughw:2,0"; None for anything that isn't a hardware device (e.g. "default")."""
    m = _HW.match(alsa_device or "")
    return (m.group(1), m.group(2) or "0") if m else None


def holding_sink(sinks_json: str, card: str, device: str) -> str | None:
    """The PipeWire sink on that ALSA card and device that has it open (not SUSPENDED), from
    `pactl -f json list sinks`."""
    try:
        sinks = json.loads(sinks_json or "[]")
    except ValueError:
        return None
    for s in sinks if isinstance(sinks, list) else []:
        props = s.get("properties") or {}
        if (str(props.get("alsa.card")) == card and str(props.get("alsa.device", "0")) == device
                and s.get("state") != "SUSPENDED"):
            return s.get("name")
    return None


@dataclass(frozen=True)
class Recovery:
    at: float
    sink: str | None
    how: str            # "suspended" | "pipewire" | "failed"


class Recoveries:
    """The last few speaker recoveries, newest last; read by homeai/health.py."""

    def __init__(self, keep: int = 20) -> None:
        self._items: deque[Recovery] = deque(maxlen=keep)
        self._lock = threading.Lock()

    def add(self, r: Recovery) -> None:
        with self._lock:
            self._items.append(r)

    def since(self, t: float) -> list[Recovery]:
        with self._lock:
            return [r for r in self._items if r.at >= t]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=5)


def find_sink(alsa_device: str, run: Runner = _run) -> str | None:
    cd = card_device(alsa_device)
    if not cd:
        return None
    try:
        out = run(["pactl", "-f", "json", "list", "sinks"])
    except (OSError, subprocess.SubprocessError):
        return None
    return holding_sink(out.stdout if out.returncode == 0 else "", *cd)


def suspend(sink: str, run: Runner = _run) -> bool:
    try:
        return run(["pactl", "suspend-sink", sink, "1"]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def fallback_env(sink: str | None) -> dict[str, str]:
    """Extra environment for aplay -D pipewire so it plays on the same speakers."""
    return {"PIPEWIRE_NODE": sink} if sink else {}


def now() -> float:
    return time.time()
