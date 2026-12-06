# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Jarvis reviews his own machine and repairs what he can (plans/SELF_HEALING_PLAN.md).

Adam, 2026-12-04, after the Wi-Fi card locked up overnight and Jarvis went silent with a busy speaker: the status
report "should now include a review of the local machine for issues like the stuck sound output and the network,
and I'd like for jarvis to attempt the recovery."

Checks: the Wi-Fi watchdog's live state (/run, written every minute by a root timer) and whether a Wi-Fi device
exists; DNS when the network is up; speaker recoveries (homeai/audio_out.py); failed system units; free disk.
Repairs: root work goes through fixed units Jarvis may start via a polkit rule (tools/net/50-homeai-fix.rules):
homeai-fix-wifi (the watchdog's next step at once) and homeai-fix-dns (restart systemd-resolved). He never
reboots (Adam, 2026-12-04). The sentences are built here, never by the agent.
"""
from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

WIFI_STATE = Path("/run/homeai-wifi-watchdog.json")
SYS_NET = Path("/sys/class/net")
DOWN_AFTER_S = 90            # the watchdog pings once a minute; one silent minute may be a blip
DISK_MIN_GB = 10
DNS_NAME = "example.com"

MSG_FINE = "My machine checks out fine."
MSG_NO_HA = "I can't reach Home Assistant."
_FIX = re.compile(r"\b(?:fix|repair|reset|restart|sort out)\b", re.IGNORECASE)
_TOPIC = re.compile(r"\b(?P<net>network|wi-?fi|internet|dns|connection)\b|\b(?P<snd>sound|audio|voice|your\s+speakers?)\b",
                    re.IGNORECASE)
_CHECK = re.compile(r"\b(?:check|review)\s+(?:your|the)\s+(?:machine|system|computer|server|health)\b", re.IGNORECASE)


@dataclass
class Report:
    sentences: list[str] = field(default_factory=list)
    started: list[str] = field(default_factory=list)       # repair units started

    def say(self) -> str:
        return " ".join(self.sentences) or MSG_FINE


def parse_request(text: str) -> str | None:
    """"network", "sound" or "check" for a repair/review request, else None."""
    text = text or ""
    if _CHECK.search(text):
        return "check"
    topic = _TOPIC.search(text)
    if not topic or not _FIX.search(text):          # either order: "lost DNS. Can you fix it?" (2026-12-04)
        return None
    return "network" if topic.group("net") else "sound"


def _clock(t: float) -> str:
    return time.strftime("%-I:%M %p", time.localtime(t)).lower()


# --- the real probes (each replaced by a fake in tests) -------------------------------------------------------

def read_wifi_state(path: Path = WIFI_STATE) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def wifi_present(sys_net: Path = SYS_NET) -> bool:
    try:
        return any((d / "wireless").exists() for d in sys_net.iterdir())
    except OSError:
        return False


def resolves(name: str = DNS_NAME, timeout: float = 3.0) -> bool:
    ok: list[bool] = []

    def look() -> None:
        try:
            socket.getaddrinfo(name, 443)
            ok.append(True)
        except OSError:
            pass
    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(timeout)
    return bool(ok)


def failed_units() -> list[str]:
    try:
        out = subprocess.run(["systemctl", "--failed", "--no-legend", "--plain"], capture_output=True, text=True,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.split()[0] for line in out.splitlines() if line.split()]


def disk_free_gb(path: Path = Path.home()) -> float:
    return shutil.disk_usage(path).free / 1e9


def start_unit(unit: str, wait: bool) -> bool:
    """systemctl start a fix unit; allowed for adam by the polkit rule only. wait=False returns at once."""
    cmd = ["systemctl", "start", *([] if wait else ["--no-block"]), unit]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=90).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class Health:
    def __init__(self, wifi_state: Callable[[], dict] = read_wifi_state, present: Callable[[], bool] = wifi_present,
                 dns: Callable[[], bool] = resolves, failed: Callable[[], list[str]] = failed_units,
                 disk_gb: Callable[[], float] = disk_free_gb, recoveries: Callable[[float], list] = lambda t: [],
                 free_speaker: Callable[[], str] = lambda: "", start: Callable[[str, bool], bool] = start_unit,
                 clock: Callable[[], float] = time.time, house: Callable[[], list[str]] | None = None) -> None:
        self._wifi, self._present, self._dns, self._failed = wifi_state, present, dns, failed
        self._disk, self._recoveries, self._free_speaker = disk_gb, recoveries, free_speaker
        self._start, self._clock, self._house = start, clock, house

    # -- pieces ------------------------------------------------------------------------------------------------
    def _network(self, repair: bool, r: Report) -> bool:
        """Sentences about the network; True if it's up."""
        now, state = self._clock(), self._wifi()
        since = state.get("down_since")
        present = self._present()
        if since is None and present:
            return True
        if since is not None and now - since < DOWN_AFTER_S and present:
            return True
        what = "My Wi-Fi card has disappeared" if not present else "My network has been down"
        r.sentences.append(f"{what}{f' since {_clock(since)}' if since else ''}.")
        if state.get("gave_up"):
            r.sentences.append("Resetting the card hasn't brought it back; I need a reboot.")
        elif repair:
            if self._start("homeai-fix-wifi.service", False):
                r.started.append("homeai-fix-wifi.service")
                r.sentences.append("I've started a repair; give it a few minutes.")
            else:
                r.sentences.append("I couldn't start the repair; the fix service may not be installed.")
        return False

    def _names(self, repair: bool, r: Report) -> None:
        if self._dns():
            return
        if repair and self._start("homeai-fix-dns.service", True):
            r.started.append("homeai-fix-dns.service")
            fixed = self._dns()
            r.sentences.append("Name lookups were failing; I restarted the resolver"
                               + (" and they work again." if fixed else ", but they still fail."))
        else:
            r.sentences.append("Name lookups are failing" + ("; I couldn't restart the resolver." if repair else "."))

    def _house_check(self, r: Report) -> None:
        """Home Assistant, Alexa, Ring (homeai/house_health.py). Only asked when the network is up."""
        if self._house is None:
            return
        try:
            r.sentences += self._house()
        except Exception:  # noqa: BLE001 - HA down or a bad answer: say it plainly
            r.sentences.append(MSG_NO_HA)

    def network_problem(self) -> str | None:
        """Why house commands fail, if it's the network: "My network has been down since 3:02 am." Else None."""
        r = Report()
        return None if self._network(False, r) else " ".join(r.sentences)

    def _speaker(self, since: float, r: Report) -> None:
        recs = self._recoveries(since)
        if not recs:
            return
        n = len(recs)
        times = "once" if n == 1 else "twice" if n == 2 else f"{n} times"
        worst = recs[-1].how
        tail = {"suspended": "I freed it each time" if n > 1 else "I freed it",
                "pipewire": "I spoke through PipeWire instead",
                "failed": "and the last time I couldn't speak at all"}[worst]
        r.sentences.append(f"Another program held my speaker {times}; {tail}.")

    def _system(self, r: Report) -> None:
        failed = [u.removesuffix(".service") for u in self._failed()]
        if failed:
            shown = ", ".join(failed[:3]) + (f" and {len(failed) - 3} more" if len(failed) > 3 else "")
            r.sentences.append(f"Failed services: {shown}.")
        free = self._disk()
        if free < DISK_MIN_GB:
            r.sentences.append(f"Disk space is low: {free:.0f} gigabytes free.")

    # -- what callers use ----------------------------------------------------------------------------------------
    def review(self, since: float, repair: bool = True) -> Report:
        """For the status update: everything, repairing the network if it's down."""
        r = Report()
        if self._network(repair, r):
            self._names(repair, r)
            self._house_check(r)
        self._speaker(since, r)
        self._system(r)
        return r

    def handle(self, what: str, since: float) -> str:
        """A spoken request: "network", "sound" or "check"."""
        if what == "sound":
            said = self._free_speaker()
            return said or "My speaker is free; nothing else is holding it."
        if what == "network":
            r = Report()
            if self._network(True, r):
                self._names(True, r)
            return r.say() if r.sentences else "My network is working; I can reach the router and look up names."
        return self.review(since).say()


def free_speaker_now(output_device: str) -> str:
    """'Fix your sound': suspend the PipeWire sink sitting on Jarvis's speaker, if any."""
    from . import audio_out
    sink = audio_out.find_sink(output_device)
    if not sink:
        return ""
    if audio_out.suspend(sink):
        return "PipeWire had my speaker; I've asked it to let go."
    return "PipeWire has my speaker and wouldn't let go; I'll speak through it instead."
