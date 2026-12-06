# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Away mode: the house watches for people while Adam is out (plans/SECURITY_MODE_PLAN.md rev 2, steps 1-2).

Events and alerts only. Recording sound or video waits for the notice + lawyer gate (HOMEAI_AWAY_RECORDING, §2),
and nothing here records anything.

States: home -> arming (2 min to get out) -> armed -> alert; disarm returns to home.
Scoring (§3): one signal alone is logged; two independent sources within PAIR_S is an intrusion alert; smoke,
CO or glass is an alert on its own. An arrival signal (front door, a voice at Jarvis) starts a grace period:
Jarvis says once "Away mode is on; say the PIN", and with no PIN in GRACE_S the alert goes out.
Disarm: Adam's voice AND the spoken PIN (rev 1 measured Adam's voice at 0.29 once; an intruder could just say "I'm
home"). Two wrong PINs is an alert and locks PIN entry for LOCKOUT_S. Recording-related: the alert window stays
open KEEP_AFTER_ALERT_S after any alert even if someone disarms (a thief forcing a disarm).

Pure: a fake clock drives it in tests. The PIN is stored as a salted PBKDF2 hash in a 0600 file.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from .home_intents import parse_number

ARM_DELAY_S = 120
PAIR_S = 120
GRACE_S = 60
LOCKOUT_S = 300
KEEP_AFTER_ALERT_S = 600
WRONG_PIN_LIMIT = 2
ALONE = ("smoke", "co", "glass")                    # alert on their own
ARRIVALS = ("front_door", "voice")                  # someone coming in or talking: ask for the PIN
PIN_PATH = Path.home() / ".config/homeai/away_pin.json"
STATE_PATH = Path.home() / ".local/share/homeai/away.json"


@dataclass(frozen=True)
class Event:
    kind: str           # motion | front_door | voice | smoke | co | glass
    source: str         # e.g. "basement" (the room), "front door", "jarvis"
    at: float


@dataclass(frozen=True)
class Alert:
    reason: str         # sentence for Adam's phone
    at: float
    events: tuple[Event, ...]


@dataclass
class Away:
    state: str = "home"
    armed_at: float | None = None
    arming_since: float | None = None
    recent: list[Event] = field(default_factory=list)
    grace_until: float | None = None
    asked_pin: bool = False
    wrong: int = 0
    locked_until: float = 0.0
    last_alert: Alert | None = None
    log: list[Event] = field(default_factory=list)

    # -- arming -------------------------------------------------------------------------------------------------
    def arm(self, now: float, someone_home: bool, force: bool = False) -> str:
        if self.state in ("arming", "armed", "alert"):
            return "Away mode is already on."
        if someone_home and not force:
            return "Someone still seems to be home. Say arm anyway to arm it."
        self.state, self.arming_since = "arming", now
        self.recent, self.grace_until, self.asked_pin, self.wrong = [], None, False, 0
        return f"Away mode in {ARM_DELAY_S // 60} minutes."

    def tick(self, now: float) -> Alert | None:
        """Call every few seconds: finishes arming, and ends an unanswered grace period with an alert."""
        if self.state == "arming" and self.arming_since is not None and now - self.arming_since >= ARM_DELAY_S:
            self.state, self.armed_at = "armed", now
        if self.state == "armed" and self.grace_until is not None and now >= self.grace_until:
            self.grace_until = None
            return self._alert("Someone came in and didn't give the PIN", now)
        return None

    # -- signals ------------------------------------------------------------------------------------------------
    def event(self, ev: Event) -> tuple[Alert | None, str | None]:
        """(alert, what Jarvis says now). Signals before armed are ignored."""
        if self.state not in ("armed", "alert"):
            return None, None
        self.log.append(ev)
        if ev.kind in ALONE:
            return self._alert(f"{_KIND_WORDS[ev.kind]} at {ev.source}", ev.at), None
        self.recent = [e for e in self.recent if ev.at - e.at <= PAIR_S] + [ev]
        sources = {e.source for e in self.recent}
        if self.state == "armed" and len(sources) >= 2:
            where = " and ".join(sorted(sources))
            return self._alert(f"Activity in {where} while nobody should be home", ev.at), None
        say = None
        if ev.kind in ARRIVALS and self.state == "armed" and not self.asked_pin:
            self.asked_pin, self.grace_until = True, ev.at + GRACE_S
            say = "Away mode is on. Say the PIN."
        return None, say

    def _alert(self, reason: str, now: float) -> Alert:
        self.state = "alert"
        self.last_alert = Alert(reason, now, tuple(self.recent))
        return self.last_alert

    # -- disarming ----------------------------------------------------------------------------------------------
    def disarm(self, pin_ok: bool, is_adam: bool, now: float, from_phone: bool = False) -> tuple[str, Alert | None]:
        """(what Jarvis says, alert). From the phone needs no PIN (the phone is the second factor)."""
        if self.state == "home":
            return "Away mode is off.", None
        if self.state == "arming" and is_adam:            # still here, changed his mind: no PIN needed
            self.state, self.arming_since = "home", None
            return "OK, away mode cancelled.", None
        if not from_phone:
            if now < self.locked_until:
                return "PIN entry is locked for a few minutes.", None
            if not (pin_ok and is_adam):
                self.wrong += 1
                if self.wrong >= WRONG_PIN_LIMIT:
                    self.locked_until = now + LOCKOUT_S
                    self.wrong = 0
                    return "That's not right.", self._alert("Wrong PIN twice at Jarvis", now)
                return "That's not right.", None
        self.state, self.grace_until, self.asked_pin, self.wrong, self.recent = "home", None, False, 0, []
        return "Away mode is off. Welcome home.", None

    def keep_recording(self, now: float) -> bool:
        """Recording (when allowed) runs while armed and KEEP_AFTER_ALERT_S after any alert, disarmed or not."""
        if self.state in ("armed", "alert"):
            return True
        return self.last_alert is not None and now - self.last_alert.at < KEEP_AFTER_ALERT_S


_KIND_WORDS = {"smoke": "Smoke alarm", "co": "Carbon monoxide alarm", "glass": "Breaking glass"}


def save_state(a: Away, path: Path = STATE_PATH) -> None:
    """Armed survives a Jarvis restart (an intruder pulling the plug shouldn't disarm the house)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"state": a.state, "armed_at": a.armed_at, "arming_since": a.arming_since}))


def load_state(path: Path = STATE_PATH) -> Away:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return Away()
    state = raw.get("state") if raw.get("state") in ("home", "arming", "armed", "alert") else "home"
    a = Away(state=state, armed_at=raw.get("armed_at"), arming_since=raw.get("arming_since"))
    if a.state == "alert":
        a.state = "armed"                   # the alert already went out; keep watching
    return a


# --- PIN ----------------------------------------------------------------------------------------------------------

_DIGITS = {"oh": 0, "o": 0, "zero": 0}


def spoken_pin(text: str) -> str | None:
    """'one two three four' / '1 2 3 4' / '1234' / 'pin is 4 3 2 1' -> '1234'; None without 4-8 digits."""
    out = []
    for w in re.findall(r"[a-z]+|\d+", (text or "").lower()):
        if w.isdigit():
            out.append(w)
        elif w in _DIGITS:
            out.append(str(_DIGITS[w]))
        else:
            n = parse_number(w)
            if n is not None and 0 <= n <= 9 and n == int(n):
                out.append(str(int(n)))
    pin = "".join(out)
    return pin if 4 <= len(pin) <= 8 else None


def set_pin(pin: str, path: Path = PIN_PATH) -> None:
    if not re.fullmatch(r"\d{4,8}", pin):
        raise ValueError("a PIN is 4 to 8 digits")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), 200_000).hex()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"salt": salt, "hash": digest}, f)
    os.chmod(path, 0o600)


def check_pin(pin: str | None, path: Path = PIN_PATH) -> bool:
    if not pin:
        return False
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(rec["salt"]), 200_000).hex()
    return hmac.compare_digest(digest, rec["hash"])


def has_pin(path: Path = PIN_PATH) -> bool:
    return path.exists()


# --- phrases ------------------------------------------------------------------------------------------------------

_ARM = re.compile(r"\b(?:i'?m leaving|i am leaving|away mode(?: on)?|arm (?:the house|away mode|it)|"
                  r"we'?re (?:all )?leaving|nobody(?:'s| is) home)\b", re.IGNORECASE)
_FORCE = re.compile(r"\barm (?:it )?anyway\b", re.IGNORECASE)
_DISARM = re.compile(r"\b(?:i'?m home|i am home|disarm|away mode off|turn off away mode)\b", re.IGNORECASE)
_STATUS = re.compile(r"\bis away mode on\b|\baway mode status\b", re.IGNORECASE)


def parse(text: str) -> str | None:
    """'arm' | 'force' | 'disarm' | 'status' | None. The PIN itself is read by spoken_pin."""
    t = text or ""
    if _FORCE.search(t):
        return "force"
    if _STATUS.search(t):
        return "status"
    if _DISARM.search(t):
        return "disarm"
    if re.search(r"\baway mode off\b", t, re.IGNORECASE):
        return "disarm"
    if _ARM.search(t):
        return "arm"
    return None


def main(argv: list[str] | None = None) -> int:
    """Set the away-mode PIN: .venv/bin/python -m homeai.away set-pin (asked twice, never echoed)."""
    import getpass
    import sys
    args = sys.argv[1:] if argv is None else argv
    if args[:1] != ["set-pin"]:
        print("usage: python -m homeai.away set-pin")
        return 2
    pin = getpass.getpass("Away-mode PIN (4-8 digits): ")
    if pin != getpass.getpass("Again: "):
        print("They don't match; nothing changed.")
        return 1
    try:
        set_pin(pin)
    except ValueError as exc:
        print(exc)
        return 1
    print(f"PIN saved (hashed) in {PIN_PATH}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
