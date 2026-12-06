"""'Hey Jarvis, status update': what's new since you last asked (asked for by Adam 2026-11-07).

For an admin (HOMEAI_STATUS_ADMINS, default Adam):
- voice profiles created since their last update (first time: the last week),
- doorbell rings and motion since their last update, at most the last 24 hours,
- failed remote-app logins and locked logins since their last update (Adam, 2026-11-12),
- Wi-Fi outages the watchdog fixed (tools/net/wifi_watchdog.py; Adam 2026-11-17: Jarvis should know about
  her own problems),
- a review of the machine itself, repairing what it can (homeai/health.py; Adam 2026-12-04: "a review of the
  local machine for issues like the stuck sound output and the network ... attempt the recovery"),
- a short weather summary.
Anyone else gets the weather. Nothing goes to the agent: the sentences are
built here, so the reply is short and can't wander off into a lookup.

"Since your last update" is a small JSON ledger per person, moved on only
after a complete update, so a doorbell lookup that failed is reported again.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from homeai.fsutil import atomic_write_json

log = logging.getLogger("homeai.status_update")

LEDGER = Path.home() / ".local/share/homeai/status_update.json"
DAY_S = 24 * 3600
FIRST_LOOK_S = 7 * DAY_S
TRIGGER = re.compile(r"^(?:(?:give|get) me |can i (?:get|have) |let'?s (?:have|get) |i'?d like |what'?s )?"
                     r"(?:a |an |the |my )?status(?: update| report)?$|^what did i miss$|^catch me up$")

MSG_NO_NEWS = "No new voices and no doorbell alerts since your last update."
MSG_DOOR_FAILED = "I couldn't check the doorbell."
MSG_WEATHER_FAILED = "I couldn't get the weather."
MSG_LOGINS_FAILED = "I couldn't check the app logins."
MSG_MACHINE_FAILED = "I couldn't check my own machine."


def is_request(text: str) -> bool:
    said = re.sub(r"^(?:hey jarvis|jarvis)[, ]+", "", text.lower().strip())
    said = re.sub(r"^(?:please|can you|could you)[, ]+|[, ]+please$", "", said)
    return bool(TRIGGER.match(re.sub(r"[.!?]+$", "", said).strip()))


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _clock_time(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%I:%M %p").lstrip("0").replace("AM", "am").replace("PM", "pm")


def _count(n: int, one: str, many: str) -> str:
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    return f"{words.get(n, n)} {one if n == 1 else many}"


def voices_sentence(names: list[str]) -> str:
    return f"New voice{'s' if len(names) > 1 else ''} since your last update: {_and(names)}."


def doors_sentence(alerts: dict[tuple[str, str], list[float]]) -> str:
    """'At the front door: two rings and five motion alerts, the latest at 3:40 pm.'"""
    parts = []
    for door in sorted({door for door, _ in alerts}):
        rings, motion = alerts.get((door, "ring"), []), alerts.get((door, "motion"), [])
        what = [x for x in (rings and _count(len(rings), "ring", "rings"),
                            motion and _count(len(motion), "motion alert", "motion alerts")) if x]
        latest = max(rings + motion)
        parts.append(f"At the {door}: {_and(what)}, the latest at {_clock_time(latest)}.")
    return " ".join(parts)


WIFI_EVENTS = Path("/var/lib/homeai-wifi-watchdog/events.jsonl")   # written by tools/net/wifi_watchdog.py
REBOOT_EVENTS = Path.home() / ".local/share/homeai/wifi_reboot_outages.jsonl"   # homeai/boot_outages.py
_FIX = {"reconnect": "reconnecting", "reload": "restarting the Wi-Fi driver", "reset": "resetting the Wi-Fi card"}


def wifi_outages(path: Path = WIFI_EVENTS, reboots: Path = REBOOT_EVENTS) -> Callable[[float, float], list[dict]]:
    """Outages that ended in (since, until]: fixed by the watchdog, or found after the reboot that fixed them
    (reported by when they were found, so they're said once). No files: none."""
    def ask(since: float, until: float) -> list[dict]:
        out = []
        for p in (path, reboots):
            try:
                lines = Path(p).read_text().splitlines()
            except FileNotFoundError:
                continue
            for line in lines:
                try:
                    event = json.loads(line)
                    when = float(event.get("recorded_at", event["back_at"]))
                    if since < when <= until and event.get("down_since") is not None:
                        out.append(event)
                except (ValueError, KeyError, TypeError):
                    continue
        return out
    return ask


def outages_sentence(events: list[dict]) -> str:
    """'My Wi-Fi dropped at 4:32 am for six minutes; reconnecting fixed it.' (several: count, then the latest)"""
    latest = max(events, key=lambda e: e["back_at"])
    minutes = max(1, round((latest["back_at"] - latest["down_since"]) / 60))
    span = _count(minutes, "minute", "minutes") if minutes < 120 else f"{round(minutes / 60)} hours"
    fixed = [a for a in latest.get("actions") or [] if a.get("ok")]
    how = f"{_FIX.get(fixed[-1].get('action'), 'reconnecting')} fixed it" if fixed else "it came back"
    if latest.get("fixed_by") == "reboot":
        how = "nothing I tried worked, and only the reboot fixed it"
    when = f"at {_clock_time(latest['down_since'])} for {span}"
    if len(events) == 1:
        return f"My Wi-Fi dropped {when}; {how}."
    return f"My Wi-Fi dropped {_count(len(events), 'time', 'times')}, the latest {when}; {how}."


def logins_sentence(alerts) -> str:
    """'Four failed app logins for Ani; that login is locked until 3:40 pm.' (alerts: accounts.LoginAlerts)"""
    parts = []
    for name in sorted(set(alerts.failed) | set(alerts.locked), key=lambda n: n or ""):
        if name is None:
            continue
        n = alerts.failed.get(name, 0)
        what = f"{_count(n, 'failed app login', 'failed app logins').capitalize()} for {name.title()}" if n else \
            f"{name.title()}'s app login"
        if name in alerts.locked:
            when = alerts.locked[name]
            when = when.timestamp() if hasattr(when, "timestamp") else float(when)
            what += f"{'; that login' if n else ''} is locked until {_clock_time(when)}"
        parts.append(what + ".")
    if alerts.unknown:
        parts.append(f"{_count(alerts.unknown, 'failed app login', 'failed app logins').capitalize()} "
                     "with a name that has no login.")
    return " ".join(parts)


class Ledger:
    """When each person last had a status update. A broken file starts fresh, never stops Jarvis."""

    def __init__(self, path: Path = LEDGER) -> None:
        self.path = Path(path)

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def last(self, person: str) -> float | None:
        value = self._read().get(person.lower())
        return float(value) if isinstance(value, (int, float)) else None

    def mark(self, person: str, when: float) -> None:
        data = self._read()
        data[person.lower()] = when
        try:
            atomic_write_json(self.path, data)
        except OSError as exc:
            log.warning("could not save the status ledger: %s", exc)


class StatusUpdate:
    def __init__(self, profiles: Callable[[], list], door_alerts: Callable[[float, float], dict] | None,
                 weather: Callable[[], str], admins: tuple[str, ...] = ("Adam",), ledger: Ledger | None = None,
                 clock: Callable[[], float] = time.time,
                 login_alerts: Callable[[float, float], object] | None = None,
                 outages: Callable[[float, float], list[dict]] | None = None,
                 machine: Callable[[float], str] | None = None) -> None:
        self._profiles, self._doors, self._weather = profiles, door_alerts, weather
        self._logins, self._outages, self._machine = login_alerts, outages, machine
        self.admins = tuple(a.lower() for a in admins)
        self.ledger, self._clock = ledger or Ledger(), clock

    def handle(self, text: str, speaker: str | None) -> str | None:
        """The update to speak, or None if ``text`` isn't asking for one."""
        if not is_request(text):
            return None
        return self.compose(speaker)

    def compose(self, speaker: str | None) -> str:
        now = self._clock()
        parts: list[str] = []
        complete = True
        admin = bool(speaker) and speaker.lower() in self.admins
        if admin:
            last = self.ledger.last(speaker)
            since_voices = last if last is not None else now - FIRST_LOOK_S
            since_doors = max(last if last is not None else 0.0, now - DAY_S)
            names = [p.name for p in self._profiles()
                     if p.created_at > since_voices and p.name.lower() != speaker.lower()]
            news = [voices_sentence(sorted(names))] if names else []
            if self._doors is not None:
                try:
                    alerts = self._doors(since_doors, now)
                    if alerts:
                        news.append(doors_sentence(alerts))
                except Exception as exc:  # noqa: BLE001 - HA down: say so, report it again next time
                    log.warning("status update: doorbell history failed: %s", exc)
                    news.append(MSG_DOOR_FAILED)
                    complete = False
            if self._logins is not None:
                try:
                    logins = self._logins(since_voices, now)
                    if logins:
                        news.append(logins_sentence(logins))
                except Exception as exc:  # noqa: BLE001 - database down: say so, report it again next time
                    log.warning("status update: login check failed: %s", exc)
                    news.append(MSG_LOGINS_FAILED)
                    complete = False
            if self._outages is not None:
                try:
                    dropped = self._outages(since_voices, now)
                    if dropped:
                        news.append(outages_sentence(dropped))
                except Exception as exc:  # noqa: BLE001 - an unreadable outage log never spoils the update
                    log.warning("status update: Wi-Fi outage log failed: %s", exc)
            parts += news or [MSG_NO_NEWS]
            if self._machine is not None:
                try:
                    parts.append(self._machine(since_voices))
                except Exception as exc:  # noqa: BLE001 - a broken check never spoils the update
                    log.warning("status update: machine review failed: %s", exc)
                    parts.append(MSG_MACHINE_FAILED)
        try:
            parts.append(self._weather())
        except Exception as exc:  # noqa: BLE001 - weather service down
            log.warning("status update: weather failed: %s", exc)
            parts.append(MSG_WEATHER_FAILED)
        if admin and complete:
            self.ledger.mark(speaker, now)
        return " ".join(p for p in parts if p)


def db_login_alerts(dsn: str) -> Callable[[float, float], object]:
    """Failed logins from the auth audit (remote/accounts.py). No auth schema yet = nothing to report."""
    def ask(since: float, until: float):
        import psycopg

        from .remote.accounts import LoginAlerts, login_alerts

        utc = timezone.utc
        try:
            return login_alerts(lambda: psycopg.connect(dsn, connect_timeout=3),
                                datetime.fromtimestamp(since, utc), datetime.fromtimestamp(until, utc))
        except psycopg.errors.InvalidSchemaName:
            return LoginAlerts({}, {}, 0)
    return ask


def build(home, admins: tuple[str, ...], profiles: Callable[[], list], location: str,
          memory_dsn: str | None = None, machine: Callable[[float], str] | None = None) -> StatusUpdate:
    """The real one: Home Assistant history for the doorbell, Open-Meteo for the weather, the auth audit."""
    from .doorbell import door_alerts
    from .weather import get_weather

    doors = (lambda since, until: door_alerts(home, since, until)) if home is not None else None
    return StatusUpdate(profiles, doors, lambda: get_weather(location).spoken(include_place=False), admins=admins,
                        login_alerts=db_login_alerts(memory_dsn) if memory_dsn else None, outages=wifi_outages(),
                        machine=machine)
