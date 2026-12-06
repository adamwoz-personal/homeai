# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Away mode's eyes: Home Assistant sensors turned into away.Event (plans/SECURITY_MODE_PLAN.md §3, step 2).

Polls HA states (like doorbell.DoorbellWatcher) and reports edges:
- motion / occupancy / presence binary sensors turning on -> "motion" in that room (the Echo motion sensors),
- smoke / carbon monoxide / gas binary sensors turning on -> "smoke" / "co",
- Ring event entities (doorbell ding or motion) changing -> "front_door".
The first poll only takes a baseline. Measured 2026-12-06: 5 Echo motion sensors, plus Ring front door; how
reliably the Echos see a person is unverified (plan step 0a: Adam walks each room).
"""
from __future__ import annotations

import re

from .away import Event

_MOTION = ("motion", "occupancy", "presence")
_ALARM = {"smoke": "smoke", "carbon_monoxide": "co", "gas": "co"}


def room(state: dict) -> str:
    """'Ani's Echo Motion' -> "Ani's Echo"; falls back to the entity id."""
    name = (state.get("attributes") or {}).get("friendly_name") or state.get("entity_id", "")
    return re.sub(r"\s+(?:motion|occupancy|presence)(?: sensor)?$", "", name, flags=re.IGNORECASE).strip()


def classify(state: dict) -> str | None:
    eid = state.get("entity_id", "")
    dc = (state.get("attributes") or {}).get("device_class")
    if eid.startswith("binary_sensor."):
        if dc in _MOTION:
            return "motion"
        return _ALARM.get(dc)
    if eid.startswith("event.") and "Ring.com" in str((state.get("attributes") or {}).get("attribution", "")):
        return "front_door"
    return None


def rooms_with_motion(states: list[dict], except_rooms: tuple[str, ...] = ()) -> list[str]:
    """Rooms whose motion sensor is on now (for "someone still seems to be home")."""
    skip = tuple(r.lower() for r in except_rooms if r)
    return sorted(room(s) for s in states if classify(s) == "motion" and s.get("state") == "on"
                  and not any(k in room(s).lower() for k in skip))


class Sensors:
    def __init__(self) -> None:
        self._seen: dict[str, str] | None = None

    def poll(self, states: list[dict], now: float) -> list[Event]:
        current, kinds = {}, {}
        for s in states:
            kind = classify(s)
            if kind:
                current[s["entity_id"]] = str(s.get("state"))
                kinds[s["entity_id"]] = (kind, s)
        previous, self._seen = self._seen, current
        if previous is None:
            return []
        out = []
        for eid, value in current.items():
            if eid not in previous or value == previous[eid] or value in ("unavailable", "unknown"):
                continue
            kind, s = kinds[eid]
            if kind == "front_door":
                out.append(Event("front_door", "the front door", now))
            elif value == "on":
                out.append(Event(kind, room(s), now))
        return out
