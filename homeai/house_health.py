# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Is the house side working: Home Assistant, Alexa, Ring (plans/SELF_DIAGNOSIS_PLAN.md item 2).

Why: on 2026-11-17 the Alexa buttons went unavailable and routines silently did nothing. From 2026-10-15 to
11-15 Ring's push events stopped while its last-activity sensor kept updating, and nobody noticed for a month.
The machine review (homeai/health.py) adds these sentences to Adam's status update.

Pure: takes HA states plus the entity registry's platform per entity. A failing check never raises; the caller
says "I can't reach Home Assistant" for HAError.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable

DEAD_SHARE = 0.8              # this share of an integration's entities unavailable = the integration is down
RING_LAG_S = 15 * 60          # last activity this much newer than every event entity = push events stopped
_DOWN = ("unavailable",)


def _ts(value: str | None) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def platforms(registry: Iterable[dict]) -> dict[str, str]:
    """entity_id -> integration, from `config/entity_registry/list`."""
    return {e["entity_id"]: e.get("platform", "") for e in registry if e.get("entity_id")}


def _down(states: list[dict], ids: set[str]) -> bool:
    mine = [s for s in states if s.get("entity_id") in ids]
    if not mine:
        return False
    return sum(s.get("state") in _DOWN for s in mine) >= DEAD_SHARE * len(mine)


def _ring_lag(states: list[dict], ids: set[str]) -> tuple[float, float] | None:
    """(newest event, last activity) when Ring's activity is RING_LAG_S newer than every event entity."""
    mine = [s for s in states if s.get("entity_id") in ids]
    events = [_ts(s.get("state")) or _ts(s.get("last_changed")) for s in mine
              if s.get("entity_id", "").startswith("event.") and s.get("state") not in _DOWN]
    activity = [_ts(s.get("state")) for s in mine
                if s.get("entity_id", "").startswith("sensor.") and s.get("entity_id", "").endswith("_last_activity")]
    events, activity = [e for e in events if e], [a for a in activity if a]
    if not events or not activity:
        return None
    newest, act = max(events), max(activity)
    return (newest, act) if act - newest > RING_LAG_S else None


def review(states: list[dict], plats: dict[str, str]) -> list[str]:
    """Sentences about house integrations that are down; empty when fine."""
    by: dict[str, set[str]] = {}
    for eid, p in plats.items():
        by.setdefault(p, set()).add(eid)
    out = []
    if _down(states, by.get("alexa_devices", set())):
        out.append("Home Assistant can't reach Alexa, so routines and Echo announcements won't work.")
    ring = by.get("ring", set())
    if _down(states, ring):
        out.append("Home Assistant can't reach Ring.")
    else:
        lag = _ring_lag(states, ring)
        if lag:
            days = max(1, round((lag[1] - lag[0]) / 86400))
            out.append(f"Ring's doorbell events stopped arriving {days} day{'s' if days != 1 else ''} before "
                       f"its last activity; doorbell alerts may be missed.")
    return out
