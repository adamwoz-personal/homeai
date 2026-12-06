# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""What the machine review would say about Home Assistant, Alexa and Ring right now (homeai/house_health.py).

Why: the checks are pure and unit-tested; this runs them on the live house (read-only: states + entity
registry) and prints the counts behind each verdict, so a false alarm can be traced.

Usage: .venv/bin/python tools/inspect_house_health.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homeai import house_health as HH  # noqa: E402
from homeai.ha_client import HAClient, load_settings  # noqa: E402


def main() -> int:
    client = HAClient(load_settings())
    states = client.states()
    plats = HH.platforms(client._ws_command("config/entity_registry/list"))
    by_state = {s["entity_id"]: s for s in states}
    for p in ("alexa_devices", "ring"):
        ids = [e for e, q in plats.items() if q == p]
        c = Counter(by_state.get(e, {}).get("state", "missing") if not e.startswith(("event.", "sensor."))
                    else ("unavailable" if by_state.get(e, {}).get("state") == "unavailable" else "has value")
                    for e in ids)
        print(f"{p}: {len(ids)} entities; {dict(c)}")
    for s in states:
        if plats.get(s["entity_id"]) == "ring" and s["entity_id"].startswith(("event.", "sensor.")) and \
                ("last_activity" in s["entity_id"] or s["entity_id"].startswith("event.")):
            print(f"  {s['entity_id']}: {s.get('state')}")
    said = HH.review(states, plats)
    print("review:", said or "fine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
