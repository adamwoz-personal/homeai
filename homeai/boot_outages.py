# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Wi-Fi outages the watchdog never fixed, found after the reboot that did (plans/SELF_DIAGNOSIS_PLAN.md item 3).

Why: the watchdog records an outage only when the gateway answers again. On 2026-12-04 the Wi-Fi card locked up
at 03:02 and only Adam's reboot at 10:29 fixed it, so the outage was never written and the status update never
mentioned it. Its state lived in /run, which the reboot cleared. The journal survives: at start Jarvis reads the
previous boot's watchdog lines and, if the last outage never ended, records it once (per boot id) in OUT. The
status update reads OUT next to the watchdog's own file.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

OUT = Path.home() / ".local/share/homeai/wifi_reboot_outages.jsonl"
UNITS = ("homeai-wifi-watchdog.service", "homeai-fix-wifi.service")
_SILENT = re.compile(r"wifi-watchdog: gateway \S+ silent for (\d+)s: (\w+)")
_BACK = "answers again"


def unresolved(lines: list[tuple[float, str]]) -> dict | None:
    """(time, message) watchdog lines in order -> the outage still open at the end, else None."""
    current: dict | None = None
    for ts, msg in lines:
        if _BACK in msg:
            current = None
            continue
        m = _SILENT.search(msg)
        if not m:
            continue
        if current is None:
            current = {"down_since": ts - int(m.group(1)), "actions": []}
        current["actions"].append({"at": ts, "action": m.group(2), "ok": False})
    return current


def _journal(args: list[str]) -> list[dict]:
    out = subprocess.run(["journalctl", "--no-pager", "-o", "json", *args], capture_output=True, text=True,
                         timeout=30).stdout
    rows = []
    for line in out.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def previous_boot(journal=_journal) -> dict | None:
    """The previous boot's unresolved outage as an outage event ("fixed_by": "reboot"), or None."""
    unit_args = [a for u in UNITS for a in ("-u", u)]
    rows = journal(["-b", "-1", *unit_args])
    lines = [(int(r["__REALTIME_TIMESTAMP"]) / 1e6, str(r.get("MESSAGE", ""))) for r in rows
             if "__REALTIME_TIMESTAMP" in r]
    outage = unresolved(lines)
    if outage is None:
        return None
    last = journal(["-b", "-1", "-n", "1"])
    if not last:
        return None
    outage.update(back_at=int(last[-1]["__REALTIME_TIMESTAMP"]) / 1e6, fixed_by="reboot",
                  boot=last[-1].get("_BOOT_ID", ""))
    return outage


def record(outage: dict | None, path: Path = OUT, now: float | None = None) -> bool:
    """Append once per boot id. True if written."""
    if outage is None:
        return False
    try:
        seen = {json.loads(line).get("boot") for line in path.read_text().splitlines() if line.strip()}
    except FileNotFoundError:
        seen = set()
    except (OSError, ValueError):
        seen = set()
    if outage.get("boot") in seen:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({**outage, "recorded_at": now if now is not None else time.time()}) + "\n")
    return True


def check_at_start(journal=_journal, path: Path = OUT) -> None:
    try:
        if record(previous_boot(journal), path):
            log.warning("previous boot ended with the Wi-Fi down; recorded for the status update")
    except Exception:  # noqa: BLE001 - never stop Jarvis starting over a journal read
        log.warning("couldn't read the previous boot's watchdog log", exc_info=True)


if __name__ == "__main__":      # .venv/bin/python -m homeai.boot_outages : what the previous boot left (read-only)
    print(json.dumps(previous_boot(), indent=1))
