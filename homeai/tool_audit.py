# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""An audit line for every call to our own MCP tools (homeai/mcp_server.py): what the agent asked, what it got.

Why: 2026-12-08, Jarvis gave weather for Sautee Nacoochee (52 F, high 64) that did not match what the tool
returns (56 F, high 58), and nothing recorded what the tool actually told the model; earlier the same day,
misheard probe turns reached the real agent and their tool calls could not be checked either.

One JSON line per call: ts, tool, arguments, ok, ms, result (first RESULT_CHARS). Local file, mode 0600 (its folder 0700 if
this creates it); rotated at MAX_BYTES with one older file kept. Writing it never raises: an audit failure must not turn a
working tool call into an error. Only our tools; Home Assistant's and the other MCP servers are not covered.
Read it with tools/inspect_tool_calls.py.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("homeai.tool_audit")

RESULT_CHARS = 500
ARGS_CHARS = 1000
MAX_BYTES = 5 * 1024 * 1024


def audit_path() -> Path:
    env = os.environ.get("HOMEAI_TOOL_AUDIT", "").strip()
    if env:
        return Path(env)
    # ~/.local/share/homeai, not ~/.local/state: Jarvis's service sandbox can write only the former
    # (deploy/systemd/homeai.system.service.in ReadWritePaths; 2026-12-09 the audit could not be written).
    base = os.environ.get("XDG_DATA_HOME", "").strip() or str(Path.home() / ".local/share")
    return Path(base) / "homeai" / "tool-calls.jsonl"


def entry(tool: str, arguments: Any, ok: bool, ms: float, result: str) -> dict:
    args = json.dumps(arguments, default=str, ensure_ascii=False)
    if len(args) > ARGS_CHARS:
        args = args[:ARGS_CHARS] + "…"
    text = str(result)
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "tool": str(tool),
        "arguments": args,
        "ok": bool(ok),
        "ms": round(ms),
        "result": text[:RESULT_CHARS] + ("…" if len(text) > RESULT_CHARS else ""),
    }


def _rotate(path: Path) -> None:
    if path.exists() and path.stat().st_size >= MAX_BYTES:
        os.replace(path, path.with_name(path.name + ".1"))


def record(tool: str, arguments: Any, ok: bool, ms: float, result: str, path: Path | None = None) -> bool:
    """Append one audit line; False (and a warning) if it could not be written. Never raises."""
    try:
        path = path or audit_path()
        if not path.parent.exists():
            path.parent.mkdir(parents=True, mode=0o700)   # an existing folder (shared with the transcript) is left as is
        _rotate(path)
        line = json.dumps(entry(tool, arguments, ok, ms, result), ensure_ascii=False) + "\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except Exception as exc:  # noqa: BLE001 - see module docstring
        log.warning("tool audit not written: %s", exc)
        return False


def read(path: Path | None = None) -> list[dict]:
    """Every audit line, oldest first, the rotated file included; unreadable lines skipped."""
    path = path or audit_path()
    out = []
    for p in (path.with_name(path.name + ".1"), path):
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def group(turns: list[dict], calls: list[dict]) -> list[tuple[dict, list[dict]]]:
    """Each transcript turn with the tool calls made for it: those after the previous turn ended and up to this
    one's end (turn ``ts`` is written when the reply is done). Calls in other agents' turns (the builder, phone
    probes) can land in the same window; they are shown, not hidden."""
    out, prev = [], ""
    for turn in sorted(turns, key=lambda t: _utc(t.get("ts", ""))):
        ts = turn.get("ts", "")
        mine = [c for c in calls if prev < _utc(c.get("ts", "")) <= _utc(ts)]
        out.append((turn, mine))
        prev = _utc(ts)
    return out


def _utc(ts: str) -> str:
    """ISO time in UTC with milliseconds, so strings compare in time order whatever offset they were written in."""
    try:
        return datetime.fromisoformat(ts).astimezone(timezone.utc).isoformat(timespec="milliseconds")
    except (TypeError, ValueError):
        return ""
