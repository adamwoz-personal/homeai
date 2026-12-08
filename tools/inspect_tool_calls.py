# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""What did Jarvis's tools tell him, turn by turn? Read-only.

Why: 2026-12-08, a weather answer for Sautee Nacoochee did not match the tool's numbers and nothing showed what
the tool had returned. homeai/tool_audit.py now logs every call to our MCP tools; this lines them up with the
transcript so a reply can be checked against the tool answers behind it.

Usage:
    .venv/bin/python tools/inspect_tool_calls.py              # last 5 turns
    .venv/bin/python tools/inspect_tool_calls.py --turns 20
    .venv/bin/python tools/inspect_tool_calls.py --calls 30   # just the last 30 calls, no transcript
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homeai.config import Config  # noqa: E402
from homeai.tool_audit import audit_path, group, read  # noqa: E402


def show_call(c: dict) -> str:
    mark = "ok " if c.get("ok") else "ERR"
    return f"    {mark} {c.get('tool')}({c.get('arguments')}) {c.get('ms')} ms\n        -> {c.get('result')!r}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--calls", type=int, help="list the last N calls only")
    a = ap.parse_args(argv)
    calls = read()
    if a.calls:
        for c in calls[-a.calls:]:
            print(c.get("ts"), show_call(c).lstrip())
        return 0
    path = Path(Config().transcript.path)
    turns = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    for line in lines:
        try:
            turns.append(json.loads(line))
        except ValueError:
            pass
    print(f"audit: {audit_path()}  ({len(calls)} calls)")
    for turn, mine in group(turns, calls)[-a.turns:]:
        said = turn.get("heard") or turn.get("typed") or turn.get("text") or ""
        print(f"\n{turn.get('ts')} [{turn.get('source', 'voice')}] {said!r}")
        print(f"  reply: {str(turn.get('reply', ''))[:300]!r}")
        print("\n".join(show_call(c) for c in mine) if mine else "    (no tool calls of ours)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
