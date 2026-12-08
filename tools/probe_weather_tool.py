# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""What does Jarvis's weather tool return for a place? (read-only: it only asks the weather service)

Why: 2026-12-08, "What's the weather like in Sautee Nacoochee, Georgia today?" failed three times with ZeroClaw's
"invalid semantic completion"; tools/probe_agent_prompt.py --real-reply showed the model calling
homeai__weather({"location": "Sautee Nacoochee, Georgia", "day": "today"}). This calls the same tool function the
MCP server runs, with the same arguments, and prints its answer or its error, with timing.

Usage: .venv/bin/python tools/probe_weather_tool.py "Sautee Nacoochee, Georgia" [--day today] [--runs 2]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homeai.mcp_server import _tool_weather  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("location")
    ap.add_argument("--day", default="today")
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args(argv)
    for _ in range(a.runs):
        t = time.perf_counter()
        try:
            out = _tool_weather({"location": a.location, "day": a.day})
            print(f"{(time.perf_counter() - t) * 1000:6.0f} ms  OK   {out!r}")
        except Exception as exc:  # noqa: BLE001 - showing what the agent would get is the point
            print(f"{(time.perf_counter() - t) * 1000:6.0f} ms  {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
