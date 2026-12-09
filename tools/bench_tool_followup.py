# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""After the weather tool answers, how often does the voice model leave its reply empty (all of it in reasoning)?

Why: 2026-12-09, "What's the weather like tomorrow?" failed 3/3 live with ZeroClaw's "invalid semantic
completion". The capture showed the tool's answer reached the model and the model wrote the full reply into the
``reasoning`` field with ``content`` empty (thinking on: reasoning_effort medium, Adam's choice 2026-11-10).
This runs weather questions through tools/probe_agent_prompt.py --real-reply --allow-weather (only the read-only
weather tool can run; anything else is stripped) and classifies the model's reply after the tool answer.

Usage: .venv/bin/python tools/bench_tool_followup.py [--runs 3] [--question "..."]...
Result: ~/homeai-bench/tool-followup-<time>.json and counts on stdout.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path.home() / "homeai-bench"
QUESTIONS = [
    "What's the weather like tomorrow?",
    "What's the weather like today?",
    "What's the weather going to be on Saturday?",
    "What's the weather like in Sautee Nacoochee?",
]


def classify(replies: list[dict]) -> str:
    """From the model's raw replies: 'answered' (first reply after the tool has words), 'retried' (a later one
    does: ZeroClaw's retries or its no-thinking fallback provider), 'empty' (none does; reasoning only),
    'no-tool', or 'other'."""
    after = None
    for i, r in enumerate(replies):
        msg = ((r.get("choices") or [{}])[0].get("message") or {})
        if msg.get("tool_calls"):
            after = i + 1
    if after is None:
        return "no-tool"
    if after >= len(replies):
        return "other"
    def words(r):
        return ((((r.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
    if words(replies[after]):
        return "answered"
    if any(words(r) for r in replies[after + 1:]):
        return "retried"
    msg = ((replies[after].get("choices") or [{}])[0].get("message") or {})
    return "empty" if (msg.get("reasoning") or "").strip() else "other"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--question", action="append")
    a = ap.parse_args(argv)
    rows = []
    with tempfile.TemporaryDirectory(prefix="homeai-followup-") as tmp:
        for q in a.question or QUESTIONS:
            for run in range(a.runs):
                save = Path(tmp) / f"r{len(rows)}.json"
                subprocess.run([sys.executable, str(REPO / "tools/probe_agent_prompt.py"), "--real-reply",
                                "--allow-weather", "--save", str(save), q],
                               capture_output=True, text=True, timeout=600)
                rp = save.with_suffix(".replies.json")
                replies = json.loads(rp.read_text()) if rp.exists() else []
                kind = classify(replies)
                said = ""
                for r in replies[::-1]:
                    said = ((((r.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
                    if said:
                        break
                rows.append({"question": q, "run": run, "kind": kind, "calls": len(replies), "said": said,
                             "replies": replies})
                print(f"{kind:<9} {len(replies)} calls  {q}  -> {said[:110]!r}", flush=True)
    for q in a.question or QUESTIONS:
        kinds = [r["kind"] for r in rows if r["question"] == q]
        print(f"{q!r}: " + ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"tool-followup-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
