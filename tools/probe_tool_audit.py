# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Is the live tool server auditing calls? Starts bin/homeai-mcp exactly as ZeroClaw does, makes one read-only
weather call, and checks a matching line reached the audit file (homeai/tool_audit.py).

Why: the audit exists so a reply can be checked against what the tools returned (2026-12-08); this proves the
real launcher, not just the unit tests, writes it. Only the weather tool is called: it reads a public forecast and
touches nothing in the house.

Usage: .venv/bin/python tools/probe_tool_audit.py [--location "Lilburn, Georgia"]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from homeai.tool_audit import audit_path, read  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--location", default="Lilburn, Georgia")
    a = ap.parse_args(argv)
    before = len(read())
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "weather", "arguments": {"location": a.location}}}]
    out = subprocess.run([str(REPO / "bin/homeai-mcp")], input="".join(json.dumps(m) + "\n" for m in msgs),
                         capture_output=True, text=True, timeout=60).stdout
    answer = json.loads(out.splitlines()[-1])["result"]["content"][0]["text"]
    new = read()[before:]
    print(f"tool said: {answer[:120]!r}")
    print(f"audit {audit_path()}: {len(new)} new line(s)")
    for c in new:
        print(f"  {c['ts']} {c['tool']} {c['arguments']} ok={c['ok']} {c['ms']} ms -> {c['result'][:80]!r}")
    good = len(new) == 1 and new[0]["tool"] == "weather" and new[0]["result"] == answer[:len(new[0]["result"])]
    print("OK" if good else "FAIL: the call was not audited as made")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
