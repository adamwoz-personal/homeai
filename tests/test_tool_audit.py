# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Tool-call audit (homeai/tool_audit.py): every call to our MCP tools is logged, privately, and never breaks one.

2026-12-08: a weather reply didn't match the tool's numbers and nothing recorded what the tool had returned.
"""
from __future__ import annotations

import json
import os

from homeai import mcp_server, tool_audit
from homeai.tool_audit import group, read, record


def call(name, arguments, i=1):
    return mcp_server.handle_message({"jsonrpc": "2.0", "id": i, "method": "tools/call",
                                      "params": {"name": name, "arguments": arguments}})


def test_a_tool_call_is_recorded_with_what_it_returned(monkeypatch):
    monkeypatch.setitem(mcp_server.HANDLERS, "weather", lambda args: "It's 56 degrees in Sautee, Georgia.")
    reply = call("weather", {"location": "Sautee Nacoochee"})
    assert reply["result"]["isError"] is False
    [line] = read()
    assert line["tool"] == "weather" and line["ok"] is True
    assert json.loads(line["arguments"]) == {"location": "Sautee Nacoochee"}
    assert line["result"] == "It's 56 degrees in Sautee, Georgia."
    assert line["ms"] >= 0 and line["ts"]


def test_failures_are_recorded_as_failures(monkeypatch):
    from homeai.weather import WeatherError

    def boom(args):
        raise WeatherError("unknown location: Nowhere")
    monkeypatch.setitem(mcp_server.HANDLERS, "weather", boom)
    call("weather", {"location": "Nowhere"})
    call("no_such_tool", {}, i=2)
    first, second = read()
    assert (first["ok"], first["result"]) == (False, "unknown location: Nowhere")
    assert (second["ok"], second["tool"]) == (False, "no_such_tool")


def test_an_audit_failure_never_breaks_the_tool(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("HOMEAI_TOOL_AUDIT", str(blocker / "cannot" / "tool-calls.jsonl"))   # parent is a file
    monkeypatch.setitem(mcp_server.HANDLERS, "weather", lambda args: "fine")
    reply = call("weather", {})
    assert reply["result"] == {"content": [{"type": "text", "text": "fine"}], "isError": False}
    assert record("weather", {}, True, 1, "x") is False


def test_the_file_is_private(tmp_path):
    path = tmp_path / "state" / "tool-calls.jsonl"
    assert record("weather", {}, True, 1, "x", path=path)
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o775)
    os.chmod(shared, 0o775)
    assert record("weather", {}, True, 1, "x", path=shared / "tool-calls.jsonl")
    assert oct(shared.stat().st_mode & 0o777) == "0o775"                  # an existing folder is not changed


def test_long_results_and_arguments_are_cut(tmp_path):
    path = tmp_path / "a.jsonl"
    record("research", {"query": "q" * 5000}, True, 1, "r" * 5000, path=path)
    [line] = read(path)
    assert len(line["result"]) == tool_audit.RESULT_CHARS + 1 and line["result"].endswith("…")
    assert len(line["arguments"]) == tool_audit.ARGS_CHARS + 1


def test_the_file_rotates_and_both_halves_are_read(tmp_path, monkeypatch):
    path = tmp_path / "a.jsonl"
    monkeypatch.setattr(tool_audit, "MAX_BYTES", 300)
    for i in range(6):
        record("t", {"i": i}, True, 1, "x" * 50, path=path)
    assert path.with_name("a.jsonl.1").exists()
    assert path.stat().st_size < 600
    seen = [json.loads(c["arguments"])["i"] for c in read(path)]
    older = path.with_name("a.jsonl.1").read_text().splitlines()
    assert older and seen[: len(older)] == [json.loads(json.loads(l)["arguments"])["i"] for l in older]
    assert seen == sorted(seen) and seen[-1] == 5                       # older file first, then the current one


def test_calls_are_grouped_under_the_turn_they_were_made_for():
    turns = [{"ts": "2026-12-08T20:50:00.000+00:00", "heard": "a"},
             {"ts": "2026-12-08T15:57:22.000-05:00", "heard": "b"}]                       # = 20:57:22 UTC
    calls = [{"ts": "2026-12-08T20:49:59.000+00:00", "tool": "before a"},
             {"ts": "2026-12-08T20:50:00.000+00:00", "tool": "end of a"},
             {"ts": "2026-12-08T20:57:20.000+00:00", "tool": "during b"},
             {"ts": "2026-12-08T20:58:00.000+00:00", "tool": "after b"}]
    [(a, for_a), (b, for_b)] = group(turns, calls)
    assert [c["tool"] for c in for_a] == ["before a", "end of a"]
    assert [c["tool"] for c in for_b] == ["during b"]


def test_the_default_file_is_where_the_service_sandbox_may_write(monkeypatch, tmp_path):
    """deploy/systemd/homeai.system.service.in lets Jarvis write ~/.local/share/homeai, not ~/.local/state."""
    from pathlib import Path
    from homeai.tool_audit import audit_path
    monkeypatch.delenv("HOMEAI_TOOL_AUDIT", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert audit_path() == Path.home() / ".local/share/homeai/tool-calls.jsonl"
    unit = (Path(__file__).resolve().parents[1] / "deploy/systemd/homeai.system.service.in").read_text()
    assert ".local/share/homeai" in unit
