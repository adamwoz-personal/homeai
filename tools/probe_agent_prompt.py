#!/usr/bin/env python3
# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Show exactly what ZeroClaw sends to the model for one question.

Why this exists
---------------
SOUL.md is only part of the prompt. ZeroClaw wraps it in its own system text,
adds AGENTS.md, a tool list and conversation scaffolding. When the agent
misbehaves through ZeroClaw but not when the model is called directly (hedging
was measured at 12/36 through ZeroClaw against 1/33 direct), the only way to
know why is to read the actual request.

How it works, without touching the live voice agent
---------------------------------------------------
1. Copies ``config.toml`` and the agent's workspace into a temp directory.
2. Rewrites the model endpoint in that copy to point at a local recording
   proxy, which forwards to the real endpoint.
3. Runs ``zeroclaw agent --config-dir <temp>`` once and prints the captured
   system prompt, tool names and message roles.

The live ``~/.zeroclaw`` is never modified.

Never touches the house
-----------------------
The temp agent still has the real MCP tools, so any tool call in the model's
reply runs for real (2026-11-04: probing "say hello" played jazz on the
kitchen Echo). By default the proxy therefore never contacts the model; it
answers with a canned text reply. ``--real-reply`` forwards to the model but
strips every tool call (native ``tool_calls`` and text that names a tool)
before ZeroClaw sees it, so only the words come back.

Usage
-----
    probe_agent_prompt.py "What do you think about free will?"
    probe_agent_prompt.py --real-reply "What do you think about free will?"
    probe_agent_prompt.py --real-reply --allow-weather --save /tmp/w.json "What's the weather tomorrow?"
    probe_agent_prompt.py --agent local --full --save /tmp/prompt.json "hi"
"""

from __future__ import annotations

import argparse
import http.server
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

ZC_HOME = Path.home() / ".zeroclaw"
CANNED = "[probe: model not called]"
SUPPRESSED = "[probe: tool call suppressed]"


def _tool_names(request: dict) -> list[str]:
    return [t.get("function", {}).get("name") or "" for t in request.get("tools") or []]


def _completion(content: str, model: str) -> dict:
    return {"id": "probe", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}]}


# Tools that only read public data and touch nothing in the house: --allow-weather may let these run, so the
# model's NEXT reply (after it sees the tool's answer) can be captured. 2026-12-09: "weather tomorrow" failed at
# exactly that step. Nothing else is ever allowed: rule 6, after a probe played jazz on the kitchen Echo.
READ_ONLY_TOOLS = ("homeai__weather",)


def only_read_only_calls(response: dict, tool_names: list[str]) -> bool:
    """True when the reply calls tools, every native call is in READ_ONLY_TOOLS, and no text names another
    offered tool (ZeroClaw also runs tool calls written as text)."""
    others = [n for n in tool_names if n and n not in READ_ONLY_TOOLS]
    calls = 0
    for choice in response.get("choices") or []:
        msg = choice.get("message") or {}
        for call in msg.get("tool_calls") or []:
            if (call.get("function") or {}).get("name") not in READ_ONLY_TOOLS:
                return False
            calls += 1
        content = msg.get("content") or ""
        if any(n in content for n in others):
            return False
    return calls > 0


def strip_tool_calls(response: dict, tool_names: list[str]) -> tuple[dict, int]:
    """Remove every tool call from an OpenAI chat completion.

    Drops native ``tool_calls`` and replaces any content that names one of
    the offered tools, since ZeroClaw also parses tool calls out of text.
    Returns the cleaned response and how many choices were changed.
    """
    removed = 0
    for choice in response.get("choices") or []:
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        named = any(n and n in content for n in tool_names)
        if msg.pop("tool_calls", None) or named:
            removed += 1
            msg["content"] = SUPPRESSED if named or not content.strip() else content
            choice["finish_reason"] = "stop"
    return response, removed


def to_sse(response: dict) -> bytes:
    """Re-emit a complete chat completion as a one-chunk stream."""
    msg = response["choices"][0]["message"]
    chunk = {"id": response.get("id", "probe"), "object": "chat.completion.chunk",
             "model": response.get("model", ""),
             "choices": [{"index": 0, "finish_reason": "stop",
                          "delta": {"role": "assistant", "content": msg.get("content") or ""}}]}
    if msg.get("tool_calls"):                         # only ever READ_ONLY_TOOLS (--allow-weather)
        chunk["choices"][0]["finish_reason"] = "tool_calls"
        chunk["choices"][0]["delta"]["tool_calls"] = [{"index": i, **call} for i, call in enumerate(msg["tool_calls"])]
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


class _Recorder(http.server.BaseHTTPRequestHandler):
    upstream = ""
    real_reply = False
    allow_weather = False
    captured: list[dict] = []
    suppressed = 0
    raw_replies: list[dict] = []        # the model's replies before stripping (--real-reply): what it tried to call

    def log_message(self, *args):  # silence default stderr logging
        pass

    def _send(self, status: int, data: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _reply_safely(self, request: dict):
        """Answer a chat request without letting any tool call through."""
        stream = bool(request.get("stream"))
        if not self.real_reply:
            response = _completion(CANNED, request.get("model", ""))
        else:
            body = json.dumps({**request, "stream": False}).encode()
            req = urllib.request.Request(
                self.upstream + self.path, data=body, method="POST",
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    response = json.loads(resp.read())
            except (OSError, ValueError) as exc:
                response = _completion(f"[probe: model error {exc}]", request.get("model", ""))
            _Recorder.raw_replies.append(json.loads(json.dumps(response)))   # a copy: the strip edits in place
            if not (self.allow_weather and only_read_only_calls(response, _tool_names(request))):
                response, n = strip_tool_calls(response, _tool_names(request))
                _Recorder.suppressed += n
        if stream:
            self._send(200, to_sse(response), "text/event-stream")
        else:
            self._send(200, json.dumps(response).encode(), "application/json")

    def _forward(self, body: bytes | None):
        req = urllib.request.Request(
            self.upstream + self.path,
            data=body,
            method=self.command,
            headers={k: v for k, v in self.headers.items() if k.lower() != "host"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = resp.read()
                status, headers = resp.status, resp.headers
        except urllib.error.HTTPError as exc:
            data, status, headers = exc.read(), exc.code, exc.headers
        self.send_response(status)
        for key, value in headers.items():
            if key.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            request = json.loads(body)
        except ValueError:
            self.captured.append({"path": self.path, "raw": body.decode(errors="replace")})
            self._send(400, b'{"error":"probe: not JSON"}', "application/json")
            return
        self.captured.append({"path": self.path, "body": request})
        if isinstance(request, dict) and "messages" in request:
            self._reply_safely(request)
        else:
            self._send(404, b'{"error":"probe: only chat requests are answered"}',
                       "application/json")

    def do_GET(self):
        self._forward(None)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def set_toml_key(config: str, section: str, assignment: str) -> str:
    """Set ``key = value`` inside ``[section]``, replacing an existing key.

    Text-level on purpose: no TOML writer is installed, and round-tripping
    through a parser would drop the config's explanatory comments.
    """
    key = assignment.split("=", 1)[0].strip()
    lines = config.splitlines()
    header = f"[{section}]"
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == header)
    except StopIteration:
        raise ValueError(f"section {header} not found") from None
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].lstrip().startswith("[")), len(lines))
    for i in range(start + 1, end):
        if lines[i].split("=", 1)[0].strip() == key:
            lines[i] = assignment
            break
    else:
        lines.insert(start + 1, assignment)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("message")
    ap.add_argument("--agent", default="local")
    ap.add_argument("--upstream", default="http://127.0.0.1:11434",
                    help="real model server; its URL is rewritten in the temp config")
    ap.add_argument("--real-reply", action="store_true",
                    help="call the model for a real reply (tool calls are stripped, "
                         "never executed); default answers with a canned reply")
    ap.add_argument("--allow-weather", action="store_true",
                    help="with --real-reply: let a reply through when its only tool calls are the read-only "
                         "weather tool, to capture what the model says after the tool answers")
    ap.add_argument("--full", action="store_true", help="print the full system prompt")
    ap.add_argument("--save", help="write captured requests as JSON")
    ap.add_argument("--with-memory", action="store_true",
                    help="link the live data/ directory so ZeroClaw's own memory "
                         "recall is included (the run may write a memory row)")
    ap.add_argument("--set", nargs=2, action="append", default=[],
                    metavar=("SECTION", "KEY=VALUE"),
                    help="override a key in the TEMP config only, e.g. "
                         "--set risk_profiles.voice 'allowed_tools = [\"calculator\"]'")
    args = ap.parse_args(argv)

    port = _free_port()
    proxy = f"http://127.0.0.1:{port}"
    _Recorder.upstream = args.upstream.rstrip("/")
    _Recorder.real_reply = args.real_reply
    _Recorder.allow_weather = args.allow_weather and args.real_reply
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory(prefix="zc-probe-") as tmp:
        tmpdir = Path(tmp)
        config = (ZC_HOME / "config.toml").read_text(encoding="utf-8")
        if args.upstream.rstrip("/") not in config:
            print(f"error: {args.upstream} not found in config.toml", file=sys.stderr)
            return 2
        config = config.replace(args.upstream.rstrip("/"), proxy)
        for section, assignment in args.set:
            config = set_toml_key(config, section, assignment)
        # Encrypted values (gateway pairing tokens) need .secret_key, which
        # ZeroClaw refuses to read through a symlink. The voice agent needs no
        # secrets, so drop them rather than copying the key anywhere.
        stripped = [ln for ln in config.splitlines() if "enc2:" not in ln]
        (tmpdir / "config.toml").write_text("\n".join(stripped) + "\n", encoding="utf-8")
        src = ZC_HOME / "agents" / args.agent
        if src.exists():
            shutil.copytree(src, tmpdir / "agents" / args.agent, symlinks=True,
                            ignore=shutil.ignore_patterns("*.sqlite*", "*.db", "state"))
        if args.with_memory and (ZC_HOME / "data").exists():
            (tmpdir / "data").symlink_to(ZC_HOME / "data")
        for name in ("shared", "voice-scratch"):
            if (ZC_HOME / name).exists():
                (tmpdir / name).symlink_to(ZC_HOME / name)

        proc = subprocess.run(
            ["zeroclaw", "agent", "--config-dir", str(tmpdir), "-a", args.agent,
             "--message", args.message],
            capture_output=True, text=True, timeout=600,
        )
    server.shutdown()

    reqs = [c for c in _Recorder.captured if "body" in c and "messages" in c["body"]]
    print(f"zeroclaw exit {proc.returncode}; {len(reqs)} model request(s) captured")
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
    if not reqs:
        return 1

    first = reqs[0]["body"]
    msgs = first.get("messages", [])
    system = "\n\n".join(m.get("content") or "" for m in msgs if m.get("role") == "system")
    tools = [t.get("function", {}).get("name") for t in first.get("tools", []) or []]
    print(f"model {first.get('model')}  temperature {first.get('temperature')}")
    print(f"roles {[m.get('role') for m in msgs]}")
    print(f"system prompt {len(system)} chars, ~{len(system.split())} words")
    print(f"tools ({len(tools)}): {', '.join(t for t in tools if t)}")
    print("\n--- system prompt" + ("" if args.full else " (first 3000 chars; --full for all)") + " ---")
    print(system if args.full else system[:3000])
    if _Recorder.suppressed or _Recorder.allow_weather:
        print(f"tool calls suppressed: {_Recorder.suppressed} (none were executed)")
        for r in _Recorder.raw_replies:
            msg = ((r.get("choices") or [{}])[0].get("message") or {})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                print(f"  wanted: {fn.get('name')}({fn.get('arguments')})")
            if not msg.get("tool_calls") and msg.get("content"):
                print(f"  text: {msg['content'][:300]!r}")
    print("\n--- reply ---")
    print(proc.stdout.strip()[-1500:])

    if args.save:
        Path(args.save).write_text(json.dumps(_Recorder.captured, indent=2), encoding="utf-8")
        if _Recorder.raw_replies:
            Path(args.save).with_suffix(".replies.json").write_text(json.dumps(_Recorder.raw_replies, indent=2),
                                                                    encoding="utf-8")
        print(f"\nsaved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
