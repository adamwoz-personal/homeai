# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Jarvis's typed-text door for the app gateway (ANDROID_APP_V1_PLAN step 1).

The gateway (``homeai-remote``) is its own process, so the network-facing code and the Noise key stay out of the voice
process. It reaches ``VoiceAssistant.handle_text`` through this unix socket:

- path ``$XDG_RUNTIME_DIR/homeai/text.sock``, mode 600, in the 700 directory the unit creates;
- only a peer with Jarvis's own uid is served (``SO_PEERCRED``);
- one request per connection, one JSON line each way, the request at most ``MAX_REQUEST`` bytes:
  ``{"text", "user", "channel", "speech"}`` -> ``{"text", "verdict", "ok", "speech"}``, where ``speech`` is
  ``{"sample_rate", "visemes", "pcm"}`` (pcm base64, int16 mono) or null;
- at most ``MAX_CLIENTS`` requests at once; more are answered ``busy``;
- hold-to-talk (ANDROID_APP_V1_PLAN §11): ``{"audio", "sample_rate", "user", "channel", "speech"}`` instead of
  ``text``, audio base64 int16 mono at ``AUDIO_RATE``, at most ``MAX_AUDIO_S``; the reply adds ``heard``. Only an
  audio request may be longer than ``MAX_REQUEST`` (up to ``MAX_AUDIO_REQUEST``).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import socket
import struct
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger("homeai.remote.text_socket")

MAX_REQUEST = 64 * 1024
AUDIO_RATE = 16_000
MAX_AUDIO_S = 30
MAX_AUDIO_BYTES = AUDIO_RATE * 2 * MAX_AUDIO_S
MAX_AUDIO_REQUEST = MAX_AUDIO_BYTES * 4 // 3 + 4096     # base64 plus the rest of the JSON
MAX_TEXT = 4000
MAX_CLIENTS = 4
READ_TIMEOUT_S = 5.0
CHANNELS = ("app",)


def default_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/homeai-{os.getuid()}"
    return Path(runtime) / "homeai" / "text.sock"


def peer_uid(conn: socket.socket) -> int | None:
    try:
        raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    except OSError:
        return None
    return struct.unpack("3i", raw)[1]


def read_line(conn: socket.socket, limit: int = MAX_REQUEST) -> bytes | None:
    """One newline-terminated line, or None if it is longer than ``limit`` or the peer stops early."""
    buf = bytearray()
    while True:
        chunk = conn.recv(8192)
        if not chunk:
            return None
        buf += chunk
        end = buf.find(b"\n")
        if end >= 0:
            return bytes(buf[:end]) if end <= limit else None
        if len(buf) > limit:
            return None


def parse_request(line: bytes) -> dict | str:
    """The request (``text`` or ``audio`` bytes), or an error code."""
    try:
        req = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return "invalid"
    if not isinstance(req, dict):
        return "invalid"
    user, channel = req.get("user"), req.get("channel", "app")
    if user is not None and (not isinstance(user, str) or not user or len(user) > 64):
        return "invalid"
    if channel not in CHANNELS:
        return "invalid"
    out = {"user": user, "channel": channel, "speech": req.get("speech") is True}
    if "audio" in req:
        if req.get("sample_rate") != AUDIO_RATE or not isinstance(req["audio"], str):
            return "invalid"
        try:
            pcm = base64.b64decode(req["audio"], validate=True)
        except ValueError:
            return "invalid"
        if not pcm or len(pcm) % 2:
            return "invalid"
        if len(pcm) > MAX_AUDIO_BYTES:
            return "too_large"
        return {**out, "audio": pcm, "probe": req.get("probe") is True}
    if len(line) > MAX_REQUEST:
        return "too_large"
    text = req.get("text")
    if not isinstance(text, str) or not text.strip():
        return "invalid"
    if len(text) > MAX_TEXT:
        return "too_large"
    return {**out, "text": text}


def encode_reply(reply) -> bytes:
    clip = getattr(reply, "speech", None)
    speech = None if clip is None else {"sample_rate": clip.sample_rate, "visemes": clip.visemes,
                                        "pcm": base64.b64encode(clip.pcm).decode()}
    return json.dumps({"text": reply.text, "verdict": reply.verdict, "ok": bool(reply.ok),
                       "speech": speech, "heard": getattr(reply, "heard", "") or ""}).encode() + b"\n"


def error_reply(code: str) -> bytes:
    return json.dumps({"text": "", "verdict": code, "ok": False, "speech": None}).encode() + b"\n"


class TextSocket:
    """Serves ``handle(text, user, channel, speech) -> TextReply`` (and ``handle_audio(pcm, ...)``) on a unix
    socket."""

    def __init__(self, handle: Callable, path: Path | None = None, uid: int | None = None,
                 handle_audio: Callable | None = None) -> None:
        self.handle = handle
        self.handle_audio = handle_audio
        self.path = path or default_path()
        self.uid = os.getuid() if uid is None else uid
        self._server: socket.socket | None = None
        self._slots = threading.BoundedSemaphore(MAX_CLIENTS)
        self._stop = threading.Event()

    def start(self) -> bool:
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self.path.exists():
                self.path.unlink()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old = os.umask(0o177)
            try:
                server.bind(str(self.path))
            finally:
                os.umask(old)
            server.listen(8)
            server.settimeout(0.5)
        except OSError as exc:
            log.error("text socket off: %s", exc)
            return False
        self._server = server
        threading.Thread(target=self._accept_loop, name="text-socket", daemon=True).start()
        log.info("text socket ready at %s", self.path)
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            if not self._slots.acquire(blocking=False):
                self._send(conn, error_reply("busy"))
                continue
            threading.Thread(target=self._serve, args=(conn,), name="text-client", daemon=True).start()

    @staticmethod
    def _send(conn: socket.socket, data: bytes) -> None:
        try:
            conn.sendall(data)
        except OSError:
            pass
        finally:
            conn.close()

    def _serve(self, conn: socket.socket) -> None:
        try:
            self._send(conn, self.answer(conn))
        finally:
            self._slots.release()

    def answer(self, conn: socket.socket) -> bytes:
        uid = peer_uid(conn)
        if uid != self.uid:
            log.warning("text socket: refused peer uid %s", uid)
            return error_reply("forbidden")
        conn.settimeout(READ_TIMEOUT_S)
        try:
            line = read_line(conn, MAX_AUDIO_REQUEST)
        except OSError:
            return error_reply("invalid")
        if line is None:
            return error_reply("too_large")
        req = parse_request(line)
        if isinstance(req, str):
            return error_reply(req)
        if "audio" in req and self.handle_audio is None:
            return error_reply("unsupported")
        try:
            if "audio" in req:
                reply = self.handle_audio(req["audio"], req["user"], req["channel"], speech=req["speech"],
                                          probe=req["probe"])
            else:
                reply = self.handle(req["text"], req["user"], req["channel"], speech=req["speech"])
        except Exception:  # noqa: BLE001 - the gateway gets an answer either way
            log.exception("text socket: turn failed")
            return error_reply("home_error")
        return encode_reply(reply)


def ask(text: str, user: str | None, *, speech: bool = False, path: Path | None = None,
        timeout_s: float = 200.0) -> dict:
    """Client side (the gateway): one request, one reply dict."""
    return _request({"text": text, "user": user, "channel": "app", "speech": speech}, path, timeout_s)


def ask_audio(pcm: bytes, user: str | None, *, speech: bool = False, probe: bool = False,
              path: Path | None = None, timeout_s: float = 200.0) -> dict:
    """Client side of hold-to-talk: int16 mono PCM at AUDIO_RATE; the reply also has ``heard``. ``probe``: Jarvis
    only transcribes and reads it back (never the agent)."""
    return _request({"audio": base64.b64encode(pcm).decode(), "sample_rate": AUDIO_RATE, "user": user,
                     "channel": "app", "speech": speech, "probe": probe}, path, timeout_s)


def _request(req: dict, path: Path | None, timeout_s: float) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(str(path or default_path()))
        s.sendall(json.dumps(req).encode() + b"\n")
        line = read_line(s, limit=64 * 1024 * 1024)
    if line is None:
        raise ConnectionError("no reply from Jarvis")
    reply = json.loads(line)
    if reply.get("speech"):
        reply["speech"]["pcm"] = base64.b64decode(reply["speech"]["pcm"])
    return reply
