# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""What home says to one phone, inside the Noise channel (REMOTE_APP_PLAN §6; ANDROID_APP_V1_PLAN steps 2, 7, 8).

Plaintext is either a JSON envelope ``{"v": 1, "id", "type", "re", "body"}`` (starts with ``{``) or a blob chunk
``0x03 | 16-byte blob id | u64 offset | bytes``: home to phone, Jarvis's voice; phone to home, a hold-to-talk
recording (§11), in order, before the ``chat.audio`` that names it.

v1 wires ``auth.login``, ``auth.resume``, ``auth.logout``, ``chat.send`` and ``ping``. Nothing but ``auth.*`` and
``ping`` before login. ``chat.send`` is admin-only in v1 (plan §5: the agent's own tools are not yet limited per
role). A reply to ``chat.send`` is, in order:
  ``avatar.state`` thinking, ``chat.reply``, ``avatar.timeline`` (mouth keyframes and, if asked, the voice as an
  Ogg Opus blob), the blob's chunks, ``blob.end``.
``chat.audio {audio: {blob, mime, size, sha256}, voice}`` (admin only, like chat.send) is answered the same way with
``chat.heard {text}`` after ``avatar.state``; a recording nothing could be heard in gets ``error not_heard``.
``probe: true`` (the app's debug test hook) is only transcribed and read back: it never reaches the agent.
A resent ``id`` (the phone lost its connection) never runs again: the reply is sent again without the audio.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import struct
import time
import uuid
from collections import OrderedDict
from typing import Awaitable, Callable

log = logging.getLogger("homeai.remote.protocol")

VERSION = 1
MAX_TEXT = 4000
MAX_ID = 64
REPLAY_IDS = 500
BLOB = 3
BLOB_CHUNK = 48 * 1024
MAX_JSON = 60_000                # under the Noise plaintext cap, with room for the envelope
LOGINS_PER_SESSION = 3
WORDS_PER_S = 2.6                # Piper's pace, for a timeline without a voice
CHAT_ROLES = ("admin",)          # v1 (plan §5)
CAPABILITIES = {"admin": ["chat", "voice"], "member": [], "child": []}
PRE_AUTH = ("auth.login", "auth.resume", "ping")
MAX_AUDIO = 160 * 1024           # a phone recording: 30 s of 32 kbit/s AAC with room to spare
MAX_INBOUND = 2                  # recordings being received at once per session
AUDIO_MIMES = ("audio/aac",)


def envelope(type_: str, body: dict, re: str | None = None) -> bytes:
    return json.dumps({"v": VERSION, "id": uuid.uuid4().hex, "type": type_, "re": re, "body": body},
                      separators=(",", ":")).encode()


def error(code: str, re: str | None = None, message: str = "", retry: bool = False) -> bytes:
    return envelope("error", {"code": code, "message": message, "retry": retry}, re)


def parse(plain: bytes) -> dict | bytes:
    """The envelope, or an ``error`` envelope to send back."""
    try:
        msg = json.loads(plain)
    except (ValueError, UnicodeDecodeError):
        return error("invalid")
    if not isinstance(msg, dict):
        return error("invalid")
    mid = msg.get("id")
    re = mid if isinstance(mid, str) and 0 < len(mid) <= MAX_ID else None
    if msg.get("v") != VERSION:
        return error("upgrade_required", re)
    if re is None or not isinstance(msg.get("type"), str) or not isinstance(msg.get("body", {}), dict):
        return error("invalid", re)
    msg.setdefault("body", {})
    return msg


def blob_chunks(blob: bytes, data: bytes) -> list[bytes]:
    return [bytes([BLOB]) + blob + struct.pack(">Q", off) + data[off:off + BLOB_CHUNK]
            for off in range(0, len(data), BLOB_CHUNK)] or [bytes([BLOB]) + blob + struct.pack(">Q", 0)]


def loudness(pcm: bytes, rate: int) -> dict:
    """The 60 Hz loudness and low/high bands the desktop face uses (homeai/avatar/timeline.py)."""
    from ..avatar.timeline import LEVEL_HZ, band_envelopes, level_envelope
    level = level_envelope(pcm, rate)
    return {"level_hz": LEVEL_HZ, "level": level, "bands": band_envelopes(pcm, rate, level=level)}


def read_pace_ms(text: str) -> int:
    return int(len(text.split()) / WORDS_PER_S * 1000)


class Replays:
    """The last ``REPLAY_IDS`` request ids per device, with what was sent back (no audio)."""

    def __init__(self) -> None:
        self._by_device: dict[str, OrderedDict] = {}

    def get(self, device: str, mid: str):
        return self._by_device.get(device, {}).get(mid)

    def start(self, device: str, mid: str) -> None:
        seen = self._by_device.setdefault(device, OrderedDict())
        seen[mid] = []                 # in progress: a resend now gets nothing more
        while len(seen) > REPLAY_IDS:
            seen.popitem(last=False)

    def record(self, device: str, mid: str, sent: list[bytes]) -> None:
        seen = self._by_device.get(device)
        if seen is not None and mid in seen:
            seen[mid] = sent


Send = Callable[[bytes], Awaitable[None]]
HOME_DOWN = {"text": "I can't reach Jarvis right now.", "verdict": "home_error", "ok": False, "speech": None}


class Conversation:
    """One phone session after the handshake."""

    def __init__(self, accounts, ask: Callable, encode_audio: Callable[[bytes, int], bytes | None],
                 replays: Replays, send: Send, *, ask_audio: Callable | None = None,
                 decode_audio: Callable[[bytes], bytes | None] | None = None) -> None:
        self.accounts, self.ask, self.encode_audio = accounts, ask, encode_audio
        self.ask_audio, self.decode_audio = ask_audio, decode_audio
        self.inbound: OrderedDict[bytes, bytearray] = OrderedDict()
        self.replays, self.send = replays, send
        self.user: str | None = None
        self.name: str | None = None
        self.role: str | None = None
        self.device: str | None = None
        self.logins = 0
        self.closed = False

    async def handle(self, plain: bytes) -> None:
        if plain[:1] == bytes([BLOB]):
            await self.chunk(plain)
            return
        msg = parse(plain)
        if isinstance(msg, bytes):
            await self.send(msg)
            return
        kind, mid, body = msg["type"], msg["id"], msg["body"]
        if self.user is None and kind not in PRE_AUTH:
            await self.send(error("unauthenticated", mid))
            return
        handler = {"auth.login": self.login, "auth.resume": self.resume, "auth.logout": self.logout,
                   "chat.send": self.chat, "chat.audio": self.chat_audio, "ping": self.ping}.get(kind)
        if handler is None:
            await self.send(error("invalid", mid, "unknown type"))
            return
        await handler(mid, body)

    # -- auth ----------------------------------------------------------------------------------------------------
    async def _ok(self, mid: str, username: str, device: str, token: str | None) -> None:
        self.name, self.role = await asyncio.to_thread(self.accounts.person, username)
        self.user, self.device = username, device
        body = {"device_id": device, "user": username, "name": self.name, "role": self.role,
                "capabilities": CAPABILITIES.get(self.role, []), "server_time": int(time.time())}
        if token:
            body["token"] = token
        await self.send(envelope("auth.ok", body, mid))

    async def login(self, mid: str, body: dict) -> None:
        user, pw, dev = body.get("username"), body.get("password"), body.get("device_name", "phone")
        if not all(isinstance(x, str) for x in (user, pw, dev)) or len(pw) > 1024:
            await self.send(error("invalid", mid))
            return
        self.logins += 1
        if self.logins > LOGINS_PER_SESSION:
            self.closed = True
            await self.send(envelope("auth.fail", {"code": "rate_limited", "retry_after_s": 0}, mid))
            return
        r = await asyncio.to_thread(self.accounts.login, user, pw, dev)
        if not r.ok:
            await self.send(envelope("auth.fail", {"code": r.code, "retry_after_s": r.retry_after_s}, mid))
            return
        await self._ok(mid, r.username, r.device_id, r.token)

    async def resume(self, mid: str, body: dict) -> None:
        dev, token = body.get("device_id"), body.get("token")
        user = None
        if isinstance(dev, str) and isinstance(token, str) and len(dev) <= 64 and len(token) <= 128:
            user = await asyncio.to_thread(self.accounts.resume, dev, token)
        if user is None:
            await self.send(envelope("auth.fail", {"code": "bad_token", "retry_after_s": 0}, mid))
            return
        await self._ok(mid, user, dev, None)

    async def logout(self, mid: str, body: dict) -> None:
        await asyncio.to_thread(self.accounts.logout, self.device)
        self.user = self.device = self.role = None
        self.closed = True
        await self.send(envelope("auth.fail", {"code": "logged_out", "retry_after_s": 0}, mid))

    async def ping(self, mid: str, body: dict) -> None:
        await self.send(envelope("pong", {}, mid))

    # -- chat ----------------------------------------------------------------------------------------------------
    async def chat(self, mid: str, body: dict) -> None:
        text, voice = body.get("text"), body.get("voice") is True
        if self.role not in CHAT_ROLES:
            await self.send(error("forbidden", mid))
            return
        if not isinstance(text, str) or not text.strip():
            await self.send(error("invalid", mid))
            return
        if len(text) > MAX_TEXT:
            await self.send(error("too_large", mid))
            return
        if await self._replayed(mid):
            return
        self.replays.start(self.device, mid)
        await self.send(envelope("avatar.state", {"state": "thinking"}, mid))
        try:
            reply = await asyncio.to_thread(self.ask, text.strip(), self.name, speech=True)
        except Exception:  # noqa: BLE001 - Jarvis down or the socket gone
            log.exception("ask failed")
            reply = HOME_DOWN
        await self._answer(mid, reply, voice, [])

    async def _replayed(self, mid: str) -> bool:
        done = self.replays.get(self.device, mid)
        if done is None:
            return False
        for data in done:                           # [] while the first one is still running: say nothing
            await self.send(data)
        return True

    # -- hold-to-talk (§11) --------------------------------------------------------------------------------------
    async def chunk(self, plain: bytes) -> None:
        """A piece of a recording. Kept only for a logged-in person who may chat, in order, within MAX_AUDIO."""
        if self.user is None or self.role not in CHAT_ROLES or len(plain) < 25:
            await self.send(error("forbidden" if self.user is not None else "unauthenticated"))
            return
        blob, offset, data = plain[1:17], struct.unpack(">Q", plain[17:25])[0], plain[25:]
        buf = self.inbound.get(blob)
        if buf is None:
            while len(self.inbound) >= MAX_INBOUND:
                self.inbound.popitem(last=False)    # an abandoned recording makes room
            buf = self.inbound[blob] = bytearray()
        if offset != len(buf) or len(buf) + len(data) > MAX_AUDIO:
            del self.inbound[blob]
            await self.send(error("too_large" if offset == len(buf) else "invalid"))
            return
        buf += data

    async def chat_audio(self, mid: str, body: dict) -> None:
        meta, voice, probe = body.get("audio"), body.get("voice") is True, body.get("probe") is True
        if self.role not in CHAT_ROLES:
            await self.send(error("forbidden", mid))
            return
        if self.ask_audio is None or self.decode_audio is None:
            await self.send(error("unsupported", mid))
            return
        try:
            blob = bytes.fromhex(meta["blob"]) if isinstance(meta, dict) and isinstance(meta.get("blob"), str) else b""
        except ValueError:
            blob = b""
        data = self.inbound.pop(blob, None)
        if await self._replayed(mid):              # a resend after a drop: the chunks came again, the answer doesn't
            return
        if (len(blob) != 16 or data is None or meta.get("mime") not in AUDIO_MIMES or meta.get("size") != len(data)
                or meta.get("sha256") != hashlib.sha256(data).hexdigest()):
            await self.send(error("invalid", mid))
            return
        self.replays.start(self.device, mid)
        await self.send(envelope("avatar.state", {"state": "thinking"}, mid))
        pcm = await asyncio.to_thread(self.decode_audio, bytes(data))
        if not pcm:
            reply = {"text": "", "verdict": "not_heard", "ok": False, "speech": None, "heard": ""}
        else:
            try:
                reply = await asyncio.to_thread(self.ask_audio, pcm, self.name, speech=True, probe=probe)
            except Exception:  # noqa: BLE001 - Jarvis down or the socket gone
                log.exception("ask_audio failed")
                reply = HOME_DOWN
        if reply.get("verdict") == "not_heard":
            sent = error("not_heard", mid)
            await self.send(sent)
            self.replays.record(self.device, mid, [sent])
            return
        heard = envelope("chat.heard", {"text": reply.get("heard") or ""}, mid)
        await self.send(heard)
        await self._answer(mid, reply, voice, [heard])

    # -- the reply ------------------------------------------------------------------------------------------------
    async def _answer(self, mid: str, reply: dict, voice: bool, before: list[bytes]) -> None:
        """chat.reply, avatar.timeline and the voice blob; remembered (without audio) for a resend."""
        said = reply.get("text") or ""
        sent = [envelope("chat.reply", {"text": said, "done": True, "ok": bool(reply.get("ok")),
                                        "verdict": reply.get("verdict", "")}, mid)]
        speech = reply.get("speech")
        timeline = {"duration_ms": read_pace_ms(said), "visemes": [], "audio": None}
        audio = None
        if speech:
            pcm, rate = speech["pcm"], speech["sample_rate"]
            timeline["duration_ms"] = int(round(len(pcm) // 2 * 1000 / rate))
            timeline["visemes"] = speech.get("visemes") or []
            timeline.update(loudness(pcm, rate))          # the desktop's utterance fields: same mouth, same hair
            if voice:
                audio = await asyncio.to_thread(self.encode_audio, pcm, rate)
        if audio:
            blob = os.urandom(16)
            timeline["audio"] = {"blob": blob.hex(), "mime": "audio/ogg", "size": len(audio),
                                 "sha256": hashlib.sha256(audio).hexdigest()}
        line = envelope("avatar.timeline", timeline, mid)
        for drop in ("bands", "level", "visemes"):  # a very long reply: shed detail until it fits one frame
            if len(line) <= MAX_JSON:
                break
            timeline[drop] = {} if drop == "bands" else []
            line = envelope("avatar.timeline", timeline, mid)
        sent.append(line)
        for data in sent:
            await self.send(data)
        self.replays.record(self.device, mid, [*before, sent[0],
                                               envelope("avatar.timeline", {**timeline, "audio": None}, mid)])
        if audio:
            for chunk in blob_chunks(blob, audio):
                await self.send(chunk)
            await self.send(envelope("blob.end", {"blob": blob.hex()}, mid))
