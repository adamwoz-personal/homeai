# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The relay: pairs phone sockets with home's one outbound socket and moves sealed frames (REMOTE_APP_PLAN §5.2,
ANDROID_APP_V1_PLAN step 3).

Runs on the EC2 web host behind nginx (``jarvis.wosotowsky.org``). Standalone on purpose: it needs only the standard
library and ``websockets``, so it is copied there as one file. It never sees a password, token or message: everything
it carries is Noise ciphertext made on the phone or at home.

- ``/home``: one connection, ``Authorization: Bearer <key>``, checked against the key's sha256 in a file. A second
  connection replaces the first, and every phone session is closed with it.
- ``/app``: any client. Gets a random 16-byte session id that the phone never sees. No home: closed ``home_offline``.
- Frames to and from home: ``u8 kind | 16-byte session | payload``; kinds 1 open, 2 data, 3 close. A phone's frames are
  bare payloads, binary only, at most ``MAX_FRAME`` bytes.
- Limits: ``MAX_APPS`` sessions, ``MAX_PER_IP`` per address, ``RATE`` frames a second from a phone (burst ``BURST``),
  ``IDLE_S`` without a frame, a bounded queue per phone (a slow phone is closed, never stalls the rest).
- Writes nothing but counters and errors to the log.

Usage:
  python relay.py --listen 127.0.0.1:8765 --key-sha256-file /etc/homeai-relay/home_key.sha256 --trust-proxy
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import logging
import os
import time
from collections import Counter
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

log = logging.getLogger("homeai.relay")

OPEN, DATA, CLOSE = 1, 2, 3
SESSION = 16
MAX_FRAME = 65536
MAX_APPS = 32
MAX_PER_IP = 4
RATE = 30.0
BURST = 60.0
IDLE_S = 120.0
QUEUE = 64
PING_S = 30.0
CLOSE_S = 2.0              # a closed phone that stopped reading is not waited for long

HOME_OFFLINE = (4001, "home_offline")
REPLACED = (4002, "replaced")
TOO_MANY = (4003, "too_many")
SLOW = (4008, "slow")
TOO_FAST = (4009, "rate_limited")
BAD_FRAME = (1003, "binary only")
TOO_BIG = (1009, "too_large")
IDLE = (4010, "idle")
HOME_CLOSED = (4011, "closed_by_home")


def frame(kind: int, session: bytes, payload: bytes = b"") -> bytes:
    return bytes([kind]) + session + payload


def split(data: bytes) -> tuple[int, bytes, bytes] | None:
    if not isinstance(data, (bytes, bytearray)) or len(data) < 1 + SESSION:
        return None
    return data[0], bytes(data[1:1 + SESSION]), bytes(data[1 + SESSION:])


def key_ok(header: str | None, key_sha256: bytes) -> bool:
    if not header or not header.startswith("Bearer "):
        return False
    given = hashlib.sha256(header[len("Bearer "):].strip().encode()).digest()
    return hmac.compare_digest(given, key_sha256)


class Bucket:
    def __init__(self, rate: float, burst: float, clock=time.monotonic) -> None:
        self.rate, self.burst, self.clock = rate, burst, clock
        self.tokens, self.at = burst, clock()

    def take(self) -> bool:
        now = self.clock()
        self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
        self.at = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class AppLink:
    def __init__(self, ws, session: bytes, ip: str) -> None:
        self.ws, self.session, self.ip = ws, session, ip
        self.out: asyncio.Queue = asyncio.Queue(QUEUE)
        self.sender: asyncio.Task | None = None

    async def pump(self) -> None:
        while True:
            data = await self.out.get()
            if data is None:
                return
            if isinstance(data, tuple):                # home closed it: after what home sent before
                await self.ws.close(*data)
                return
            await self.ws.send(data)


class Relay:
    def __init__(self, key_sha256: bytes, trust_proxy: bool = False) -> None:
        self.key_sha256 = key_sha256
        self.trust_proxy = trust_proxy
        self.home = None
        self.apps: dict[bytes, AppLink] = {}
        self.per_ip: Counter = Counter()
        self.counts: Counter = Counter()

    # -- plumbing ------------------------------------------------------------------------------------------------
    def ip_of(self, ws) -> str:
        if self.trust_proxy:
            real = ws.request.headers.get("X-Real-IP")
            if real:
                return real.strip()
        peer = ws.remote_address
        return peer[0] if peer else "?"

    def check_request(self, connection, request):
        """Refuse before the upgrade: wrong path, or /home without the key."""
        if request.path == "/home":
            if not key_ok(request.headers.get("Authorization"), self.key_sha256):
                self.counts["home_refused"] += 1
                return connection.respond(HTTPStatus.UNAUTHORIZED, "no\n")
            return None
        if request.path == "/app":
            return None
        return connection.respond(HTTPStatus.NOT_FOUND, "no\n")

    async def handler(self, ws) -> None:
        if ws.request.path == "/home":
            await self.serve_home(ws)
        else:
            await self.serve_app(ws)

    def forget(self, link: AppLink) -> None:
        if self.apps.get(link.session) is link:
            del self.apps[link.session]
            self.per_ip[link.ip] -= 1
            if self.per_ip[link.ip] <= 0:
                del self.per_ip[link.ip]

    async def close_app(self, link: AppLink, why: tuple[int, str]) -> None:
        self.forget(link)
        try:
            link.out.put_nowait(None)
        except asyncio.QueueFull:
            pass
        await link.ws.close(*why)

    async def to_home(self, data: bytes) -> None:
        home = self.home
        if home is not None:
            try:
                await home.send(data)
            except ConnectionClosed:
                pass

    # -- home ----------------------------------------------------------------------------------------------------
    async def serve_home(self, ws) -> None:
        old, self.home = self.home, ws
        if old is not None:
            await old.close(*REPLACED)
        for link in list(self.apps.values()):
            await self.close_app(link, HOME_OFFLINE)
        self.counts["home_connects"] += 1
        log.info("home connected")
        try:
            async for data in ws:
                parts = split(data)
                if parts is None:
                    continue
                kind, session, payload = parts
                link = self.apps.get(session)
                if link is None:
                    continue
                if kind == DATA:
                    try:
                        link.out.put_nowait(payload)
                        self.counts["to_app"] += 1
                    except asyncio.QueueFull:
                        await self.close_app(link, SLOW)
                elif kind == CLOSE:
                    self.forget(link)
                    try:
                        link.out.put_nowait(HOME_CLOSED)
                    except asyncio.QueueFull:
                        await self.close_app(link, HOME_CLOSED)
        except ConnectionClosed:
            pass
        finally:
            if self.home is ws:
                self.home = None
                log.info("home disconnected")
                for link in list(self.apps.values()):
                    await self.close_app(link, HOME_OFFLINE)

    # -- a phone -------------------------------------------------------------------------------------------------
    async def serve_app(self, ws) -> None:
        if self.home is None:
            self.counts["app_home_offline"] += 1
            await ws.close(*HOME_OFFLINE)
            return
        ip = self.ip_of(ws)
        if len(self.apps) >= MAX_APPS or self.per_ip[ip] >= MAX_PER_IP:
            self.counts["app_too_many"] += 1
            await ws.close(*TOO_MANY)
            return
        session = os.urandom(SESSION)
        link = AppLink(ws, session, ip)
        self.apps[session] = link
        self.per_ip[ip] += 1
        self.counts["app_sessions"] += 1
        link.sender = asyncio.create_task(link.pump())
        await self.to_home(frame(OPEN, session))
        bucket = Bucket(RATE, BURST)
        why = None
        try:
            while self.apps.get(session) is link:
                try:
                    data = await asyncio.wait_for(ws.recv(), IDLE_S)
                except asyncio.TimeoutError:
                    why = IDLE
                    break
                if not isinstance(data, (bytes, bytearray)):
                    why = BAD_FRAME
                    break
                if len(data) > MAX_FRAME:
                    why = TOO_BIG
                    break
                if not bucket.take():
                    why = TOO_FAST
                    break
                self.counts["to_home"] += 1
                await self.to_home(frame(DATA, session, bytes(data)))
        except ConnectionClosed:
            pass
        finally:
            if self.apps.get(session) is link:
                await self.to_home(frame(CLOSE, session))
                await self.close_app(link, why or (1000, ""))
            if link.sender is not None:
                link.sender.cancel()

    async def report(self, every_s: float = 600.0) -> None:
        while True:
            await asyncio.sleep(every_s)
            log.info("counts %s; home %s; phones %d", dict(self.counts), "up" if self.home else "down",
                     len(self.apps))


async def run(listen: str, key_sha256: bytes, trust_proxy: bool, ready: asyncio.Event | None = None) -> None:
    host, port = listen.rsplit(":", 1)
    relay = Relay(key_sha256, trust_proxy)
    async with serve(relay.handler, host, int(port), process_request=relay.check_request,
                     max_size=MAX_FRAME + 1 + SESSION, ping_interval=PING_S, ping_timeout=PING_S,
                     server_header=None, close_timeout=CLOSE_S):
        asyncio.ensure_future(relay.report())
        if ready is not None:
            ready.set()
        await asyncio.Future()


def read_key_sha256(path: str) -> bytes:
    with open(path) as f:
        value = bytes.fromhex(f.read().strip())
    if len(value) != 32:
        raise SystemExit("key sha256 file must hold 64 hex characters")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HomeAI relay")
    ap.add_argument("--listen", default="127.0.0.1:8765")
    ap.add_argument("--key-sha256-file", required=True)
    ap.add_argument("--trust-proxy", action="store_true", help="take the phone's address from X-Real-IP (nginx)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run(a.listen, read_key_sha256(a.key_sha256_file), a.trust_proxy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
