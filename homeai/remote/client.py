# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""A phone, in Python: the reference client for tests and probes (the Android app does the same in Kotlin).

Connects to ``<relay>/app``, runs the Noise NK handshake against home's public key, then sends envelopes and
collects what comes back, reassembling blobs.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import uuid

from websockets.asyncio.client import connect

from .noise_channel import Initiator
from .protocol import BLOB, VERSION


class Phone:
    def __init__(self, relay: str, home_public: bytes) -> None:
        self.url = relay.rstrip("/") + "/app"
        self.home_public = home_public
        self.ws = None
        self.noise: Initiator | None = None
        self.blobs: dict[str, bytearray] = {}

    async def __aenter__(self) -> "Phone":
        self.ws = await connect(self.url, max_size=1 << 17)
        self.noise = Initiator(self.home_public)
        await self.ws.send(self.noise.hello())
        self.noise.finish(await self.ws.recv())
        return self

    async def __aexit__(self, *exc) -> None:
        await self.ws.close()

    async def send(self, type_: str, body: dict, mid: str | None = None) -> str:
        mid = mid or uuid.uuid4().hex
        plain = json.dumps({"v": VERSION, "id": mid, "type": type_, "re": None, "body": body}).encode()
        await self.ws.send(self.noise.encrypt(plain))
        return mid

    async def send_raw(self, plain: bytes) -> None:
        await self.ws.send(self.noise.encrypt(plain))

    async def recv(self, timeout: float = 10.0) -> dict:
        """The next envelope; blob chunks on the way are stored in ``blobs``."""
        while True:
            plain = self.noise.decrypt(await asyncio.wait_for(self.ws.recv(), timeout))
            if plain[:1] == bytes([BLOB]):
                blob, off = plain[1:17].hex(), struct.unpack(">Q", plain[17:25])[0]
                buf = self.blobs.setdefault(blob, bytearray())
                if off != len(buf):
                    raise AssertionError(f"blob chunk out of order: {off} after {len(buf)}")
                buf += plain[25:]
                continue
            return json.loads(plain)

    async def until(self, type_: str, timeout: float = 10.0) -> list[dict]:
        """Everything up to and including the first ``type_``."""
        got = []
        while True:
            msg = await self.recv(timeout)
            got.append(msg)
            if msg["type"] == type_:
                return got

    def blob(self, meta: dict) -> bytes:
        data = bytes(self.blobs.get(meta["blob"], b""))
        if len(data) != meta["size"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise AssertionError("blob incomplete or corrupt")
        return data
