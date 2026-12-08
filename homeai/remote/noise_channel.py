# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The end-to-end channel between the phone and home: ``Noise_NK_25519_ChaChaPoly_SHA256`` (REMOTE_APP_PLAN §5.3).

The phone knows home's static public key from the pairing QR, so a relay that answers in home's place fails the
handshake. Each relay frame is one Noise message (at most 65,535 bytes, so at most ``MAX_PLAIN`` of plaintext).
Instead of rekeying, a channel past ``MAX_BYTES`` or ``MAX_AGE_S`` is closed and the phone reconnects; v1 sessions are
short. Interop with the Kotlin side is proven by ``tools/noise_interop.py`` and its vectors.
"""
from __future__ import annotations

import time

from noise.connection import Keypair, NoiseConnection

PROTOCOL = b"Noise_NK_25519_ChaChaPoly_SHA256"
PROLOGUE = b"homeai-remote/1"
MAX_MESSAGE = 65535
MAX_PLAIN = MAX_MESSAGE - 16
MAX_BYTES = 1 << 30
MAX_AGE_S = 24 * 3600


class ChannelError(Exception):
    pass


class _Channel:
    def __init__(self, conn: NoiseConnection, clock=time.monotonic) -> None:
        self.conn = conn
        self.clock = clock
        self.started = clock()
        self.bytes = 0
        conn.set_prologue(PROLOGUE)
        conn.start_handshake()

    @property
    def ready(self) -> bool:
        return self.conn.handshake_finished

    def expired(self) -> bool:
        return self.bytes > MAX_BYTES or self.clock() - self.started > MAX_AGE_S

    def encrypt(self, plain: bytes) -> bytes:
        if not self.ready:
            raise ChannelError("handshake not finished")
        if len(plain) > MAX_PLAIN:
            raise ChannelError("message too large")
        self.bytes += len(plain)
        return bytes(self.conn.encrypt(plain))

    def decrypt(self, cipher: bytes) -> bytes:
        if not self.ready:
            raise ChannelError("handshake not finished")
        if len(cipher) > MAX_MESSAGE:
            raise ChannelError("message too large")
        try:
            plain = bytes(self.conn.decrypt(cipher))
        except Exception as exc:  # noqa: BLE001 - any failure is a tampered or out-of-order frame
            raise ChannelError(f"decrypt failed: {type(exc).__name__}") from None
        self.bytes += len(plain)
        return plain


class Responder(_Channel):
    """Home's side."""

    def __init__(self, static_private: bytes, clock=time.monotonic) -> None:
        conn = NoiseConnection.from_name(PROTOCOL)
        conn.set_as_responder()
        conn.set_keypair_from_private_bytes(Keypair.STATIC, static_private)
        super().__init__(conn, clock)

    def answer(self, first: bytes, payload: bytes = b"") -> bytes:
        """The phone's first message in, home's reply out; the channel is ready after this."""
        if self.ready:
            raise ChannelError("handshake already finished")
        try:
            self.conn.read_message(first)
            return bytes(self.conn.write_message(payload))
        except Exception as exc:  # noqa: BLE001
            raise ChannelError(f"handshake failed: {type(exc).__name__}") from None


class Initiator(_Channel):
    """The phone's side (the app does this in Kotlin; the Python one is for tests and probes)."""

    def __init__(self, home_public: bytes, clock=time.monotonic) -> None:
        conn = NoiseConnection.from_name(PROTOCOL)
        conn.set_as_initiator()
        conn.set_keypair_from_public_bytes(Keypair.REMOTE_STATIC, home_public)
        super().__init__(conn, clock)

    def hello(self, payload: bytes = b"") -> bytes:
        return bytes(self.conn.write_message(payload))

    def finish(self, reply: bytes) -> bytes:
        try:
            return bytes(self.conn.read_message(reply))
        except Exception as exc:  # noqa: BLE001
            raise ChannelError(f"handshake failed: {type(exc).__name__}") from None
