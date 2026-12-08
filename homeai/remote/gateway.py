# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""``homeai-remote``: home's end of the phone link (ANDROID_APP_V1_PLAN step 2).

Dials **out** to the relay's ``/home`` and stays connected (reconnecting with backoff), so nothing at home is open to
the internet. For each phone session the relay announces, it runs the Noise NK responder and a ``Conversation``;
messages of one session are handled in order, sessions independently. Jarvis is reached only through the text socket
(``text_socket.ask``), the accounts through ``Accounts``.

Usage (normally the ``homeai-remote`` service):
  .venv/bin/python -m homeai.remote.gateway            # run
  .venv/bin/python -m homeai.remote.gateway relay-key  # the sha256 the relay needs (the key itself never printed)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess
import sys
from dataclasses import dataclass, field

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from . import keys
from .noise_channel import ChannelError, Responder
from .protocol import Conversation, Replays
from .relay import CLOSE, DATA, OPEN, frame, split

log = logging.getLogger("homeai.remote.gateway")

BACKOFF = (1, 2, 5, 10, 30)
SESSION_QUEUE = 16
MAX_SESSIONS = 32


def encode_opus(pcm: bytes, rate: int) -> bytes | None:
    """int16 mono PCM -> Ogg Opus at 24 kbit/s, by ffmpeg. None if that fails (the phone stays silent)."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(rate),
                              "-ac", "1", "-i", "-", "-c:a", "libopus", "-b:a", "24k", "-application", "voip",
                              "-f", "ogg", "-"], input=pcm, capture_output=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        log.exception("opus encoding failed")
        return None
    return out.stdout or None


MAX_RECORDING_S = 30


def decode_audio(data: bytes) -> bytes | None:
    """A phone recording (AAC) -> int16 mono PCM at the room's 16 kHz, at most MAX_RECORDING_S, by ffmpeg. None if
    it isn't audio. Nothing is written to disk."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "-", "-t", str(MAX_RECORDING_S),
                              "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], input=data, capture_output=True,
                             timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        log.info("a phone recording could not be decoded")
        return None
    return out.stdout or None


@dataclass
class PhoneSession:
    noise: Responder
    conv: Conversation | None = None
    inbox: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(SESSION_QUEUE))
    worker: asyncio.Task | None = None


class Gateway:
    def __init__(self, relay_url: str, relay_key: str, noise_private: bytes, accounts, ask,
                 encode_audio=encode_opus, ask_audio=None, decode_audio=decode_audio) -> None:
        self.relay_url = relay_url.rstrip("/") + "/home"
        self.relay_key = relay_key
        self.noise_private = noise_private
        self.accounts, self.ask, self.encode_audio = accounts, ask, encode_audio
        self.ask_audio, self.decode_audio = ask_audio, decode_audio
        self.replays = Replays()
        self.sessions: dict[bytes, PhoneSession] = {}
        self.ws = None
        self.connected = asyncio.Event()

    async def run(self, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        attempt = 0
        while not stop.is_set():
            try:
                async with connect(self.relay_url, additional_headers={"Authorization": f"Bearer {self.relay_key}"},
                                   max_size=1 << 17, ping_interval=30, ping_timeout=30) as ws:
                    attempt = 0
                    log.info("connected to the relay")
                    await self.serve(ws, stop)
            except InvalidStatus as exc:
                log.error("relay refused home: HTTP %s (is the relay key's sha256 on the relay?)",
                          exc.response.status_code)
            except (OSError, ConnectionClosed, asyncio.TimeoutError) as exc:
                log.warning("relay link down: %s", type(exc).__name__)
            finally:
                self.connected.clear()
                self.ws = None
                await self.drop_all()
            if stop.is_set():
                return
            delay = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            attempt += 1
            try:
                await asyncio.wait_for(stop.wait(), delay)
            except asyncio.TimeoutError:
                pass

    async def serve(self, ws, stop: asyncio.Event) -> None:
        self.ws = ws
        self.connected.set()
        stopper = asyncio.ensure_future(stop.wait())
        try:
            while True:
                getter = asyncio.ensure_future(ws.recv())
                done, _ = await asyncio.wait({getter, stopper}, return_when=asyncio.FIRST_COMPLETED)
                if stopper in done:
                    getter.cancel()
                    return
                parts = split(getter.result())
                if parts is not None:
                    await self.on_frame(*parts)
        finally:
            stopper.cancel()

    async def on_frame(self, kind: int, session: bytes, payload: bytes) -> None:
        if kind == OPEN:
            if len(self.sessions) >= MAX_SESSIONS:
                await self.raw(frame(CLOSE, session))
                return
            self.sessions[session] = PhoneSession(Responder(self.noise_private))
        elif kind == CLOSE:
            await self.drop(session, tell_relay=False)
        elif kind == DATA:
            s = self.sessions.get(session)
            if s is None:
                return
            try:
                if not s.noise.ready:
                    await self.raw(frame(DATA, session, s.noise.answer(payload)))
                    s.conv = Conversation(self.accounts, self.ask, self.encode_audio, self.replays,
                                          lambda data, _s=session: self.send(_s, data),
                                          ask_audio=self.ask_audio, decode_audio=self.decode_audio)
                    s.worker = asyncio.ensure_future(self.work(session, s))
                    return
                plain = s.noise.decrypt(payload)
            except ChannelError as exc:
                log.info("phone session closed: %s", exc)
                await self.drop(session)
                return
            try:
                s.inbox.put_nowait(plain)
            except asyncio.QueueFull:
                await self.drop(session)

    async def work(self, session: bytes, s: PhoneSession) -> None:
        while True:
            plain = await s.inbox.get()
            try:
                await s.conv.handle(plain)
            except Exception:  # noqa: BLE001 - one bad message must not end the gateway
                log.exception("phone message failed")
            if s.conv.closed or s.noise.expired():
                await self.drop(session)
                return

    async def send(self, session: bytes, plain: bytes) -> None:
        s = self.sessions.get(session)
        if s is None:
            return
        await self.raw(frame(DATA, session, s.noise.encrypt(plain)))

    async def raw(self, data: bytes) -> None:
        if self.ws is not None:
            try:
                await self.ws.send(data)
            except ConnectionClosed:
                pass

    async def drop(self, session: bytes, tell_relay: bool = True) -> None:
        s = self.sessions.pop(session, None)
        if s is None:
            return
        if s.worker is not None and s.worker is not asyncio.current_task():
            s.worker.cancel()
        if tell_relay:
            await self.raw(frame(CLOSE, session))

    async def drop_all(self) -> None:
        for session in list(self.sessions):
            await self.drop(session, tell_relay=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HomeAI phone gateway")
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "relay-key"))
    a = ap.parse_args(argv)
    if a.cmd == "relay-key":
        print(keys.relay_key_sha256())
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    import psycopg

    from ..config import Config
    from .accounts import Accounts
    from .text_socket import ask, ask_audio

    dsn = Config().memory.dsn
    gw = Gateway(keys.relay_url(), keys.relay_key(), keys.noise_private(), Accounts(lambda: psycopg.connect(dsn)),
                 ask, ask_audio=ask_audio)
    asyncio.run(gw.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
