# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Phone -> relay -> gateway -> Jarvis, all on this box (ANDROID_APP_V1_PLAN steps 2-3, 7-8).

A Python phone (homeai/remote/client.py) talks through a real relay (homeai/remote/relay.py) to a real gateway
(homeai/remote/gateway.py). Accounts and Jarvis are fakes; the Noise, framing and protocol are the real thing.
Security cases from REMOTE_APP_PLAN §10: relay tampering, replay, wrong key, expired or revoked token, oversized
frames, messages before login; plus: the relay never sees plaintext.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

from homeai.remote import keys, protocol, relay as R
from homeai.remote.client import Phone
from homeai.remote.gateway import Gateway
from homeai.remote.noise_channel import ChannelError

PW = "correct horse battery"
RELAY_KEY = "k" * 64
HOME_PRIV = hashlib.sha256(b"test home key").digest()
HOME_PUB = keys.noise_public(HOME_PRIV)


class FakeAccounts:
    def __init__(self):
        self.tokens = {}
        self.roles = {"adam": ("Adam", "admin"), "ani": ("Ani", "child")}

    def login(self, user, pw, dev):
        user = user.strip().lower()
        if user in self.roles and pw == PW:
            dev_id, tok = os.urandom(16).hex(), os.urandom(32).hex()
            self.tokens[dev_id] = (tok, user)
            return SimpleNamespace(ok=True, code="ok", retry_after_s=0, username=user, device_id=dev_id, token=tok)
        return SimpleNamespace(ok=False, code="bad_credentials", retry_after_s=0, username=None, device_id=None,
                               token=None)

    def resume(self, dev, tok):
        got = self.tokens.get(dev)
        return got[1] if got and got[0] == tok else None

    def logout(self, dev):
        return self.tokens.pop(dev, None) is not None

    def person(self, user):
        return self.roles[user]


class Jarvis:
    def __init__(self):
        self.asked = []
        self.heard = []                                                       # (pcm, name, speech) of recordings
        self.probes = []
        self.hears = "What's the weather?"

    def hear(self, pcm, name, speech=False, probe=False):
        self.heard.append((pcm, name, speech))
        self.probes.append(probe)
        if not self.hears:
            return {"text": "", "verdict": "not_heard", "ok": False, "speech": None, "heard": ""}
        return {**self(self.hears, name, speech), "heard": self.hears}

    def __call__(self, text, name, speech=False):
        self.asked.append((text, name, speech))
        pcm = b"\x01\x00" * 22050                                            # 1 s
        return {"text": f"You said {text}", "verdict": "allow", "ok": True,
                "speech": {"pcm": pcm, "sample_rate": 22050, "visemes": [[0, "AA", 0.8], [900, "rest", 0.0]]}}


class Rig:
    """A relay and a gateway on loopback, with a log of every frame the relay saw."""

    def __init__(self):
        self.accounts, self.jarvis = FakeAccounts(), Jarvis()
        self.relay = R.Relay(hashlib.sha256(RELAY_KEY.encode()).digest())
        self.seen: list[bytes] = []
        self.audio = lambda pcm, rate: b"OggS" + bytes(range(256)) * 300   # 76 KB: two blob chunks

    async def __aenter__(self):
        relay = self.relay
        orig_to_home = relay.to_home

        async def to_home(data):
            self.seen.append(data)
            await orig_to_home(data)
        relay.to_home = to_home
        self.server = await serve(relay.handler, "127.0.0.1", 0, process_request=relay.check_request,
                                  max_size=R.MAX_FRAME + 17, close_timeout=R.CLOSE_S)
        port = self.server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"
        self.gw = Gateway(self.url, RELAY_KEY, HOME_PRIV, self.accounts, self.jarvis, encode_audio=self.audio,
                          ask_audio=self.jarvis.hear)
        orig_raw = self.gw.raw

        async def raw(data):
            self.seen.append(data)
            await orig_raw(data)
        self.gw.raw = raw
        self.stop = asyncio.Event()
        self.task = asyncio.ensure_future(self.gw.run(self.stop))
        await asyncio.wait_for(self.gw.connected.wait(), 5)
        return self

    async def __aexit__(self, *exc):
        self.stop.set()
        await asyncio.wait_for(self.task, 5)
        self.server.close()
        await self.server.wait_closed()

    def phone(self, pub=HOME_PUB):
        return Phone(self.url, pub)


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 30))


async def logged_in(rig, phone, user="adam"):
    mid = await phone.send("auth.login", {"username": user, "password": PW, "device_name": "Pixel 6 Pro"})
    ok = await phone.recv()
    assert ok["type"] == "auth.ok" and ok["re"] == mid, ok
    return ok["body"]


# --- the happy path --------------------------------------------------------------------------------------------

def test_login_chat_with_voice_and_resume():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                auth = await logged_in(rig, p)
                assert auth["role"] == "admin" and auth["name"] == "Adam" and "voice" in auth["capabilities"]
                mid = await p.send("chat.send", {"text": "Weather?", "voice": True})
                got = await p.until("blob.end")
                kinds = [m["type"] for m in got]
                assert kinds == ["avatar.state", "chat.reply", "avatar.timeline", "blob.end"]
                assert all(m["re"] == mid for m in got)
                assert got[1]["body"]["text"] == "You said Weather?"
                tl = got[2]["body"]
                assert tl["duration_ms"] == 1000 and tl["visemes"][0] == [0, "AA", 0.8]
                assert tl["level_hz"] == 60 and len(tl["level"]) == 60 and set(tl["bands"]) == {"low", "high"}
                assert p.blob(tl["audio"])[:4] == b"OggS" and tl["audio"]["mime"] == "audio/ogg"
                assert rig.jarvis.asked == [("Weather?", "Adam", True)]
            async with rig.phone() as p:                                     # a new connection resumes
                await p.send("auth.resume", {"device_id": auth["device_id"], "token": auth["token"]})
                ok = await p.recv()
                assert ok["type"] == "auth.ok" and "token" not in ok["body"]
                await p.send("chat.send", {"text": "Again", "voice": False})
                got = await p.until("avatar.timeline")
                assert got[-1]["body"]["audio"] is None and got[-1]["body"]["visemes"]
                await p.send("ping", {})
                assert (await p.recv())["type"] == "pong"
    run(go())


def test_the_relay_never_sees_plaintext():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                await p.send("chat.send", {"text": "my secret question", "voice": True})
                await p.until("blob.end")
        blob = b"".join(rig.seen)
        for secret in (PW.encode(), b"my secret question", b"You said", b"Pixel 6 Pro", b"auth.login", b"OggS"):
            assert secret not in blob, secret
    run(go())


# --- refusals ---------------------------------------------------------------------------------------------------

def test_nothing_but_auth_before_login():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await p.send("chat.send", {"text": "hi"})
                e = await p.recv()
                assert e["type"] == "error" and e["body"]["code"] == "unauthenticated"
                assert rig.jarvis.asked == []
    run(go())


def test_wrong_password_and_too_many_tries_close_the_session():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                for _ in range(protocol.LOGINS_PER_SESSION):
                    await p.send("auth.login", {"username": "adam", "password": "nope", "device_name": "x"})
                    assert (await p.recv())["body"]["code"] == "bad_credentials"
                await p.send("auth.login", {"username": "adam", "password": PW, "device_name": "x"})
                assert (await p.recv())["body"]["code"] == "rate_limited"
                with pytest.raises(ConnectionClosed):
                    await p.recv(timeout=5)
    run(go())


def test_revoked_or_made_up_tokens_do_not_resume():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                auth = await logged_in(rig, p)
            rig.accounts.logout(auth["device_id"])
            async with rig.phone() as p:
                await p.send("auth.resume", {"device_id": auth["device_id"], "token": auth["token"]})
                assert (await p.recv())["body"]["code"] == "bad_token"
                await p.send("chat.send", {"text": "hi"})
                assert (await p.recv())["body"]["code"] == "unauthenticated"
    run(go())


def test_a_child_cannot_chat_in_v1():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                auth = await logged_in(rig, p, "ani")
                assert auth["capabilities"] == []
                await p.send("chat.send", {"text": "hi"})
                assert (await p.recv())["body"]["code"] == "forbidden"
        assert rig.jarvis.asked == []
    run(go())


def test_a_resent_id_does_not_run_twice():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                mid = await p.send("chat.send", {"text": "Turn it up", "voice": True})
                await p.until("blob.end")
                await p.send("chat.send", {"text": "Turn it up", "voice": True}, mid=mid)
                got = await p.until("avatar.timeline")
                assert [m["type"] for m in got] == ["chat.reply", "avatar.timeline"]
                assert got[1]["body"]["audio"] is None
        assert len(rig.jarvis.asked) == 1
    run(go())


def test_bad_messages_are_answered_not_obeyed():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                await p.send_raw(b"not json")
                assert (await p.recv())["body"]["code"] == "invalid"
                await p.send_raw(json.dumps({"v": 2, "id": "a", "type": "ping", "body": {}}).encode())
                assert (await p.recv())["body"]["code"] == "upgrade_required"
                await p.send("command.run", {"name": "lights.off"})
                assert (await p.recv())["body"]["code"] == "invalid"
                await p.send("chat.send", {"text": "x" * (protocol.MAX_TEXT + 1)})
                assert (await p.recv())["body"]["code"] == "too_large"
        assert rig.jarvis.asked == []
    run(go())


def test_a_tampered_frame_ends_the_session():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                cipher = bytearray(p.noise.encrypt(b'{"v":1,"id":"x","type":"ping","body":{}}'))
                cipher[3] ^= 1
                await p.ws.send(bytes(cipher))
                with pytest.raises(ConnectionClosed):
                    await p.recv(timeout=5)
    run(go())


def test_a_relay_pretending_to_be_home_fails_the_handshake():
    async def go():
        async with Rig() as rig:
            # Home can't read a hello made for another key, so it hangs up; the phone never gets a channel.
            with pytest.raises((ChannelError, ConnectionClosed)):
                async with rig.phone(pub=keys.noise_public(hashlib.sha256(b"impostor").digest())):
                    pass
            assert rig.gw.sessions == {}
    run(go())


def test_relay_limits():
    async def go():
        async with Rig() as rig:
            home = await dumb_home(rig)                                       # the relay alone decides
            async with connect(rig.url + "/app", max_size=1 << 18, close_timeout=0.5) as ws:   # oversized frame
                await ws.send(b"x" * (R.MAX_FRAME + 1))
                with pytest.raises(ConnectionClosed) as e:
                    await ws.recv()
                assert e.value.rcvd.code == R.TOO_BIG[0]
            async with connect(rig.url + "/app", close_timeout=0.5) as ws:    # text frames are refused
                await ws.send("hello")
                with pytest.raises(ConnectionClosed) as e:
                    await ws.recv()
                assert e.value.rcvd.code == R.BAD_FRAME[0]
            await home.close()
            with pytest.raises(InvalidStatus):                                # no key, no home
                async with connect(rig.url + "/home"):
                    pass
            with pytest.raises(InvalidStatus):
                async with connect(rig.url + "/home", additional_headers={"Authorization": "Bearer wrong"}):
                    pass
            with pytest.raises(InvalidStatus):
                async with connect(rig.url + "/elsewhere"):
                    pass
    run(go())


def test_home_offline_and_reconnect():
    async def go():
        async with Rig() as rig:
            rig.stop.set()
            await asyncio.wait_for(rig.task, 5)
            async with connect(rig.url + "/app") as ws:
                with pytest.raises(ConnectionClosed) as e:
                    await ws.recv()
                assert e.value.rcvd.reason == "home_offline"
            rig.stop = asyncio.Event()                                      # home comes back on its own
            rig.task = asyncio.ensure_future(rig.gw.run(rig.stop))
            await asyncio.wait_for(rig.gw.connected.wait(), 5)
            async with rig.phone() as p:
                await logged_in(rig, p)
    run(go())


def test_a_second_home_replaces_the_first_and_drops_phones():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                async with connect(rig.url + "/home", additional_headers={"Authorization": f"Bearer {RELAY_KEY}"}):
                    with pytest.raises(ConnectionClosed):
                        await p.recv(timeout=5)
    run(go())


# --- pieces ----------------------------------------------------------------------------------------------------

def test_bucket_and_frames():
    t = [0.0]
    b = R.Bucket(2, 2, clock=lambda: t[0])
    assert b.take() and b.take() and not b.take()
    t[0] = 0.5
    assert b.take() and not b.take()
    assert R.split(R.frame(R.DATA, b"s" * 16, b"x")) == (R.DATA, b"s" * 16, b"x")
    assert R.split(b"short") is None
    assert R.key_ok(f"Bearer {RELAY_KEY}", hashlib.sha256(RELAY_KEY.encode()).digest())
    assert not R.key_ok(RELAY_KEY, hashlib.sha256(RELAY_KEY.encode()).digest())


def test_long_reply_timeline_drops_visemes_but_keeps_duration():
    sent = []

    async def go():
        async def send(d):
            sent.append(d)
        conv = protocol.Conversation(FakeAccounts(), lambda *a, **k: {
            "text": "word " * 900, "ok": True, "verdict": "allow",
            "speech": {"pcm": b"\0\0" * 22050 * 300, "sample_rate": 22050,
                       "visemes": [[i * 10, "AA", 0.8] for i in range(9000)]}},
            lambda p, r: None, protocol.Replays(), send)
        conv.user, conv.device, conv.role, conv.name = "adam", "d", "admin", "Adam"
        await conv.handle(json.dumps({"v": 1, "id": "m", "type": "chat.send", "body": {"text": "talk"}}).encode())
    run(go())
    tl = json.loads(sent[-1])
    assert tl["type"] == "avatar.timeline" and tl["body"]["visemes"] == [] and tl["body"]["duration_ms"] == 300000
    assert tl["body"]["level"] == [] and tl["body"]["bands"] == {}
    assert all(len(d) <= protocol.MAX_JSON for d in sent)


def test_without_speech_the_mouth_follows_reading_pace():
    assert protocol.read_pace_ms("one two three four five six seven eight nine ten eleven twelve thirteen") == 5000


def test_blob_chunks_cover_the_data():
    data = os.urandom(protocol.BLOB_CHUNK * 2 + 5)
    chunks = protocol.blob_chunks(b"b" * 16, data)
    assert len(chunks) == 3 and b"".join(c[25:] for c in chunks) == data


def test_keys_are_private_and_the_pair_code_holds_no_secret(tmp_path):
    priv = keys.noise_private(tmp_path)
    assert keys.noise_private(tmp_path) == priv                               # made once
    assert oct((tmp_path / "noise_static").stat().st_mode & 0o777) == "0o600"
    assert oct(tmp_path.stat().st_mode & 0o777) == "0o700"
    k = keys.relay_key(tmp_path)
    assert keys.relay_key_sha256(tmp_path) == hashlib.sha256(k.encode()).hexdigest()
    code = keys.pair_code("adam", keys.DEFAULT_RELAY, keys.noise_public(priv))
    assert priv.hex() not in code and k not in code
    assert keys.parse_pair_code(code)["user"] == "adam"
    (tmp_path / "relay_key").chmod(0o644)
    with pytest.raises(PermissionError):
        keys.relay_key(tmp_path)
    with pytest.raises(ValueError):
        keys.parse_pair_code(code.replace("wss://", "http://"))


def test_opus_encoding_is_real_ogg_opus():
    import math
    import shutil
    import subprocess
    import struct as st

    from homeai.remote.gateway import encode_opus
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    pcm = b"".join(st.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 22050))) for i in range(22050 * 2))
    ogg = encode_opus(pcm, 22050)
    assert ogg[:4] == b"OggS" and b"OpusHead" in ogg[:200]
    assert 3_000 < len(ogg) < 12_000                                          # 24 kbit/s for 2 s is about 6 KB
    back = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", "22050", "-"],
                          input=ogg, capture_output=True).stdout
    assert abs(len(back) / 2 / 22050 - 2.0) < 0.1                            # decodes back to 2 s
    assert encode_opus(b"", 0) is None


async def dumb_home(rig):
    """The gateway stopped; a bare /home connection that ignores everything, to test the relay alone."""
    rig.stop.set()
    await asyncio.wait_for(rig.task, 5)
    return await connect(rig.url + "/home", additional_headers={"Authorization": f"Bearer {RELAY_KEY}"},
                         close_timeout=0.5)


def test_a_phone_sending_too_fast_is_closed():
    async def go():
        async with Rig() as rig:
            home = await dumb_home(rig)
            async with connect(rig.url + "/app", close_timeout=0.5) as ws:
                with pytest.raises(ConnectionClosed) as e:
                    for _ in range(int(R.BURST) + 20):
                        await ws.send(b"x")
                    await ws.recv()
                assert e.value.rcvd.reason == "rate_limited"
            await home.close()
    run(go())


def test_an_idle_phone_is_closed(monkeypatch):
    monkeypatch.setattr(R, "IDLE_S", 0.3)

    async def go():
        async with Rig() as rig:
            home = await dumb_home(rig)
            async with connect(rig.url + "/app") as ws:
                with pytest.raises(ConnectionClosed) as e:
                    await asyncio.wait_for(ws.recv(), 5)
                assert e.value.rcvd.reason == "idle"
            await home.close()
    run(go())


def test_a_channel_expires_after_a_day():
    from homeai.remote.noise_channel import MAX_AGE_S, Initiator, Responder
    t = [0.0]
    home = Responder(HOME_PRIV, clock=lambda: t[0])
    phone = Initiator(HOME_PUB)
    phone.finish(home.answer(phone.hello()))
    assert home.decrypt(phone.encrypt(b"hi")) == b"hi" and not home.expired()
    t[0] = MAX_AGE_S + 1
    assert home.expired()
    with pytest.raises(ChannelError):
        home.encrypt(b"x" * 70000)


def test_logout_ends_the_device():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                auth = await logged_in(rig, p)
                await p.send("auth.logout", {})
                assert (await p.recv())["body"]["code"] == "logged_out"
            async with rig.phone() as p:
                await p.send("auth.resume", {"device_id": auth["device_id"], "token": auth["token"]})
                assert (await p.recv())["body"]["code"] == "bad_token"
    run(go())


def test_a_middling_reply_keeps_its_visemes_and_sheds_only_the_bands():
    sent = []

    async def go():
        async def send(d):
            sent.append(d)
        conv = protocol.Conversation(FakeAccounts(), lambda *a, **k: {
            "text": "talk", "ok": True, "verdict": "allow",
            "speech": {"pcm": b"\x10\x00" * 22050 * 150, "sample_rate": 22050,
                       "visemes": [[i * 100, "AA", 0.8] for i in range(1500)]}},
            lambda p, r: None, protocol.Replays(), send)
        conv.user, conv.device, conv.role, conv.name = "adam", "d", "admin", "Adam"
        await conv.handle(json.dumps({"v": 1, "id": "m", "type": "chat.send", "body": {"text": "talk"}}).encode())
    run(go())
    tl = json.loads(sent[-1])["body"]
    assert tl["bands"] == {} and len(tl["visemes"]) == 1500


def test_keys_load_from_a_read_only_folder(tmp_path):
    """The gateway's unit has ProtectHome=read-only: existing keys must load without touching the folder."""
    d = tmp_path / "remote"
    first = keys.noise_private(d), keys.relay_key(d)
    d.chmod(0o500)                                   # owner may read, nobody may write or chmod-by-mistake
    try:
        real_chmod = keys.os.chmod

        def no_chmod(*a, **k):
            raise OSError(30, "Read-only file system")
        keys.os.chmod = no_chmod
        assert (keys.noise_private(d), keys.relay_key(d)) == first
    finally:
        keys.os.chmod = real_chmod
        d.chmod(0o700)


# --- hold-to-talk (ANDROID_APP_V1_PLAN §11) ----------------------------------------------------------------------
def aac(seconds: float, bitrate: str = "32k") -> bytes:
    """A real AAC-LC ADTS recording like the app's (16 kHz mono), made by ffmpeg."""
    import subprocess
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                           f"anoisesrc=duration={seconds}:amplitude=0.3", "-ar", "16000", "-ac", "1", "-c:a", "aac",
                           "-b:a", bitrate, "-f", "adts", "-"], capture_output=True, check=True).stdout


async def talk(p, data: bytes, blob: bytes | None = None, mid: str | None = None, **meta) -> str:
    blob = blob or os.urandom(16)
    for c in protocol.blob_chunks(blob, data):
        await p.send_raw(c)
    m = {"blob": blob.hex(), "mime": "audio/aac", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return await p.send("chat.audio", {"audio": {**m, **meta}, "voice": True}, mid=mid)


def test_a_recording_is_heard_and_answered_with_voice():
    rec = aac(14.0)                                                           # 32 kbit/s: ~56 KB
    assert len(rec) > protocol.BLOB_CHUNK                                     # more than one chunk on the way in

    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                mid = await talk(p, rec)
                got = await p.until("blob.end")
                types = [m["type"] for m in got if isinstance(m, dict)]
                assert types[:4] == ["avatar.state", "chat.heard", "chat.reply", "avatar.timeline"]
                assert got[1]["body"]["text"] == "What's the weather?" and got[1]["re"] == mid
                assert got[2]["body"]["text"] == "You said What's the weather?"
                assert got[3]["body"]["audio"] is not None
        (pcm, name, speech), = rig.jarvis.heard
        assert name == "Adam" and speech is True
        assert abs(len(pcm) / 2 / 16000 - 14.0) < 0.1                        # decoded to 16 kHz int16
        assert rig.gw.sessions == {} or all(not s.conv.inbound for s in rig.gw.sessions.values())
    run(go())


def test_recordings_are_refused_before_login_and_for_a_child():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await p.send_raw(protocol.blob_chunks(os.urandom(16), b"x" * 100)[0])
                assert (await p.recv())["body"]["code"] == "unauthenticated"
                await logged_in(rig, p, "ani")
                await p.send_raw(protocol.blob_chunks(os.urandom(16), b"x" * 100)[0])
                assert (await p.recv())["body"]["code"] == "forbidden"
                await p.send("chat.audio", {"audio": {"blob": "00" * 16}})
                assert (await p.recv())["body"]["code"] == "forbidden"
        assert rig.jarvis.heard == [] and rig.jarvis.asked == []
    run(go())


def test_a_damaged_or_oversized_recording_never_reaches_jarvis():
    rec = aac(1.0)

    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                await talk(p, rec, sha256="0" * 64)                            # not what was sent
                assert (await p.recv())["body"]["code"] == "invalid"
                await talk(p, rec, size=len(rec) + 1)
                assert (await p.recv())["body"]["code"] == "invalid"
                await talk(p, rec, mime="audio/wav")
                assert (await p.recv())["body"]["code"] == "invalid"
                await p.send("chat.audio", {"audio": {"blob": os.urandom(16).hex(), "mime": "audio/aac"}})
                assert (await p.recv())["body"]["code"] == "invalid"          # chunks never sent
                blob = os.urandom(16)
                c = protocol.blob_chunks(blob, rec)[0]
                await p.send_raw(c[:17] + (5).to_bytes(8, "big") + c[25:])   # a gap
                assert (await p.recv())["body"]["code"] == "invalid"
                big = os.urandom(protocol.MAX_AUDIO + protocol.BLOB_CHUNK)
                for c in protocol.blob_chunks(os.urandom(16), big):
                    await p.send_raw(c)
                assert (await p.recv())["body"]["code"] == "too_large"
                while True:                                                    # later chunks of a dropped blob
                    try:
                        m = await p.recv(timeout=0.3)
                    except asyncio.TimeoutError:
                        break
                    assert m["body"]["code"] in ("invalid", "too_large")
        assert rig.jarvis.heard == []
    run(go())


def test_a_resent_recording_is_answered_once():
    rec = aac(1.0)

    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                blob = os.urandom(16)
                mid = await talk(p, rec, blob)
                await p.until("blob.end")
                await talk(p, rec, blob, mid=mid)                              # the app lost the link and resent
                got = await p.until("avatar.timeline")
                assert [m["type"] for m in got] == ["chat.heard", "chat.reply", "avatar.timeline"]
                assert got[-1]["body"]["audio"] is None
        assert len(rig.jarvis.heard) == 1
    run(go())


def test_nothing_heard_is_said_and_not_answered():
    async def go():
        async with Rig() as rig:
            rig.jarvis.hears = ""
            async with rig.phone() as p:
                await logged_in(rig, p)
                await talk(p, aac(1.0))
                got = await p.until("error")
                assert got[-1]["body"]["code"] == "not_heard"
                await talk(p, b"\x00garbage" * 50)                           # not audio at all: never reaches Jarvis
                got = await p.until("error")
                assert got[-1]["body"]["code"] == "not_heard"
        assert len(rig.jarvis.heard) == 1 and rig.jarvis.asked == []
    run(go())


def test_a_recording_is_decoded_to_at_most_30_seconds():
    from homeai.remote.gateway import MAX_RECORDING_S, decode_audio
    pcm = decode_audio(aac(35.0, bitrate="16k"))
    assert len(pcm) / 2 / 16000 == pytest.approx(MAX_RECORDING_S, abs=0.1)
    assert decode_audio(b"not audio") is None


def test_a_probe_recording_is_marked_all_the_way_to_jarvis():
    async def go():
        async with Rig() as rig:
            async with rig.phone() as p:
                await logged_in(rig, p)
                await talk(p, aac(1.0))
                await p.until("blob.end")
                blob, rec = os.urandom(16), aac(1.0)
                for c in protocol.blob_chunks(blob, rec):
                    await p.send_raw(c)
                await p.send("chat.audio", {"audio": {"blob": blob.hex(), "mime": "audio/aac", "size": len(rec),
                                                      "sha256": hashlib.sha256(rec).hexdigest()}, "probe": True})
                await p.until("avatar.timeline")
        assert rig.jarvis.probes == [False, True]
    run(go())
