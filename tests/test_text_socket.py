# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The gateway's door into Jarvis (homeai/remote/text_socket.py; ANDROID_APP_V1_PLAN step 1), and the speech clip
that goes with a typed reply (Speaker.clip, handle_text(speech=True))."""
from __future__ import annotations

import json
import socket
import stat
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from homeai.remote import text_socket as T
from homeai.tts import SpeechClip, Speaker
from homeai.tts_engine import PcmChunk


def reply(text="hi", speech=None):
    return SimpleNamespace(text=text, verdict="allow", ok=True, speech=speech)


@pytest.fixture
def served(tmp_path):
    calls = []

    def handle(text, user, channel, speech=False):
        calls.append((text, user, channel, speech))
        return reply("Sunny.", SpeechClip(b"\x01\x00\x02\x00", 22050, [[0, "AA", 0.8], [1, "rest", 0.0]])
                     if speech else None)
    ts = T.TextSocket(handle, tmp_path / "rt" / "text.sock")
    assert ts.start()
    yield ts, calls
    ts.stop()


def raw(path, data: bytes) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5)
        s.connect(str(path))
        s.sendall(data)
        return json.loads(T.read_line(s, limit=1 << 20))


def test_a_question_gets_jarvis_answer_with_optional_speech(served):
    ts, calls = served
    r = T.ask("Weather?", "adam", path=ts.path, timeout_s=5)
    assert r["text"] == "Sunny." and r["ok"] and r["speech"] is None
    r = T.ask("Weather?", "adam", speech=True, path=ts.path, timeout_s=5)
    assert r["speech"]["pcm"] == b"\x01\x00\x02\x00" and r["speech"]["sample_rate"] == 22050
    assert r["speech"]["visemes"][0] == [0, "AA", 0.8]
    assert calls == [("Weather?", "adam", "app", False), ("Weather?", "adam", "app", True)]


def test_the_socket_is_private(served):
    ts, _ = served
    assert stat.S_IMODE(ts.path.stat().st_mode) == 0o600


def test_another_uid_is_refused(tmp_path):
    handle = MagicMock()
    ts = T.TextSocket(handle, tmp_path / "t.sock", uid=12345)
    assert ts.start()
    try:
        assert raw(ts.path, b'{"text": "hi"}\n')["verdict"] == "forbidden"
    finally:
        ts.stop()
    handle.assert_not_called()


@pytest.mark.parametrize("data,code", [
    (b"not json\n", "invalid"),
    (b'["hi"]\n', "invalid"),
    (b'{"text": "   "}\n', "invalid"),
    (b'{"text": "hi", "channel": "voice"}\n', "invalid"),
    (b'{"text": "hi", "user": ""}\n', "invalid"),
    (json.dumps({"text": "x" * (T.MAX_TEXT + 1)}).encode() + b"\n", "too_large"),
    (b'{"text": "' + b"x" * (T.MAX_REQUEST + 10) + b'"}\n', "too_large"),
    (json.dumps({"text": "hi", "pad": "x" * (T.MAX_REQUEST + 10)}).encode() + b"\n", "too_large"),   # only audio is long
])
def test_bad_requests_never_reach_jarvis(served, data, code):
    ts, calls = served
    assert raw(ts.path, data)["verdict"] == code
    assert calls == []


@pytest.fixture
def heard(tmp_path):
    calls = []

    def handle_audio(pcm, user, channel, speech=False, probe=False):
        calls.append((pcm, user, channel, speech, probe))
        return SimpleNamespace(text="Sunny.", verdict="allow", ok=True, speech=None, heard="What's the weather?")
    ts = T.TextSocket(MagicMock(), tmp_path / "rt" / "text.sock", handle_audio=handle_audio)
    assert ts.start()
    yield ts, calls
    ts.stop()


def test_a_recording_reaches_jarvis_and_says_what_was_heard(heard):
    ts, calls = heard
    pcm = b"\x01\x00" * T.AUDIO_RATE                                # 1 s
    r = T.ask_audio(pcm, "adam", speech=True, path=ts.path, timeout_s=5)
    assert r["heard"] == "What's the weather?" and r["text"] == "Sunny."
    assert calls == [(pcm, "adam", "app", True, False)]
    T.ask_audio(pcm, "adam", probe=True, path=ts.path, timeout_s=5)
    assert calls[-1][-1] is True
    ts.handle.assert_not_called()
    big = b"\x00\x00" * (T.MAX_AUDIO_BYTES // 2)                     # exactly 30 s still fits one request
    assert T.ask_audio(big, "adam", path=ts.path, timeout_s=5)["ok"]


def b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("req,code", [
    ({"audio": b64(b"\x01\x00"), "sample_rate": 44100}, "invalid"),          # only the room's rate
    ({"audio": b64(b"\x01\x00\x02")}, "invalid"),                            # no rate given
    ({"audio": b64(b"\x01\x00\x02"), "sample_rate": 16000}, "invalid"),      # not int16
    ({"audio": "not base64!", "sample_rate": 16000}, "invalid"),
    ({"audio": b64(b"\x00" * (T.MAX_AUDIO_BYTES + 2)), "sample_rate": 16000}, "too_large"),
    ({"audio": b64(b"\x01\x00"), "sample_rate": 16000, "channel": "voice"}, "invalid"),
])
def test_bad_recordings_never_reach_jarvis(heard, req, code):
    ts, calls = heard
    assert raw(ts.path, json.dumps(req).encode() + b"\n")["verdict"] == code
    assert calls == []


def test_an_over_long_line_is_refused_and_audio_needs_a_handler(heard, tmp_path):
    ts, calls = heard
    line = b'{"audio": "' + b"A" * (T.MAX_AUDIO_REQUEST + 10) + b'", "sample_rate": 16000}\n'
    assert raw(ts.path, line)["verdict"] == "too_large" and calls == []
    handle = MagicMock()
    plain = T.TextSocket(handle, tmp_path / "plain.sock")              # a socket without handle_audio
    assert plain.start()
    try:
        assert raw(plain.path, json.dumps({"audio": b64(b"\x01\x00"), "sample_rate": 16000}).encode()
                   + b"\n")["verdict"] == "unsupported"
    finally:
        plain.stop()
    handle.assert_not_called()


def test_a_failing_turn_still_answers(tmp_path):
    ts = T.TextSocket(lambda *a, **k: 1 / 0, tmp_path / "t.sock")
    ts.start()
    try:
        assert raw(ts.path, b'{"text": "hi"}\n')["verdict"] == "home_error"
    finally:
        ts.stop()


def test_too_many_at_once_get_busy(tmp_path):
    gate = threading.Event()

    def slow(*a, **k):
        gate.wait(5)
        return reply()
    ts = T.TextSocket(slow, tmp_path / "t.sock")
    ts.start()
    held = []
    try:
        for _ in range(T.MAX_CLIENTS):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(ts.path))
            s.sendall(b'{"text": "hi"}\n')
            held.append(s)
        time.sleep(0.3)
        assert raw(ts.path, b'{"text": "hi"}\n')["verdict"] == "busy"
    finally:
        gate.set()
        for s in held:
            s.close()
        ts.stop()


# --- Speaker.clip: the reply as speech, not played --------------------------------------------------------------

def speaker_with(chunks):
    sp = Speaker.__new__(Speaker)
    sp._engine = MagicMock()
    sp._engine.synthesize.return_value = iter(chunks)
    return sp


def test_clip_joins_chunks_and_shifts_their_visemes():
    a = PcmChunk(b"\0\0" * 22050, 22050, [("h", 2205), ("a", 2205)])       # 1 s
    b = PcmChunk(b"\0\0" * 11025, 22050, [("m", 2205)])                     # 0.5 s
    clip = speaker_with([a, b]).clip("Hello. Hm.")
    assert clip.duration_ms == 1500 and clip.sample_rate == 22050
    starts = [t for t, v, w in clip.visemes]
    assert starts == sorted(starts) and starts[-1] >= 1000                  # the 2nd sentence comes after the 1st
    assert any(t >= 1000 and v == "PP" for t, v, w in clip.visemes)


def test_clip_without_a_voice_or_text_is_none():
    sp = speaker_with([])
    assert sp.clip("   ") is None
    sp._engine = None
    assert sp.clip("hi") is None


def test_clip_failure_is_none():
    sp = speaker_with([])
    sp._engine.synthesize.side_effect = RuntimeError("onnx")
    assert sp.clip("hi") is None


def test_clip_is_capped():
    sp = speaker_with([PcmChunk(b"\0\0", 22050, None)])
    sp.clip("x" * 5000)
    assert len(sp._engine.synthesize.call_args.args[0]) == 2000
