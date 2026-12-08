# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Typed text answered like a spoken turn, without sound (VoiceAssistant.handle_text; REMOTE_APP_PLAN Phase 1)."""
from __future__ import annotations

import threading
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from homeai import away as A
from homeai import reminders as R
from homeai.config import Config


@pytest.fixture
def va(tmp_path, monkeypatch):
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
            patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant
        a = VoiceAssistant(Config())
    a.cfg = replace(a.cfg, wake=replace(a.cfg.wake, barge_in=False, verify=False))
    reply = a.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "It's sixty degrees and sunny.", 1, ""
    a.voice_id = MagicMock()
    a.voice_id.registry.names.return_value = ["Adam", "Ani"]
    return a


def now(a, text, who="Adam"):
    box, done = {}, threading.Event()
    a._handle_text_now(text, who, "app", box, done)
    assert done.is_set()
    return box["reply"]


def test_an_agent_answer_comes_back_as_text_and_nothing_is_spoken(va):
    r = now(va, "What's the weather?")
    assert r.text == "It's sixty degrees and sunny." and r.ok and r.verdict == "allow"
    va.tts.say_chunked.assert_not_called()
    va.tts.say_safe.assert_not_called()
    va.mic.pause.assert_not_called()
    assert not va._followup_armed.is_set() and va._capture is None


def test_fixed_replies_and_reminders_work_by_text(va, tmp_path):
    va.reminders = R.Store(tmp_path / "r.json")
    r = now(va, "Tell Ani dinner's at 6.")
    assert r.text == "OK, I'll tell Ani the next time I hear them." and r.verdict == "reminder"
    assert now(va, "What's the weather?", who="Ani").text.endswith("Adam left you a message: dinner's at 6.")


def test_the_house_is_read_only_from_outside(va):
    va.home = MagicMock()
    va.away = A.Away(state="armed")
    with patch("homeai.daemon.run_intent") as run:
        r = now(va, "turn off the kitchen lights")
    run.assert_not_called()
    assert r.verdict != "away"                                                 # an armed house isn't tripped by the app
    assert va.away.state == "armed" and va.away.log == []


def test_voice_only_steps_are_skipped(va):
    r = now(va, "Record my wake word.")
    assert r.verdict != "wake-rec" and va._wake_rec is None


def test_a_failure_still_answers(va, monkeypatch):
    monkeypatch.setattr(va, "_handle_turn", lambda *a, **k: 1 / 0)
    r = now(va, "hello")
    assert not r.ok and r.verdict == "error" and va._capture is None


def test_handle_text_goes_through_the_worker_queue(va):
    worker = threading.Thread(target=va._worker_loop, daemon=True)
    worker.start()
    try:
        r = va.handle_text("What's the weather?", "Adam", timeout_s=10)
    finally:
        va._stop.set()
        worker.join(5)
    assert r.text == "It's sixty degrees and sunny."
    assert va.handle_text("   ", "Adam").verdict == "empty"


def test_a_stuck_worker_times_out(va):
    r = va.handle_text("hello", "Adam", timeout_s=0.05)
    assert r.verdict == "timeout" and not r.ok


def test_a_question_back_does_not_open_the_microphone(va):
    va.agent.ask.return_value.text = "Do you want the forecast for tomorrow too?"
    assert now(va, "What's the weather?").text.endswith("too?")
    assert not va._followup_armed.is_set()


def test_speech_is_made_only_when_asked(va):
    va.tts.clip.return_value = "CLIP"
    box, done = {}, threading.Event()
    va._handle_text_now("What's the weather?", "Adam", "app", box, done, True)
    assert box["reply"].speech == "CLIP"
    va.tts.clip.assert_called_once_with("It's sixty degrees and sunny.")
    assert now(va, "What's the weather?").speech is None and va.tts.clip.call_count == 1


# -- hold-to-talk (ANDROID_APP_V1_PLAN §11) ------------------------------------------------------------------------
def audio_now(a, pcm=b"\x01\x00" * 16000, who="Adam", speech=False):
    box, done = {}, threading.Event()
    a._handle_audio_now(pcm, who, "app", box, done, speech)
    assert done.is_set()
    return box["reply"]


def test_a_recording_is_transcribed_by_the_room_transcriber_and_answered_like_text(va):
    import numpy as np
    from homeai.stt import Transcript
    va.stt.transcribe_audio.return_value = Transcript(text="What's the weather?", ok=True)
    r = audio_now(va)
    audio, rate = va.stt.transcribe_audio.call_args.args
    assert audio.dtype == np.int16 and len(audio) == 16000 and rate == va.cfg.audio.sample_rate
    assert r.heard == "What's the weather?" and r.text == "It's sixty degrees and sunny." and r.ok
    va.tts.say_chunked.assert_not_called()


def test_a_recording_with_nothing_in_it_is_not_answered(va):
    from homeai.stt import Transcript
    for t in (Transcript(text="", ok=False, error="empty"), Transcript(text="Thanks for watching.", ok=True)):
        va.stt.transcribe_audio.return_value = t
        r = audio_now(va)
        assert r.verdict == "not_heard" and not r.ok and r.text == ""
    va.agent.ask.assert_not_called()
    va.stt.transcribe_audio.side_effect = RuntimeError("gpu gone")
    assert audio_now(va).verdict == "not_heard"


def test_handle_audio_goes_through_the_worker_and_refuses_odd_bytes(va):
    from homeai.stt import Transcript
    va.stt.transcribe_audio.return_value = Transcript(text="What's the weather?", ok=True)
    assert va.handle_audio(b"\x01", "Adam").verdict == "not_heard"           # not int16
    assert va.handle_audio(b"", "Adam").verdict == "not_heard"
    worker = threading.Thread(target=va._worker_loop, daemon=True)
    worker.start()
    try:
        r = va.handle_audio(b"\x01\x00" * 1600, "Adam", timeout_s=10, speech=False)
    finally:
        va._stop.set()
        worker.join(5)
    assert r.heard == "What's the weather?" and r.ok


def test_a_probe_recording_is_read_back_and_never_reaches_the_agent(va):
    from homeai.stt import Transcript
    va.stt.transcribe_audio.return_value = Transcript(text="Turn off the lights.", ok=True)
    va.tts.clip.return_value = "CLIP"
    box, done = {}, threading.Event()
    va._handle_audio_now(b"\x01\x00" * 1600, "Adam", "app", box, done, True, True)
    r = box["reply"]
    assert done.is_set() and r.verdict == "probe" and r.heard == "Turn off the lights."
    assert r.text == "I heard: Turn off the lights." and r.speech == "CLIP"
    va.agent.ask.assert_not_called()
