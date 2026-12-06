# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Reminders and messages inside Jarvis (homeai/daemon.py + homeai/reminders.py, REMINDERS_PLAN step 4)."""
from __future__ import annotations

import time
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from homeai import reminders as R
from homeai.config import Config
from homeai.speaker import Identification


@pytest.fixture
def va(tmp_path, monkeypatch):
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
            patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant
        a = VoiceAssistant(Config())
    a.cfg = replace(a.cfg, wake=replace(a.cfg.wake, barge_in=False, verify=False))
    a.reminders = R.Store(tmp_path / "r.json")
    a.voice_id = MagicMock()
    a.voice_id.registry.names.return_value = ["Adam", "Ani"]
    a.voice_id.is_someone_else.return_value = (False, None)
    a.spoken = []
    monkeypatch.setattr(a, "_speak", lambda text, chunked=False: a.spoken.append(text) or 0.0)
    reply = a.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "It's sunny.", 1, ""
    return a


def turn(a, text, who, score=0.7, margin=0.3, source="wake"):
    ident = Identification(who, score, who, margin) if who else Identification(None, 0.3, "Ani", 0.05)
    result = a.stt.transcribe_audio.return_value
    result.ok, result.text, result.error = True, text, ""
    a._followup_armed.clear()                     # the capture loop clears it when a follow-up starts
    a.spoken.clear()
    with patch.object(a, "_identify", return_value=(ident, None)):
        a._handle(np.zeros(16000, dtype=np.float32), source)
    return a.transcript.write.call_args.args[0]


def test_adam_leaves_ani_a_message_and_she_hears_it_after_her_answer(va):
    t = turn(va, "Tell Ani dinner's at 6.", "Adam")
    assert t.verdict == "reminder" and t.reply == "OK, I'll tell Ani the next time I hear them."
    va.agent.ask.assert_not_called()
    turn(va, "What's the weather?", "Ani")
    assert va.spoken[-1] == "By the way, Adam left you a message: dinner's at 6."
    assert va.reminders.messages_for("Ani") == []
    turn(va, "What's the weather?", "Ani")
    assert not any("message" in s for s in va.spoken)                          # said once
    assert turn(va, "Did Ani get my message?", "Adam").reply.startswith("Yes, Ani heard it at")


def test_a_low_confidence_ani_only_hears_that_there_is_a_message(va):
    turn(va, "Tell Ani dinner's at 6.", "Adam")
    turn(va, "What's the weather?", "Ani", score=0.5, margin=0.3)             # Ani, but below the strict bar
    assert va.spoken[-1] == "I have a message for Ani." and va.reminders.messages_for("Ani")
    turn(va, "What's the weather?", "Ani", score=0.5, margin=0.3)
    assert "I have a message for Ani." not in va.spoken                       # at most hourly
    turn(va, "What's the weather?", None)                                     # unknown voice, best match Ani
    assert "dinner" not in " ".join(va.spoken)
    turn(va, "What's the weather?", "Adam")
    assert "dinner" not in " ".join(va.spoken)                               # never to the wrong person


def test_a_due_reminder_is_said_and_got_it_acknowledges_it(va):
    t = turn(va, "Remind me in 20 minutes to check the oven.", "Adam")
    assert t.reply.startswith("OK, at ") and "I'll remind you to check the oven." in t.reply
    item = va.reminders.pending("Adam")[0]
    item.due = time.time() - 1
    va._speak_due_reminders()
    assert va.spoken[-1] == "Adam, a reminder: check the oven." and va._followup_armed.is_set()
    t = turn(va, "Got it, thanks.", "Adam", source="followup")
    assert t.verdict == "reminder-ack" and va.reminders.items[0].acked_at is not None
    turn(va, "What's the weather?", "Adam")
    assert not any("earlier I reminded you" in s for s in va.spoken)


def test_an_unacknowledged_reminder_is_said_once_more_when_they_next_speak(va):
    turn(va, "Remind me in 20 minutes to check the oven.", "Adam")
    va.reminders.pending("Adam")[0].due = time.time() - 1
    va._speak_due_reminders()
    turn(va, "What's the weather?", "Adam", source="followup")                # not an ack
    assert va.spoken[-1] == "Adam, earlier I reminded you: check the oven."
    turn(va, "What's the weather?", "Adam")
    assert "earlier I reminded you" not in " ".join(va.spoken)


def test_watcher_waits_for_a_quiet_moment(va):
    va._last_turn_end = time.monotonic()
    assert not va._reminder_moment()                                          # a turn just ended
    va._last_turn_end = time.monotonic() - 60
    va.tts.speaking = False
    assert va._reminder_moment()
    va.tts.speaking = True
    assert not va._reminder_moment()


def test_listing_and_cancelling(va):
    turn(va, "Remind me at 4 to call the dentist.", "Adam")
    assert "call the dentist" in turn(va, "What reminders do I have?", "Adam").reply
    assert turn(va, "Cancel the dentist reminder.", "Adam").reply == "Cancelled: call the dentist."
    assert turn(va, "What reminders do I have?", "Adam").reply == "You have no reminders or messages waiting."


def test_private_messages_wait_for_read_my_messages(va):
    turn(va, "Tell Adam privately the present is in the closet.", "Ani")
    turn(va, "What's the weather?", "Adam")
    assert "private message" in va.spoken[-1] and "closet" not in va.spoken[-1]
    assert turn(va, "Read my messages.", "Adam").reply == "From Ani: the present is in the closet."


def test_read_my_messages_needs_the_strict_voice_bar(va):
    turn(va, "Tell Adam privately the present is in the closet.", "Ani")
    reply = turn(va, "Read my messages.", "Adam", score=0.5).reply
    assert reply.startswith("I'm not sure enough it's you") and "closet" not in reply
