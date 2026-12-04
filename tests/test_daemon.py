# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Tests for daemon orchestration that needs no audio hardware.

The daemon is the least-covered module despite being the orchestrator, and two
field bugs in a row lived here rather than in the components it wires together.
These tests construct a VoiceAssistant with its heavyweight collaborators
replaced, so no microphone, model, or subprocess is touched.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import numpy as np
import pytest

from homeai.config import Config
from homeai.wake import State


@pytest.fixture
def assistant():
    """A VoiceAssistant whose expensive collaborators are inert fakes."""
    with patch("homeai.daemon.Microphone"), \
         patch("homeai.daemon.Transcriber"), \
         patch("homeai.daemon.Speaker"), \
         patch("homeai.daemon.build_agent_client"), \
         patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant

        va = VoiceAssistant(Config())
    return va


class FakeBuffer:
    def __init__(self) -> None:
        self.total_written = 0
        self._pending = np.zeros(0, dtype=np.float32)

    def read_new(self, cursor, max_samples=None):
        data, self._pending = self._pending, np.zeros(0, dtype=np.float32)
        return data, cursor + len(data)

    def provide(self, frames: np.ndarray) -> None:
        self._pending = frames
        self.total_written += len(frames)


def _drive_wake_loop(assistant, iterations: float = 0.25) -> None:
    """Run the real wake loop briefly in a thread, then stop it."""
    t = threading.Thread(target=assistant._wake_loop, daemon=True)
    t.start()
    time.sleep(iterations)
    assistant._stop.set()
    t.join(timeout=2)
    assistant._stop.clear()


# ---------------------------------------------------------------------------
# Barge-in handoff
#
# Field failure: the interrupt worked (10ms cut) but the follow-up question was
# never captured, and the log showed nothing at all afterwards. The wake loop
# skips every frame while tts.speaking is true, so it never observed the wake
# word that caused the interrupt -- only InterruptListener did, and that
# listener captures no audio.
# ---------------------------------------------------------------------------


def test_interrupt_arms_the_wake_loop(assistant) -> None:
    assistant.mic.buffer = FakeBuffer()
    assistant.mic.paused = False
    assistant.tts.speaking = False
    assistant._bargein_armed.set()

    assert assistant.machine.state is State.IDLE
    _drive_wake_loop(assistant)

    assert assistant.machine.state is State.LISTENING, (
        "after an interrupt the daemon must capture the follow-up without "
        "requiring a second wake word"
    )
    assert not assistant._bargein_armed.is_set(), "flag must be consumed once"


def test_no_arming_means_no_capture(assistant) -> None:
    """Without the flag the loop stays idle, so this cannot fire on its own."""
    assistant.mic.buffer = FakeBuffer()
    assistant.mic.paused = False
    assistant.tts.speaking = False

    _drive_wake_loop(assistant)
    assert assistant.machine.state is State.IDLE


def test_arming_bypasses_the_refractory_window(assistant) -> None:
    """_speak resets the machine, opening a refractory window.

    The handoff must not be blocked by it: the person has already spoken the
    wake word deliberately, so refusing to listen would drop their question.
    """
    assistant.mic.buffer = FakeBuffer()
    assistant.mic.paused = False
    assistant.tts.speaking = False

    assistant.machine.reset(time.monotonic())
    assert assistant.machine.accepts_wake(time.monotonic()) is False

    assistant._bargein_armed.set()
    _drive_wake_loop(assistant)
    assert assistant.machine.state is State.LISTENING


def test_loop_ignores_arming_while_still_speaking(assistant) -> None:
    """Arming must not take effect until our own audio has actually stopped."""
    assistant.mic.buffer = FakeBuffer()
    assistant.mic.paused = False
    assistant.tts.speaking = True
    assistant._bargein_armed.set()

    _drive_wake_loop(assistant)

    assert assistant.machine.state is State.IDLE
    assert assistant._bargein_armed.is_set(), "flag must survive until audible"


def _heard(assistant, text: str) -> None:
    """Make the fake transcriber return ``text`` for the next utterance."""
    result = assistant.stt.transcribe_audio.return_value
    result.ok = True
    result.text = text
    result.error = ""


@pytest.mark.parametrize("text", ["Stop.", "Jarvis, be quiet.", "I'm not talking to you."])
def test_dismissal_never_reaches_the_agent(assistant, text) -> None:
    # "Stop" after a barge-in previously went to the agent as a question,
    # costing a lookup and producing more speech to interrupt.
    _heard(assistant, text)
    assistant._handle(np.zeros(1600, dtype=np.float32))

    assistant.agent.ask.assert_not_called()
    assistant.tts.say_chunked.assert_not_called()
    assistant.tts.say_safe.assert_not_called()
    turn = assistant.transcript.write.call_args.args[0]
    assert turn.verdict == "dismissed"


def test_real_question_still_reaches_the_agent(assistant) -> None:
    # Guards against the dismissal check being too eager.
    _heard(assistant, "stop and tell me about the moon")
    reply = assistant.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "The moon is far.", 1, ""

    assistant._handle(np.zeros(1600, dtype=np.float32))

    assistant.agent.ask.assert_called_once()
    assert assistant.agent.ask.call_args.args[0] == "stop and tell me about the moon"


# ---------------------------------------------------------------------------
# Follow-up listening
#
# When a reply ends with a question, the answer should be captured without
# "Hey Jarvis". Bounded so background audio cannot hold a conversation with
# Jarvis indefinitely.
# ---------------------------------------------------------------------------


from dataclasses import replace  # noqa: E402


def _with_wake(assistant, **changes) -> None:
    """Swap in a modified WakeConfig everywhere the daemon reads it."""
    wake = replace(assistant.cfg.wake, **changes)
    assistant.cfg = replace(assistant.cfg, wake=wake)
    assistant.machine.cfg = wake
    from homeai.dialogue import FollowupChain
    assistant._followup_chain = FollowupChain(wake.followup_max_chain)


def _answer(assistant, heard: str, reply_text: str, source: str = "wake") -> None:
    """Run one full turn through _handle with the given transcript and reply."""
    _heard(assistant, heard)
    reply = assistant.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, reply_text, 1, ""
    spoken = assistant.tts.say_chunked.return_value
    spoken.first_audio_ms, spoken.interrupted, spoken.chunks_spoken = 100.0, False, 1
    assistant._handle(np.zeros(1600, dtype=np.float32), source)


@pytest.fixture
def quick(assistant, monkeypatch):
    """No barge-in listener (it needs a real mic) and no settle delay."""
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    _with_wake(assistant, barge_in=False)
    return assistant


def test_question_at_end_of_reply_opens_a_followup_window(quick) -> None:
    _answer(quick, "is free will real", "I think it is. What do you think?")
    assert quick._followup_armed.is_set()


def test_statement_does_not_open_a_window(quick) -> None:
    _answer(quick, "capital of france", "The capital of France is Paris.")
    assert not quick._followup_armed.is_set()


def _spoken(assistant) -> str:
    return assistant.tts.say_chunked.call_args[0][0]


def test_sentence_repeating_an_earlier_reply_is_not_spoken(quick) -> None:
    quick.memory.add("what made the moon", "A Mars-sized body called Theia collided "
                     "with early Earth and the debris formed the moon.")
    _answer(quick, "any other theories", "Capture and fission are the rivals. Theia, a "
            "Mars-sized body, collided with early Earth and debris formed the moon.")
    assert _spoken(quick) == "Capture and fission are the rivals."


def test_asking_to_repeat_skips_the_filter(quick) -> None:
    earlier = "A Mars-sized body called Theia collided with early Earth and formed the moon."
    quick.memory.add("what made the moon", earlier)
    _answer(quick, "say that again", f"Sure. {earlier}")
    assert "Theia" in _spoken(quick)


def test_reply_is_not_compared_with_itself(quick) -> None:
    # The real agent client adds the reply to memory during ask().
    text = "A Mars-sized body called Theia collided with early Earth. Debris formed it."
    quick.agent.ask.side_effect = lambda *a, **k: (
        quick.memory.add("moon?", text), quick.agent.ask.return_value)[1]
    _answer(quick, "what made the moon", text)
    assert "Theia" in _spoken(quick)


def test_wrapping_quotes_are_not_spoken(quick) -> None:
    _answer(quick, "capital of france", '"The capital of France is Paris."')
    assert _spoken(quick) == "The capital of France is Paris."


def test_interrupted_reply_does_not_open_a_window(quick) -> None:
    # Barge-in already captures the follow-up; a second arm would race it.
    _heard(quick, "is free will real")
    reply = quick.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "What do you think?", 1, ""
    quick.tts.say_chunked.return_value.first_audio_ms = 100.0
    # _speak's finally block records the real interrupted state; emulate a
    # reply that was cut off by setting it after speaking.
    original = quick._speak

    def speak_then_mark(text, chunked=False):
        ms = original(text, chunked)
        quick._last_interrupted = True
        return ms

    quick._speak = speak_then_mark
    quick._handle(np.zeros(1600, dtype=np.float32))
    assert not quick._followup_armed.is_set()


def test_followup_can_be_disabled(quick) -> None:
    _with_wake(quick, barge_in=False, followup=False)
    _answer(quick, "is free will real", "What do you think?")
    assert not quick._followup_armed.is_set()


def test_chain_of_followups_is_capped(quick) -> None:
    _with_wake(quick, barge_in=False, followup_max_chain=2)
    _answer(quick, "q", "What do you think?", source="wake")
    assert quick._followup_armed.is_set()
    quick._followup_armed.clear()

    _answer(quick, "a1", "Why?", source="followup")
    assert quick._followup_armed.is_set()
    quick._followup_armed.clear()

    _answer(quick, "a2", "And then?", source="followup")
    assert not quick._followup_armed.is_set(), (
        "after max_chain wake-word-free turns the wake word must be required"
    )

    # Saying the wake word starts a fresh chain.
    _answer(quick, "q2", "What do you think?", source="wake")
    assert quick._followup_armed.is_set()


def test_turn_records_how_it_started(quick) -> None:
    _answer(quick, "an answer", "Interesting.", source="followup")
    turn = quick.transcript.write.call_args.args[0]
    assert turn.source == "followup"


class StreamingBuffer:
    """A mic buffer that always has fresh audio, as a real microphone does."""

    def __init__(self, block: int, level: float = 0.0) -> None:
        self.total_written = 0
        self._block = block
        self.level = level

    def read_new(self, cursor, max_samples=None):
        frames = np.full(self._block * 2, self.level, dtype=np.float32)
        self.total_written += len(frames)
        return frames, cursor + len(frames)


def _streaming(assistant, level: float) -> StreamingBuffer:
    buf = StreamingBuffer(assistant.cfg.audio.block_size, level)
    assistant.mic.buffer = buf
    assistant.mic.paused = False
    assistant.tts.speaking = False
    return buf


def test_followup_arm_starts_capture_with_the_longer_lead_in(quick) -> None:
    _with_wake(quick, barge_in=False, followup_lead_in_s=30.0)
    _streaming(quick, level=0.0)
    quick._followup_armed.set()

    _drive_wake_loop(quick)

    assert quick.machine.state is State.LISTENING
    assert quick._queue.empty(), "30s lead-in must not have expired yet"


def test_unanswered_followup_is_not_sent_to_whisper(quick) -> None:
    # Silence for the whole window. Transcribing it risks Whisper inventing
    # words from room noise, which would then go to the agent unprompted.
    _with_wake(quick, barge_in=False, followup_lead_in_s=0.05)
    _streaming(quick, level=0.0)
    quick._followup_armed.set()

    _drive_wake_loop(quick, iterations=0.4)

    assert quick._queue.empty()
    assert quick.machine.state is State.IDLE


def test_answered_followup_is_queued_as_a_followup(quick) -> None:
    _with_wake(quick, barge_in=False, silence_s=0.05, followup_lead_in_s=5.0)
    buf = _streaming(quick, level=0.5)  # someone answering
    quick._followup_armed.set()

    t = threading.Thread(target=quick._wake_loop, daemon=True)
    t.start()
    time.sleep(0.15)
    buf.level = 0.0  # they stop talking
    time.sleep(0.3)
    quick._stop.set()
    t.join(timeout=2)
    quick._stop.clear()

    audio, source, preroll = quick._queue.get_nowait()
    assert preroll is None  # only wake-started turns are verified
    assert source == "followup"
    assert audio.size > 0


def test_barge_in_takes_precedence_over_a_pending_followup(quick) -> None:
    _streaming(quick, level=0.0)
    quick._followup_armed.set()
    quick._bargein_armed.set()

    _drive_wake_loop(quick)

    assert not quick._followup_armed.is_set(), "stale follow-up must be dropped"
    assert quick.machine.state is State.LISTENING


# -- spoken budget -------------------------------------------------------------

LONG_REPLY = " ".join(f"Point number {i} is worth making here." for i in range(40))


def _spoken(assistant) -> str:
    return assistant.tts.say_chunked.call_args.args[0]


def test_long_reply_is_cut_and_offers_to_continue(quick) -> None:
    _answer(quick, "explain free will", LONG_REPLY)
    spoken = _spoken(quick)
    budget = quick.cfg.tts.spoken_budget_words
    assert len(LONG_REPLY.split()) > budget + 20 and len(spoken.split()) < budget + 20
    assert spoken.endswith("Want me to keep going?")
    assert quick._followup_armed.is_set(), "the offer must open the reply window"


def test_yes_speaks_the_rest_without_asking_the_agent(quick) -> None:
    _answer(quick, "explain free will", LONG_REPLY)
    first = _spoken(quick)
    asked = quick.agent.ask.call_count

    _answer(quick, "yes please", "SHOULD NOT BE USED", source="followup")
    assert quick.agent.ask.call_count == asked
    second = _spoken(quick)
    assert "SHOULD NOT" not in second
    heard = (first.replace(" There's more to it. Want me to keep going?", "")
             + " " + second.replace(" There's more to it. Want me to keep going?", ""))
    assert heard.split()[: len(LONG_REPLY.split())] == LONG_REPLY.split()[: len(heard.split())]
    assert quick.transcript.write.call_args.args[0].verdict == "continued"


def test_whole_reply_is_eventually_spoken(quick) -> None:
    _answer(quick, "explain free will", LONG_REPLY)
    parts = [_spoken(quick)]
    for _ in range(10):
        if not quick._held.pending(time.monotonic()):
            break
        _answer(quick, "go on", "x", source="followup")
        parts.append(_spoken(quick))
    suffix = " There's more to it. Want me to keep going?"
    joined = " ".join(p.removesuffix(suffix) for p in parts)
    assert joined == LONG_REPLY


def test_no_declines_quietly(quick) -> None:
    _answer(quick, "explain free will", LONG_REPLY)
    calls = quick.tts.say_chunked.call_count
    _answer(quick, "no thanks", "x", source="followup")
    assert quick.tts.say_chunked.call_count == calls
    assert not quick._held.pending(time.monotonic())
    assert quick.transcript.write.call_args.args[0].verdict == "declined"


def test_new_question_drops_the_held_rest(quick) -> None:
    _answer(quick, "explain free will", LONG_REPLY)
    _answer(quick, "what's the weather", "Sunny.", source="followup")
    assert _spoken(quick) == "Sunny."
    assert not quick._held.pending(time.monotonic())


def test_yes_with_nothing_held_goes_to_the_agent(quick) -> None:
    _answer(quick, "yes", "Yes to what?")
    assert _spoken(quick) == "Yes to what?"


def test_interrupting_the_first_part_drops_the_rest(quick) -> None:
    _heard(quick, "explain free will")
    reply = quick.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, LONG_REPLY, 1, ""
    quick.tts.say_chunked.return_value.first_audio_ms = 100.0
    original = quick._speak

    def speak_then_mark(text, chunked=False):
        ms = original(text, chunked)
        quick._last_interrupted = True
        return ms

    quick._speak = speak_then_mark
    quick._handle(np.zeros(1600, dtype=np.float32))
    assert not quick._held.pending(time.monotonic())


def test_budget_zero_speaks_everything(quick) -> None:
    quick.cfg = replace(quick.cfg, tts=replace(quick.cfg.tts, spoken_budget_words=0))
    _answer(quick, "explain free will", LONG_REPLY)
    assert _spoken(quick) == LONG_REPLY


# -- _speak: mic handling ------------------------------------------------------


def test_plain_speech_mutes_and_restores_the_mic(quick) -> None:
    quick._speak("hello")
    quick.mic.pause.assert_called_once()
    quick.mic.resume.assert_called_once()


def test_mic_is_restored_even_if_tts_fails(quick) -> None:
    quick.tts.say_safe.side_effect = RuntimeError("piper died")
    with pytest.raises(RuntimeError):
        quick._speak("hello")
    quick.mic.resume.assert_called_once()


def test_with_listener_the_mic_stays_open(quick) -> None:
    listener = MagicMock(triggered=False)
    quick._start_interrupt_listener = lambda text: listener
    quick._speak("A long reply.", chunked=True)
    quick.mic.pause.assert_not_called()
    listener.stop.assert_called_once()
    assert quick.tts.say_chunked.call_args.kwargs["should_stop"] is listener.should_stop


def test_listener_is_stopped_even_if_tts_fails(quick) -> None:
    listener = MagicMock(triggered=False)
    quick._start_interrupt_listener = lambda text: listener
    quick.tts.say_chunked.side_effect = RuntimeError("piper died")
    with pytest.raises(RuntimeError):
        quick._speak("A long reply.", chunked=True)
    listener.stop.assert_called_once()


def test_triggered_listener_marks_the_reply_interrupted(quick) -> None:
    listener = MagicMock(triggered=True)
    quick._start_interrupt_listener = lambda text: listener
    quick._speak("A long reply.", chunked=True)
    assert quick._last_interrupted
    assert quick._bargein_armed.is_set()


def test_reply_containing_the_wake_word_skips_barge_in(assistant) -> None:
    # Measured: Jarvis saying "Jarvis" triggers its own detector at 0.995.
    _with_wake(assistant, barge_in=True)
    assert assistant._start_interrupt_listener("I'm Jarvis, nice to meet you.") is None


def test_detector_is_reset_after_speaking(quick) -> None:
    quick._detector = MagicMock()
    quick._speak("hello")
    quick._detector.reset.assert_called_once()


# -- no spoken cue while the agent works ------------------------------------------


def test_slow_answer_says_nothing_before_the_reply(quick, monkeypatch) -> None:
    """The avatar's thinking colours show the wait; Jarvis no longer says "One moment."."""
    monkeypatch.setattr("homeai.daemon.PROGRESS_AFTER_S", 0.05, raising=False)  # the old cue fired after this
    slow = quick.agent.ask
    reply = slow.return_value
    slow.side_effect = lambda q: (time.sleep(0.3), reply)[1]
    _answer(quick, "what is the tallest tree", "A coast redwood called Hyperion.")
    quick.tts.say_safe.assert_not_called()
    assert _spoken(quick) == "A coast redwood called Hyperion."


# -- worker loop survives failures ---------------------------------------------


def _run_worker(assistant, items, handle) -> list:
    """Run the worker loop over ``items`` and return what _handle saw."""
    seen = []

    def fake_handle(audio, source="wake", preroll=None):
        seen.append(source)
        handle(len(seen))
        if len(seen) == len(items):
            assistant._stop.set()

    assistant._handle = fake_handle
    for item in items:
        assistant._queue.put(item)
    thread = threading.Thread(target=assistant._worker_loop, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "worker loop hung"
    return seen


def test_one_failing_turn_does_not_stop_the_worker(quick) -> None:
    def handle(n):
        if n == 1:
            raise RuntimeError("whisper crashed")

    seen = _run_worker(quick, [(np.zeros(10), "wake", None), (np.zeros(10), "wake", None)], handle)
    assert len(seen) == 2


def test_worker_survives_when_the_error_message_also_fails(quick) -> None:
    # A broken speaker makes both the turn and the apology fail. The worker
    # must still be alive for the next utterance.
    quick.tts.say_safe.side_effect = RuntimeError("speaker unplugged")

    def handle(n):
        if n == 1:
            raise RuntimeError("whisper crashed")

    seen = _run_worker(quick, [(np.zeros(10), "wake", None), (np.zeros(10), "wake", None)], handle)
    assert len(seen) == 2


def test_trailing_fragment_is_not_sent_to_the_agent(quick) -> None:
    """Observed live: overheard 'I will run by the local AI, so there are...'
    produced a 28 s answer continuing the previous topic."""
    from homeai.daemon import MSG_FRAGMENT
    quick.agent.ask.reset_mock()
    _answer(quick, "I will run by the local AI, so there are...", "unused")
    quick.agent.ask.assert_not_called()
    spoken = [c.args[0] for c in quick.tts.say_safe.call_args_list]
    assert spoken == [MSG_FRAGMENT]
    assert not quick._followup_armed.is_set()


def test_trailing_question_still_reaches_the_agent(quick) -> None:
    quick.agent.ask.reset_mock()
    _answer(quick, "what's the weather in...?", "Sunny.")
    quick.agent.ask.assert_called_once()


def test_wake_score_is_recorded_in_the_transcript(quick) -> None:
    quick._last_wake_score = 0.734
    quick.transcript = MagicMock()
    _answer(quick, "capital of france", "Paris.")
    assert quick.transcript.write.call_args.args[0].wake_score == 0.734
    _answer(quick, "and germany", "Berlin.", source="followup")
    assert quick.transcript.write.call_args.args[0].wake_score is None


# -- second-stage wake verification --------------------------------------------
# Field failure 2026-10-03 20:26: openWakeWord fired at 0.924 on room audio,
# Whisper heard "Thank you. You're welcome.", and the agent narrated its own
# reasoning for 27 s. About a dozen false wakes that day, many above 0.85.


def _verified_turn(quick, heard: str, source: str = "wake", preroll=True):
    from homeai.stt import Transcript
    quick.stt.transcribe_audio.return_value = Transcript(ok=True, text=heard)
    quick.agent.ask.reset_mock()
    reply = quick.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "Six.", 1, ""
    quick.tts.say_chunked.return_value.interrupted = False
    quick.tts.say_chunked.return_value.first_audio_ms = 100.0
    quick.transcript = MagicMock()
    pre = np.ones(800, dtype=np.float32) if preroll else None
    quick._handle(np.zeros(1600, dtype=np.float32), source, pre)
    return quick.transcript.write.call_args.args[0]


def test_wake_without_the_wake_word_in_the_audio_is_ignored(quick) -> None:
    turn = _verified_turn(quick, "Thank you. You're welcome.")
    quick.agent.ask.assert_not_called()
    quick.tts.say_safe.assert_not_called()
    quick.tts.say_chunked.assert_not_called()
    assert turn.verdict == "unverified"


def test_verified_wake_sends_the_question_without_the_wake_word(quick) -> None:
    _verified_turn(quick, "Hey Jarvis, what is 3 plus 3?")
    assert quick.agent.ask.call_args.args[0] == "what is 3 plus 3?"
    audio = quick.stt.transcribe_audio.call_args.args[0]
    assert audio.size == 800 + 1600 and audio[:800].all(), "pre-roll must come first"


def test_wake_word_alone_is_silent(quick) -> None:
    turn = _verified_turn(quick, "Hey Jarvis.")
    quick.agent.ask.assert_not_called()
    assert turn.verdict == "wake-only" and turn.total_ms > 0      # early exits are timed too


def test_verification_can_be_disabled(quick) -> None:
    _with_wake(quick, barge_in=False, verify=False)
    _verified_turn(quick, "what is 3 plus 3?")
    quick.agent.ask.assert_called_once()
    assert quick.stt.transcribe_audio.call_args.args[0].size == 1600


def test_followups_are_not_verified(quick) -> None:
    _verified_turn(quick, "I think it is.", source="followup", preroll=False)
    quick.agent.ask.assert_called_once()


@pytest.mark.parametrize("source", ["wake", "followup"])
def test_pleasantry_only_never_reaches_the_agent(quick, source) -> None:
    heard = "Hey Jarvis, thank you." if source == "wake" else "Thank you. You're welcome."
    turn = _verified_turn(quick, heard, source=source, preroll=source == "wake")
    quick.agent.ask.assert_not_called()
    assert turn.verdict == "pleasantry"


@pytest.mark.parametrize("fire_on,expected_frames", [(4, 4), (40, 25)])
def test_wake_loop_queues_the_audio_before_the_trigger(quick, fire_on, expected_frames) -> None:
    """Up to preroll_s (2.0 s = 25 frames) of audio up to and including the trigger."""
    class FiresOnTenth:
        calls = 0

        def detect(self, frame):
            self.calls += 1
            return self.calls == fire_on

        def reset(self):
            pass

    _with_wake(quick, barge_in=False, silence_s=0.05, lead_in_s=5.0)
    quick._detector = FiresOnTenth()
    buf = _streaming(quick, level=0.5)
    t = threading.Thread(target=quick._wake_loop, daemon=True)
    t.start()
    # Two frames per 40 ms poll; keep talking for a while after the wake.
    time.sleep(fire_on * 0.02 + 0.4)
    buf.level = 0.0
    time.sleep(0.3)
    quick._stop.set()
    t.join(timeout=2)
    quick._stop.clear()

    audio, source, preroll = quick._queue.get_nowait()
    assert source == "wake"
    block = quick.cfg.audio.block_size
    assert preroll.size == expected_frames * block


def _closing(quick, model_reply, ok=True, heard="Hey Jarvis, thank you.", **kw):
    from homeai.stt import Transcript
    quick.memory.add("is the universe alive", "Some philosophers think so.")
    quick.stt.transcribe_audio.return_value = Transcript(ok=True, text=heard)
    quick.agent.ask.reset_mock()
    reply = quick.agent.ask.return_value
    reply.ok, reply.text, reply.attempts = ok, model_reply, 1
    reply.error = "" if ok else "agent leaked tool-call markup"
    quick.transcript = MagicMock()
    quick._handle(np.zeros(1600, dtype=np.float32), kw.get("source", "wake"),
                  np.ones(800, dtype=np.float32) if kw.get("source", "wake") == "wake" else None)
    spoken = [c.args[0] for c in quick.tts.say_safe.call_args_list]
    return quick.transcript.write.call_args.args[0], spoken


def test_thanks_mid_conversation_goes_to_the_model_with_the_one_sentence_hint(quick) -> None:
    from homeai.daemon import CLOSING_HINT
    turn, spoken = _closing(quick, "My pleasure, Adam.")
    quick.agent.ask.assert_called_once_with("thank you.", hint=CLOSING_HINT)
    assert spoken == ["My pleasure, Adam."]
    assert turn.verdict == "closing" and not quick._followup_armed.is_set()


def test_monologue_after_thanks_is_cut_to_one_sentence(quick) -> None:
    """Live 2026-10-03: "thank you" produced 23 s more on the previous topic."""
    _, spoken = _closing(quick, "You're welcome! Also, the universe may be alive because "
                                "of fine tuning. Many philosophers agree.")
    assert spoken == ["You're welcome!"]


@pytest.mark.parametrize("model_reply,ok", [
    ("Anything else I can help with?", True),  # would open a follow-up window
    ("", True),
    ("<tool_call>", False),
])
def test_unusable_closing_reply_falls_back(quick, model_reply, ok) -> None:
    _, spoken = _closing(quick, model_reply, ok=ok)
    assert spoken == ["You're welcome."]
    assert not quick._followup_armed.is_set()


def test_followup_goodbye_mid_conversation_goes_to_the_model(quick) -> None:
    _, spoken = _closing(quick, "Goodnight, sleep well.", heard="Bye bye.", source="followup")
    quick.agent.ask.assert_called_once()
    assert spoken == ["Goodnight, sleep well."]


def test_okay_mid_conversation_is_quiet(quick) -> None:
    quick.agent.ask.reset_mock()
    quick.memory.add("is the universe alive", "Some philosophers think so.")
    turn = _verified_turn(quick, "Okay.", source="followup", preroll=False)
    quick.agent.ask.assert_not_called()
    quick.tts.say_safe.assert_not_called()
    assert turn.verdict == "pleasantry"


def test_thanks_out_of_nowhere_is_quiet(quick) -> None:
    turn = _verified_turn(quick, "Hey Jarvis, thank you.")
    quick.tts.say_safe.assert_not_called()
    quick.agent.ask.assert_not_called()
    assert turn.verdict == "pleasantry"


def test_whisper_hallucination_is_dropped_even_mid_conversation(quick) -> None:
    quick.memory.add("is the universe alive", "Some philosophers think so.")
    turn = _verified_turn(quick, "Thanks for watching!", source="followup", preroll=False)
    quick.agent.ask.assert_not_called()
    assert turn.verdict == "pleasantry"


# -- speaker recognition ------------------------------------------------------

def _unit(*xs):
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


ADAM, BETH, STRANGER = _unit(1, 0, 0), _unit(0, 1, 0), _unit(0, 0, 1)


@pytest.fixture
def voiced(quick, tmp_path, monkeypatch):
    """quick, with speaker-id on: Adam and Beth enrolled, embeddings scripted."""
    from homeai.config import SpeakerConfig
    from homeai.voice_id import VoiceId
    v = VoiceId(SpeakerConfig(enabled=True, registry_path=tmp_path / "speakers.json"))
    v.registry.add("Adam", ADAM)
    v.registry.add("Beth", BETH)
    quick.voiced_next = ADAM
    monkeypatch.setattr(v.embedder, "embed", lambda audio, trim=True: quick.voiced_next)
    quick.voice_id = v
    return quick


def _speak_as(q, emb, heard, source="wake", seconds=1.0):
    from homeai.stt import Transcript
    q.voiced_next = emb
    q.stt.transcribe_audio.return_value = Transcript(ok=True, text=heard)
    q.agent.ask.reset_mock()
    q.tts.say_safe.reset_mock()
    reply = q.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "Six.", 1, ""
    q.tts.say_chunked.return_value.interrupted = False
    q.tts.say_chunked.return_value.first_audio_ms = 100.0
    q.transcript = MagicMock()
    q._followup_armed.clear()
    t = np.arange(int(seconds * 16000)) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    q._handle(audio, source, np.zeros(800, dtype=np.float32) if source == "wake" else None)
    spoken = [c.args[0] for c in q.tts.say_safe.call_args_list]
    return q.transcript.write.call_args.args[0], spoken


def test_recognised_speaker_is_logged_and_owns_the_conversation(voiced) -> None:
    turn, _ = _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    voiced.agent.ask.assert_called_once()
    assert turn.speaker == "Adam" and turn.speaker_score == pytest.approx(1.0)
    assert voiced.memory.speaker == "Adam"


def test_unknown_speaker_still_gets_an_answer(voiced) -> None:
    turn, _ = _speak_as(voiced, STRANGER, "Hey Jarvis, what is two plus four?")
    voiced.agent.ask.assert_called_once()
    assert turn.speaker is None and turn.verdict == "allow"


def test_followup_from_another_voice_is_ignored(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    voiced.memory.add("what is two plus four", "Six. Anything else?")
    turn, spoken = _speak_as(voiced, BETH, "Mum, where are my shoes?", source="followup")
    voiced.agent.ask.assert_not_called()
    assert turn.verdict == "other-speaker" and spoken == []


@pytest.mark.parametrize("emb", [BETH, STRANGER, _unit(0.1, 0.2, 0.97)], ids=["known", "stranger", "far"])
def test_bargein_from_anyone_but_the_owner_is_ignored(voiced, emb) -> None:
    # 2026-11-07: background talk captured after "Jarvis" interrupted a reply was answered.
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    turn, spoken = _speak_as(voiced, emb, "When I had the studio I worked at the resort.", source="bargein")
    voiced.agent.ask.assert_not_called()
    assert turn.verdict == "other-speaker" and spoken == []


@pytest.mark.parametrize("score", [0.29, 0.39, 0.42])
def test_bargein_from_the_owner_below_the_id_line_is_still_answered(voiced, score) -> None:
    # Adam's first art session: his own barge-ins scored 0.29-0.45 and the strict gate ignored them.
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    adam_ish = _unit(score, 0, (1 - score ** 2) ** 0.5)
    turn, _ = _speak_as(voiced, adam_ish, "are we in art mode right now?", source="bargein")
    voiced.agent.ask.assert_called_once()


def test_bargein_from_the_owner_is_answered(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    turn, _ = _speak_as(voiced, ADAM, "and times two?", source="bargein")
    voiced.agent.ask.assert_called_once()
    assert turn.verdict == "allow"


def test_bargein_stop_is_a_dismissal_even_unrecognised(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    turn, spoken = _speak_as(voiced, None, "Stop.", source="bargein", seconds=0.3)
    voiced.agent.ask.assert_not_called()
    assert turn.verdict == "dismissed" and spoken == []


def test_bargein_with_no_known_owner_is_answered(voiced) -> None:
    turn, _ = _speak_as(voiced, STRANGER, "what is two plus four?", source="bargein")
    voiced.agent.ask.assert_called_once()


def test_followup_from_the_same_voice_is_answered(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    _speak_as(voiced, _unit(0.9, 0.1, 0.1), "and times two?", source="followup")
    voiced.agent.ask.assert_called_once()


def test_who_am_i(voiced) -> None:
    turn, spoken = _speak_as(voiced, ADAM, "Hey Jarvis, who am I?")
    voiced.agent.ask.assert_not_called()
    assert spoken == ["You sound like Adam."] and turn.verdict == "voice-who"
    _, spoken = _speak_as(voiced, STRANGER, "Hey Jarvis, who am I?")
    assert spoken == ["I'm not sure who you are."]


def test_enrolment_by_voice(voiced, monkeypatch) -> None:
    import homeai.voice_id as vid
    monkeypatch.setattr(vid, "ENROL_TARGET_SPEECH_S", 7.0)
    carl = _unit(1, 1, 1)
    _, spoken = _speak_as(voiced, carl, "Hey Jarvis, remember my voice as Carl.", seconds=2.0)
    assert spoken == [vid.MSG_ENROL_HOW.format(name="Carl")] and voiced._followup_armed.is_set()
    _, spoken = _speak_as(voiced, carl, "I'll just talk.", source="followup", seconds=1.0)
    assert spoken == [vid.MSG_ENROL_TALK] and voiced._followup_armed.is_set()
    turn, spoken = _speak_as(voiced, carl, "I had a busy day.", source="followup", seconds=2.0)
    assert spoken == [vid.MSG_ENROL_MORE] and voiced._followup_armed.is_set()
    assert turn.verdict == "enrolling"
    _, spoken = _speak_as(voiced, carl, "Lots of meetings.", source="followup", seconds=3.0)
    assert spoken == ["Got it. I'll know your voice now, Carl."]
    assert not voiced._followup_armed.is_set()
    voiced.agent.ask.assert_not_called()
    assert voiced.voice_id.registry.get("Carl") is not None
    assert "Carl" in voiced.voice_id.registry.path.read_text()


@pytest.mark.parametrize("said", ["register me", "register my voice", "create a profile for me",
                                  "can you make me a voice profile"])
def test_other_ways_to_ask_for_enrolment(voiced, said) -> None:
    import homeai.voice_id as vid
    _, spoken = _speak_as(voiced, _unit(1, 1, 1), f"Hey Jarvis, {said}.")
    assert spoken == [vid.MSG_ENROL_NO_NAME] and voiced._enrolment.stage == "name"
    voiced.agent.ask.assert_not_called()


def test_enrolment_by_reading_a_script_on_the_screen(voiced, monkeypatch) -> None:
    import homeai.voice_id as vid
    monkeypatch.setattr(vid, "ENROL_TARGET_SPEECH_S", 6.0)
    published = []
    monkeypatch.setattr(voiced.presence, "publish", lambda etype, data: published.append((etype, data)))
    carl = _unit(1, 1, 1)
    _speak_as(voiced, carl, "Hey Jarvis, register me as Carl.", seconds=1.0)
    _, spoken = _speak_as(voiced, carl, "Put something on the screen.", source="followup", seconds=1.0)
    assert spoken == [vid.MSG_ENROL_READ] and ("script", {"text": vid.ENROL_SCRIPT}) in published
    _, spoken = _speak_as(voiced, carl, "Hey Jarvis, what's the weather like.", source="followup", seconds=2.0)
    assert spoken == [vid.MSG_ENROL_READ_MORE]
    _, spoken = _speak_as(voiced, carl, "My favourite colours are blue.", source="followup", seconds=3.0)
    assert spoken == ["Got it. I'll know your voice now, Carl."]
    assert [d for t, d in published if t == "script"][-1] == {"text": ""}, "the script is cleared when done"
    assert voiced.voice_id.registry.get("Carl").source == "asked"


def test_abandoned_reading_clears_the_script(voiced, monkeypatch) -> None:
    published = []
    monkeypatch.setattr(voiced.presence, "publish", lambda etype, data: published.append((etype, data)))
    _speak_as(voiced, _unit(1, 1, 1), "Hey Jarvis, register me as Carl.")
    _speak_as(voiced, _unit(1, 1, 1), "I'd rather read.", source="followup")
    _speak_as(voiced, _unit(1, 1, 1), "Hey Jarvis, what is two plus four?")
    assert voiced._enrolment is None and [d for t, d in published if t == "script"][-1] == {"text": ""}


def test_another_voice_cannot_take_an_existing_name(voiced) -> None:
    import homeai.voice_id as vid
    _, spoken = _speak_as(voiced, STRANGER, "Hey Jarvis, register my voice as Adam.")
    assert spoken == [vid.MSG_ENROL_TAKEN.format(name="Adam")] and voiced._enrolment is None
    _speak_as(voiced, STRANGER, "Hey Jarvis, register me.")
    _, spoken = _speak_as(voiced, STRANGER, "Adam.", source="followup")
    assert spoken == [vid.MSG_ENROL_TAKEN.format(name="Adam")]
    assert voiced.voice_id.registry.get("Adam").embedding.tolist() == pytest.approx(ADAM.tolist())


def test_adam_with_a_weak_profile_can_still_re_enrol(voiced) -> None:
    import homeai.voice_id as vid
    weak_adam = _unit(0.4, 0, 0.92)                 # closest to Adam, below the threshold, not someone else
    _, spoken = _speak_as(voiced, weak_adam, "Hey Jarvis, re-enroll my voice, Adam.")
    assert spoken == [vid.MSG_ENROL_HOW.format(name="Adam")]


def test_adam_can_re_enrol_himself(voiced) -> None:
    import homeai.voice_id as vid
    _, spoken = _speak_as(voiced, ADAM, "Hey Jarvis, remember my voice as Adam.")
    assert spoken == [vid.MSG_ENROL_HOW.format(name="Adam")]


def test_enrolment_is_abandoned_by_a_new_wake_turn(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, remember my voice as Adam.")
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    voiced.agent.ask.assert_called_once()
    assert voiced._enrolment is None


def test_enrolment_without_a_name_asks_for_one(voiced, monkeypatch) -> None:
    import homeai.voice_id as vid
    monkeypatch.setattr(vid, "ENROL_TARGET_SPEECH_S", 4.0)
    _, spoken = _speak_as(voiced, ADAM, "Hey Jarvis, remember my voice.", seconds=1.0)
    assert spoken == ["Sure. What name should I remember you by?"]
    assert voiced._followup_armed.is_set()
    _, spoken = _speak_as(voiced, ADAM, "It's Adam.", source="followup", seconds=1.0)
    assert spoken[0].startswith("Okay, Adam.") and voiced._enrolment.name == "Adam"
    _speak_as(voiced, ADAM, "Talking is fine.", source="followup", seconds=1.0)
    _, spoken = _speak_as(voiced, ADAM, "Busy day today.", source="followup", seconds=3.0)
    assert spoken == ["Got it. I'll know your voice now, Adam."]


def test_enrolment_gives_up_if_the_answer_has_no_name(voiced) -> None:
    _speak_as(voiced, ADAM, "Hey Jarvis, remember my voice.")
    _, spoken = _speak_as(voiced, ADAM, "I don't know.", source="followup")
    assert spoken[0].startswith("Sorry, I didn't catch a name")
    assert voiced._enrolment is None and not voiced._followup_armed.is_set()


def test_forget_my_voice(voiced) -> None:
    _, spoken = _speak_as(voiced, BETH, "Hey Jarvis, forget my voice.")
    assert spoken == ["Okay, Beth. I've forgotten your voice."]
    assert voiced.voice_id.registry.names() == ["Adam"]


def test_voice_commands_when_speaker_id_is_off(quick) -> None:
    assert quick.voice_id is None
    turn = _verified_turn(quick, "Hey Jarvis, remember my voice as Adam.")
    assert turn.reply == "Voice recognition is turned off."
    quick.agent.ask.assert_not_called()
    _verified_turn(quick, "Hey Jarvis, who am I?")
    quick.agent.ask.assert_called_once()


def test_identification_failure_never_loses_the_turn(voiced, monkeypatch) -> None:
    def boom(audio, trim=True):
        raise RuntimeError("onnx exploded")
    monkeypatch.setattr(voiced.voice_id.embedder, "embed", boom)
    turn, _ = _speak_as(voiced, None, "Hey Jarvis, what is two plus four?")
    voiced.agent.ask.assert_called_once()
    assert turn.speaker is None


def test_missing_speaker_model_turns_speaker_id_off(quick, tmp_path) -> None:
    from homeai.config import SpeakerConfig
    from homeai.voice_id import VoiceId
    quick.voice_id = VoiceId(SpeakerConfig(enabled=True, model_path=tmp_path / "x.onnx",
                                           registry_path=tmp_path / "s.json"))
    quick._start_voice_id()
    assert quick.voice_id is None


def test_goodnight_is_answered_even_without_a_conversation(quick) -> None:
    quick.memory.clear() if hasattr(quick.memory, "clear") else None
    _, spoken = _closing(quick, "Sleep well, Adam.", heard="Hey Jarvis, good night.")
    assert spoken == ["Sleep well, Adam."]


class TestMicStall:
    def _assistant(self):
        from homeai.config import Config
        from homeai.daemon import VoiceAssistant

        return VoiceAssistant(Config())

    def test_giving_up_ends_the_run_with_a_failure_so_systemd_restarts_it(self, monkeypatch) -> None:
        import homeai.daemon as daemon

        va = self._assistant()
        started = []
        monkeypatch.setattr(va, "start", lambda: True)
        monkeypatch.setattr(va, "stop", lambda: None)
        timer = _NoTimer()
        monkeypatch.setattr(daemon.threading, "Timer", lambda *a: started.append(a) or timer)
        monkeypatch.setattr(daemon.signal, "signal", lambda *a: None)
        va._mic_gave_up()
        assert va.run_forever() == 1
        assert started == [(daemon.FORCED_EXIT_S, daemon.os._exit, (1,))]
        assert timer.running and timer.daemon

    def test_a_clean_stop_exits_zero(self, monkeypatch) -> None:
        import homeai.daemon as daemon

        va = self._assistant()
        monkeypatch.setattr(va, "start", lambda: True)
        monkeypatch.setattr(va, "stop", lambda: None)
        monkeypatch.setattr(daemon.signal, "signal", lambda *a: None)
        va._stop.set()
        assert va.run_forever() == 0

    def test_shutdown_stops_the_watchdog_before_the_microphone(self, monkeypatch) -> None:
        va = self._assistant()
        order = []
        monkeypatch.setattr(va.mic_watchdog, "stop", lambda: order.append("watchdog"))
        monkeypatch.setattr(va.mic, "stop", lambda: order.append("mic"))
        monkeypatch.setattr(va.presence, "stop", lambda: None)
        va.stop()
        assert order == ["watchdog", "mic"]

    def test_starting_the_microphone_starts_the_watchdog(self, monkeypatch) -> None:
        va = self._assistant()
        started = []
        monkeypatch.setattr(va, "preflight", lambda: [])
        monkeypatch.setattr(va.mic, "start", lambda: (False, "stop here"))
        monkeypatch.setattr(va.mic_watchdog, "start", lambda: started.append(True))
        assert va.start() is False and not started     # no microphone, nothing to watch
        monkeypatch.setattr(va.mic, "start", lambda: (True, ""))
        monkeypatch.setattr("homeai.daemon.build_detector", lambda cfg: (_ for _ in ()).throw(RuntimeError("enough")))
        with pytest.raises(RuntimeError):
            va.start()
        assert started == [True]


class _NoTimer:
    daemon = False
    running = False

    def start(self) -> None:
        self.running = True


# -- offering a profile to an unknown voice ------------------------------------

KID = _unit(0.1, 0.1, 1)        # nobody enrolled is close (Adam/Beth score ~0.1)


def _three_turns(voiced, emb=KID):
    for _ in range(3):
        turn, _ = _speak_as(voiced, emb, "Hey Jarvis, what is two plus four?", seconds=3.0)
    return [turn.reply]


def test_an_unknown_voice_that_keeps_talking_is_asked_its_name(voiced) -> None:
    import homeai.voice_id as vid
    spoken = _three_turns(voiced)
    assert spoken == [f"Six. {vid.MSG_OFFER}"] and voiced._followup_armed.is_set()
    _, spoken = _speak_as(voiced, KID, "I'm Lily.", source="followup", seconds=1.0)
    assert spoken == ["Nice to meet you, Lily. I'll know your voice now."]
    profile = voiced.voice_id.registry.get("Lily")
    assert profile is not None and profile.source == "offered" and profile.created_at > 0


def test_two_turns_are_not_enough_to_ask(voiced) -> None:
    for _ in range(2):
        turn, _ = _speak_as(voiced, KID, "Hey Jarvis, what is two plus four?", seconds=6.0)
    assert turn.reply == "Six."


def test_a_declined_offer_is_not_asked_again(voiced) -> None:
    import homeai.voice_id as vid
    _three_turns(voiced)
    _, spoken = _speak_as(voiced, KID, "No thanks.", source="followup")
    assert spoken == [vid.MSG_OFFER_DECLINED] and voiced.voice_id.registry.names() == ["Adam", "Beth"]
    assert _three_turns(voiced) == ["Six."]


def test_the_name_must_come_from_the_voice_that_was_asked(voiced) -> None:
    _three_turns(voiced)
    _speak_as(voiced, _unit(1, -1, 0.2), "I'm Sam.", source="followup")
    assert voiced.voice_id.registry.get("Sam") is None and voiced._enrolment is None


def test_known_voices_are_never_pooled(voiced) -> None:
    for _ in range(4):
        turn, _ = _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?", seconds=4.0)
    assert turn.reply == "Six." and voiced._strangers.voices == []


def test_a_near_miss_of_a_known_voice_is_not_pooled(voiced) -> None:
    near_adam = _unit(1, 0, 2.5)          # unknown (0.37), but close to Adam: probably Adam on a bad day
    for _ in range(4):
        turn, _ = _speak_as(voiced, near_adam, "Hey Jarvis, what is two plus four?", seconds=4.0)
    assert turn.reply == "Six." and voiced._strangers.voices == []


def test_no_offer_after_a_reply_that_asks_a_question(voiced) -> None:
    from types import SimpleNamespace
    voiced.agent.ask.side_effect = lambda *a, **k: SimpleNamespace(
        ok=True, text="Six. Do you want me to show the working?", attempts=1, error="")
    for _ in range(3):
        turn, _ = _speak_as(voiced, KID, "Hey Jarvis, what is two plus four?", seconds=3.0)
    assert turn.reply.endswith("working?") and voiced._enrolment is None


# -- status update -------------------------------------------------------------

def test_status_update_is_spoken_without_the_agent(voiced) -> None:
    from tests.test_status_update import FakeStatus
    voiced.status = FakeStatus("No news. It's 61 degrees.")
    turn, spoken = _speak_as(voiced, ADAM, "Hey Jarvis, status update.")
    voiced.agent.ask.assert_not_called()
    assert spoken == ["No news. It's 61 degrees."] and turn.verdict == "status"
    assert voiced.status.seen == [("status update.", "Adam")]


def test_other_talk_passes_the_status_check(voiced) -> None:
    from tests.test_status_update import FakeStatus
    voiced.status = FakeStatus(None)
    _speak_as(voiced, ADAM, "Hey Jarvis, what is two plus four?")
    voiced.agent.ask.assert_called_once()


def test_status_update_crash_is_spoken(voiced) -> None:
    from tests.test_status_update import FakeStatus
    voiced.status = FakeStatus(RuntimeError("boom"))
    _, spoken = _speak_as(voiced, ADAM, "Hey Jarvis, status update.")
    assert spoken == ["Sorry, I couldn't put the status update together."]
    voiced.agent.ask.assert_not_called()


def test_status_update_gets_the_memory_database_for_login_alerts(assistant, monkeypatch) -> None:
    from homeai import status_update
    seen = []
    monkeypatch.setattr(status_update, "build", lambda *a, **kw: seen.append(a) or object())
    import dataclasses
    assistant._start_status()                                   # memory off in tests: no login check
    on = dataclasses.replace(assistant.cfg.memory, enabled=True, dsn="dbname=x")
    assistant.cfg = dataclasses.replace(assistant.cfg, memory=on)
    assistant._start_status()
    assert [a[-1] for a in seen] == [None, "dbname=x"]


def test_start_adopts_art_mode_left_on(assistant, monkeypatch) -> None:
    calls = []
    assistant.art = type("A", (), {"adopt": lambda self: calls.append("adopt")})()
    for name in ("_start_voice_id", "_start_home", "_start_status"):
        monkeypatch.setattr(assistant, name, lambda: None)
    assistant._start_services()
    assert calls == ["adopt"]


def test_start_runs_the_art_clips_prune(assistant, monkeypatch) -> None:
    """Week-old art-mode recordings are deleted even if art mode is never used again (Adam 2026-11-13)."""
    started = []
    for name in ("_start_voice_id", "_start_home", "_start_status"):
        monkeypatch.setattr(assistant, name, lambda: None)
    monkeypatch.setattr(assistant, "_prune_art_clips", lambda: started.append("prune"))
    assistant.art = None
    assistant._start_services()
    from tests.test_avatar_bus import wait_until
    assert wait_until(lambda: started == ["prune"])


def test_listen_probe_is_off_unless_a_date_is_set(assistant, monkeypatch) -> None:
    """Interactive mode step 0 records the room: only while HOMEAI_LISTEN_PROBE_UNTIL is set and not past."""
    import dataclasses
    from homeai import listen_probe
    started = []
    monkeypatch.setattr(listen_probe.ListenProbe, "run", lambda self, stop, shown=None: started.append(self.until))
    assistant._start_listen_probe()
    for until in ("2000-01-01", "2999-01-01"):
        assistant.cfg = dataclasses.replace(
            assistant.cfg, interactive=dataclasses.replace(assistant.cfg.interactive, probe_until=until))
        assistant._start_listen_probe()
    from tests.test_avatar_bus import wait_until
    assert wait_until(lambda: started == ["2999-01-01"])


def test_listen_probe_clips_are_pruned_even_after_the_probe_ended(assistant) -> None:
    """The probe prunes only while on; the daemon's prune loop keeps the 30-day promise afterwards."""
    import os
    import time as _time
    from homeai import listen_probe
    listen_probe.DIR.mkdir(parents=True)
    old = listen_probe.DIR / "old.wav"
    old.write_bytes(b"x")
    os.utime(old, (_time.time() - 31 * 86400,) * 2)
    assistant._stop.set()
    assistant._prune_art_clips()
    assert not old.exists()


def test_show_recording_tells_the_avatar(assistant, monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(assistant.presence, "publish", lambda etype, data: sent.append((etype, data["on"])))
    assistant._show_recording(True)
    assistant._show_recording(False)
    assert sent == [("recording", True), ("recording", False)]


def test_listen_state_reports_what_jarvis_was_doing(assistant) -> None:
    assert set(assistant._listen_state()) == {"jarvis_speaking", "mic_paused", "art_active"}


# -- text typed in the art features window (ART_FEATURES_PLAN F6) ----------------

class FakeArt:
    def __init__(self, active=True, owner="Ani", reply="Drawing it now."):
        self.active, self.owner, self.reply, self.seen = active, owner, reply, []

    def handle(self, text, speaker, other=False):
        self.seen.append((text, speaker, other))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def typed(assistant, art, *texts):
    published = []
    assistant.art = art
    assistant.presence = SimpleNamespace(publish=lambda t, d: published.append((t, d)), state=lambda *a, **k: None)
    for text in texts:
        assistant._handle_typed(text)
    return published


def test_typed_text_changes_the_picture_as_the_session_owner_and_is_shown_not_spoken(assistant) -> None:
    from homeai import daemon as D
    art = FakeArt()
    assistant.agent.ask = MagicMock()
    published = typed(assistant, art, "a red dragon")
    assert art.seen == [("a red dragon", "Ani", False)]                 # the owner's rules (Ani: kid-safe)
    assert published == [("typed_reply", {"text": "Drawing it now."})]
    assistant.tts.say.assert_not_called()
    assistant.agent.ask.assert_not_called()
    assert D.TYPED_MAX == 500


def test_typed_text_outside_art_mode_does_nothing_but_say_so(assistant) -> None:
    from homeai import daemon as D
    art = FakeArt(active=False)
    assert typed(assistant, art, "a red dragon") == [("typed_reply", {"text": D.MSG_TYPED_ART_OFF})]
    assert art.seen == []
    assert typed(assistant, None, "x") == [("typed_reply", {"text": D.MSG_TYPED_ART_OFF})]


def test_typed_text_that_is_not_about_the_picture_never_reaches_jarvis(assistant) -> None:
    from homeai import daemon as D
    assistant.agent.ask = MagicMock()
    assert typed(assistant, FakeArt(reply=None), "turn off the lights") == [
        ("typed_reply", {"text": D.MSG_TYPED_NOT_ART})]
    assistant.agent.ask.assert_not_called()


def test_a_crash_on_typed_text_is_shown(assistant) -> None:
    published = typed(assistant, FakeArt(reply=RuntimeError("boom")), "x")
    assert published == [("typed_reply", {"text": "Something went wrong in art mode."})]


def test_bus_messages_are_checked_before_queueing(assistant, monkeypatch) -> None:
    from homeai import daemon as D
    now = [100.0]
    monkeypatch.setattr(D.time, "monotonic", lambda: now[0])
    on = assistant._on_bus_message
    on({"type": "typed", "data": {"text": "  a   red dragon "}})
    on({"type": "typed", "data": {"text": "too soon"}})                      # inside TYPED_MIN_GAP_S
    now[0] += 1
    on({"type": "typed", "data": {"text": "x" * 501}})                       # too long
    on({"type": "typed", "data": {"text": 7}})
    on({"type": "typed", "data": {"text": "   "}})
    on({"type": "caption", "data": {"text": "spoof"}})
    on({"type": "typed", "data": {"text": "make it blue"}})
    got = [assistant._typed.get_nowait() for _ in range(assistant._typed.qsize())]
    assert got == ["a red dragon", "make it blue"]


def test_the_typed_worker_runs_until_stop(assistant) -> None:
    seen = []
    assistant._handle_typed = seen.append
    t = threading.Thread(target=assistant._typed_loop, daemon=True)
    t.start()
    assistant._typed.put("a red dragon")
    deadline = time.monotonic() + 2
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assistant._stop.set()
    t.join(timeout=2)
    assert seen == ["a red dragon"] and not t.is_alive()


def test_the_bus_hands_messages_to_the_daemon() -> None:
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
         patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"), \
         patch("homeai.daemon.Presence") as presence:
        from homeai.daemon import VoiceAssistant
        va = VoiceAssistant(Config())
    assert presence.call_args.kwargs["on_message"] == va._on_bus_message


def test_the_typed_worker_is_started_with_jarvis() -> None:
    import inspect

    from homeai.daemon import VoiceAssistant
    assert '(self._typed_loop, "typed")' in inspect.getsource(VoiceAssistant.start)
