# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Away mode's sensors and voice flow inside Jarvis (homeai/away_watch.py, homeai/daemon.py; plan step 2)."""
from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from homeai import away as A
from homeai import away_watch as W
from homeai.config import Config
from homeai.speaker import Identification


def motion(eid, name, state):
    return {"entity_id": eid, "state": state, "attributes": {"device_class": "motion", "friendly_name": name}}


def ring(state):
    return {"entity_id": "event.front_door_motion", "state": state,
            "attributes": {"device_class": "motion", "attribution": "Data provided by Ring.com"}}


def smoke(state):
    return {"entity_id": "binary_sensor.hall_smoke", "state": state,
            "attributes": {"device_class": "smoke", "friendly_name": "Hall Smoke"}}


def test_rooms_and_kinds():
    assert W.room(motion("binary_sensor.ani_s_echo_motion", "Ani's Echo Motion", "on")) == "Ani's Echo"
    assert W.classify(ring("x")) == "front_door" and W.classify(smoke("on")) == "smoke"
    assert W.classify({"entity_id": "light.kitchen", "state": "on", "attributes": {}}) is None
    assert W.classify({"entity_id": "event.other", "state": "x", "attributes": {"device_class": "motion"}}) is None


def test_sensors_report_edges_after_a_baseline():
    s = W.Sensors()
    base = [motion("binary_sensor.b", "Basement Echo Motion", "off"), ring("t1"), smoke("off")]
    assert s.poll(base, 0) == []                                              # baseline only
    assert s.poll(base, 5) == []
    now = [motion("binary_sensor.b", "Basement Echo Motion", "on"), ring("t2"), smoke("on")]
    got = {(e.kind, e.source) for e in s.poll(now, 10)}
    assert got == {("motion", "Basement Echo"), ("front_door", "the front door"), ("smoke", "Hall Smoke")}
    assert s.poll(now, 15) == []                                              # still on: not a new edge
    off = [motion("binary_sensor.b", "Basement Echo Motion", "unavailable"), ring("t2"), smoke("off")]
    assert s.poll(off, 20) == []


def test_someone_home_ignores_jarvis_own_room():
    states = [motion("binary_sensor.a", "Adam's Bedroom Motion", "on"), motion("binary_sensor.b", "Basement Motion", "on"),
              motion("binary_sensor.c", "Izzy's Echo Motion", "off")]
    assert W.rooms_with_motion(states, ("Adam's Bedroom",)) == ["Basement"]
    assert W.rooms_with_motion(states) == ["Adam's Bedroom", "Basement"]


def test_state_survives_a_restart(tmp_path):
    a = A.Away()
    a.arm(0, False)
    a.tick(A.ARM_DELAY_S)
    A.save_state(a, tmp_path / "s.json")
    assert A.load_state(tmp_path / "s.json").state == "armed"
    a.state = "alert"
    A.save_state(a, tmp_path / "s.json")
    assert A.load_state(tmp_path / "s.json").state == "armed"
    assert A.load_state(tmp_path / "missing.json").state == "home"


def test_adam_can_cancel_while_arming_without_the_pin():
    a = A.Away()
    a.arm(0, False)
    assert a.disarm(False, True, 10) == ("OK, away mode cancelled.", None) and a.state == "home"
    a.arm(0, False)
    assert a.disarm(False, False, 10)[0] == "That's not right." and a.state == "arming"


# --- inside Jarvis ----------------------------------------------------------------------------------------------

@pytest.fixture
def va(tmp_path, monkeypatch):
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    monkeypatch.setattr(A, "PIN_PATH", tmp_path / "pin.json")
    monkeypatch.setattr(A, "STATE_PATH", tmp_path / "away.json")
    monkeypatch.setattr(A.set_pin, "__defaults__", (tmp_path / "pin.json",))
    monkeypatch.setattr(A.check_pin, "__defaults__", (tmp_path / "pin.json",))
    monkeypatch.setattr(A.has_pin, "__defaults__", (tmp_path / "pin.json",))
    monkeypatch.setattr(A.save_state, "__defaults__", (tmp_path / "away.json",))
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
            patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant
        a = VoiceAssistant(Config())
    a.cfg = replace(a.cfg, wake=replace(a.cfg.wake, barge_in=False, verify=False))
    a.home = MagicMock()
    a.home.client.states.return_value = []
    a.home.notify_phones.return_value = 0
    a.away = A.Away()
    a.voice_id = MagicMock()
    a.voice_id.is_someone_else.return_value = (False, None)
    return a


def say(a, text, who="Adam", source="wake"):
    ident = Identification(who, 0.7, who, 0.3) if who else Identification(None, 0.2, "Adam", 0.0)
    r = a.stt.transcribe_audio.return_value
    r.ok, r.text, r.error = True, text, ""
    a._followup_armed.clear()
    with patch.object(a, "_identify", return_value=(ident, None)):
        a._handle(np.zeros(16000, dtype=np.float32), source)
    return a.transcript.write.call_args.args[0]


def armed_va(va):
    A.set_pin("2468")
    assert say(va, "I'm leaving.").reply == "Away mode in 2 minutes."
    va._away_tick(va.away.arming_since + A.ARM_DELAY_S)
    assert va.away.state == "armed"
    return va


def test_arming_needs_adam_and_a_pin(va):
    assert say(va, "I'm leaving.", who="Ani").reply.startswith("Only Adam can turn on away mode")
    assert say(va, "I'm leaving.").reply.startswith("Set a PIN first")
    assert va.away.state == "home"


def test_someone_home_is_named(va):
    A.set_pin("2468")
    va.home.client.states.return_value = [motion("binary_sensor.b", "Basement Echo Motion", "on")]
    reply = say(va, "I'm leaving.").reply
    assert reply == "Someone still seems to be home: motion in Basement Echo. Say arm anyway to arm it."
    assert say(va, "Arm it anyway.").reply == "Away mode in 2 minutes." and va.away.state == "arming"


def test_while_armed_a_voice_gets_only_the_pin_prompt_and_two_wrong_pins_alert(va):
    armed_va(va)
    t = say(va, "What's the weather?", who=None)
    assert t.reply == "Away mode is on. Say the PIN." and va._followup_armed.is_set()
    va.agent.ask.assert_not_called()
    assert say(va, "one one one one", who=None).reply == "That's not right."
    say(va, "two two two two", who=None)
    assert va.away.state == "alert"
    va.home.notify_phones.assert_called()
    assert "Wrong PIN twice" in va.home.notify_phones.call_args.args[0]


def test_adam_with_the_pin_disarms(va):
    armed_va(va)
    assert say(va, "I'm home.").reply == "Say the PIN."
    assert say(va, "two four six eight").reply == "Away mode is off. Welcome home."
    assert A.load_state(A.STATE_PATH).state == "home"


def test_the_right_pin_in_the_wrong_voice_does_not_disarm(va):
    armed_va(va)
    assert say(va, "two four six eight", who=None).reply == "That's not right." and va.away.state == "armed"


def test_sensor_signals_alert_and_an_arrival_is_asked_for_the_pin(va):
    armed_va(va)
    t0 = va.away.armed_at
    va.home.client.states.return_value = [motion("binary_sensor.b", "Basement Motion", "off"), ring("t1"),
                                          motion("binary_sensor.c", "Izzy's Motion", "off")]
    va._away_tick(t0 + 5)                                                    # baseline
    va.home.client.states.return_value = [motion("binary_sensor.b", "Basement Motion", "off"), ring("t2"),
                                          motion("binary_sensor.c", "Izzy's Motion", "off")]
    va._away_tick(t0 + 10)
    assert va._queue.get_nowait() == (None, "say", "Away mode is on. Say the PIN.")
    va.home.client.states.return_value = [motion("binary_sensor.b", "Basement Motion", "on"), ring("t2"),
                                          motion("binary_sensor.c", "Izzy's Motion", "off")]
    va._away_tick(t0 + 20)
    assert va.away.state == "alert" and "Basement" in va.home.notify_phones.call_args.args[0]


def test_away_phrases_when_home_fall_through_to_normal_answers(va):
    reply = va.agent.ask.return_value
    reply.ok, reply.text, reply.attempts, reply.error = True, "Welcome back!", 1, ""
    assert say(va, "I'm home!").verdict != "away"
