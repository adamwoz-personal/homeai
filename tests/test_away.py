# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Away mode states, scoring and PIN (homeai/away.py, plans/SECURITY_MODE_PLAN.md steps 1-2)."""
from __future__ import annotations

import os
import stat

import pytest

from homeai import away as A


def armed(t=0.0):
    a = A.Away()
    a.arm(t, someone_home=False)
    a.tick(t + A.ARM_DELAY_S)
    assert a.state == "armed"
    return a


def ev(kind, source, at):
    return A.Event(kind, source, at)


def test_arming_waits_two_minutes_and_ignores_signals_meanwhile():
    a = A.Away()
    assert a.arm(0, someone_home=False) == "Away mode in 2 minutes."
    assert a.event(ev("motion", "hall", 10)) == (None, None) and a.state == "arming"
    assert a.event(ev("glass", "kitchen", 11)) == (None, None) and a.state == "arming"   # nothing counts yet
    assert a.log == []
    a.tick(A.ARM_DELAY_S - 1)
    assert a.state == "arming"
    a.tick(A.ARM_DELAY_S)
    assert a.state == "armed"
    assert a.arm(500, someone_home=False) == "Away mode is already on."


def test_someone_home_asks_before_arming_and_arm_anyway_arms():
    a = A.Away()
    assert "Someone still seems to be home" in a.arm(0, someone_home=True) and a.state == "home"
    a.arm(0, someone_home=True, force=True)
    assert a.state == "arming"


def test_one_room_alone_is_only_logged():
    a = armed()
    assert a.event(ev("motion", "basement", 200)) == (None, None)
    assert a.event(ev("motion", "basement", 230)) == (None, None)
    assert a.state == "armed" and len(a.log) == 2


def test_two_sources_within_two_minutes_is_an_intrusion():
    a = armed()
    a.event(ev("motion", "basement", 200))
    alert, _ = a.event(ev("motion", "Ani's room", 260))
    assert alert and a.state == "alert" and "Ani's room and basement" in alert.reason


def test_two_sources_far_apart_are_not():
    a = armed()
    a.event(ev("motion", "basement", 200))
    assert a.event(ev("motion", "Ani's room", 200 + A.PAIR_S + 1))[0] is None


def test_smoke_glass_and_co_alert_alone():
    for kind in A.ALONE:
        alert, _ = armed().event(ev(kind, "kitchen", 300))
        assert alert is not None


def test_an_arrival_asks_for_the_pin_once_then_alerts_after_the_grace():
    a = armed()
    alert, say = a.event(ev("front_door", "front door", 300))
    assert alert is None and say == "Away mode is on. Say the PIN."
    assert a.event(ev("voice", "jarvis", 310))[1] is None or a.state == "alert"
    a2 = armed()
    a2.event(ev("front_door", "front door", 300))
    assert a2.tick(300 + A.GRACE_S - 1) is None
    late = a2.tick(300 + A.GRACE_S)
    assert late and "didn't give the PIN" in late.reason


def test_disarm_needs_adams_voice_and_the_pin():
    a = armed()
    assert a.disarm(pin_ok=True, is_adam=False, now=300) == ("That's not right.", None) and a.state == "armed"
    a = armed()
    assert a.disarm(pin_ok=False, is_adam=True, now=300)[0] == "That's not right."
    assert a.disarm(pin_ok=True, is_adam=True, now=301) == ("Away mode is off. Welcome home.", None)
    assert a.state == "home"


def test_the_phone_disarms_without_a_pin():
    a = armed()
    assert a.disarm(pin_ok=False, is_adam=False, now=300, from_phone=True)[0].startswith("Away mode is off")


def test_two_wrong_pins_alert_and_lock_pin_entry():
    a = armed()
    a.disarm(False, True, 300)
    say, alert = a.disarm(False, True, 310)
    assert alert and "Wrong PIN twice" in alert.reason
    assert a.disarm(True, True, 320) == ("PIN entry is locked for a few minutes.", None)
    assert a.disarm(True, True, 310 + A.LOCKOUT_S)[0].startswith("Away mode is off")


def test_recording_window_outlives_a_forced_disarm():
    a = armed()
    a.event(ev("glass", "kitchen", 300))
    a.disarm(True, True, 310)
    assert a.keep_recording(300 + A.KEEP_AFTER_ALERT_S - 1)            # counted from the alert
    assert not a.keep_recording(300 + A.KEEP_AFTER_ALERT_S)
    assert not A.Away().keep_recording(0) and armed().keep_recording(500)


@pytest.mark.parametrize("text,pin", [("one two three four", "1234"), ("1 2 3 4", "1234"), ("the pin is 4321", "4321"),
                                      ("oh five five nine", "0559"), ("one two", None), ("hello", None)])
def test_spoken_pins(text, pin):
    assert A.spoken_pin(text) == pin


def test_pin_is_stored_hashed_and_private(tmp_path):
    path = tmp_path / "pin.json"
    A.set_pin("2468", path)
    assert "2468" not in path.read_text()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert A.check_pin("2468", path) and not A.check_pin("2469", path) and not A.check_pin(None, path)
    assert not A.check_pin("2468", tmp_path / "missing.json")
    with pytest.raises(ValueError):
        A.set_pin("12", path)


@pytest.mark.parametrize("text,kind", [("I'm leaving", "arm"), ("away mode on", "arm"), ("arm it anyway", "force"),
                                       ("I'm home", "disarm"), ("turn off away mode", "disarm"),
                                       ("away mode off", "disarm"), ("is away mode on?", "status"),
                                       ("what's the weather", None), ("leave me alone", None)])
def test_phrases(text, kind):
    assert A.parse(text) == kind
