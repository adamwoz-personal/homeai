# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Jarvis knows his own problems (plans/SELF_DIAGNOSIS_PLAN.md): house integrations in the machine review,
outages only a reboot fixed, and why a house command failed."""
from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from homeai import boot_outages as B
from homeai import health as H
from homeai import house_health as HH
from homeai.config import Config

# --- house integrations -----------------------------------------------------------------------------------------

def _plats(alexa=10, ring=True):
    p = {f"button.echo_{i}": "alexa_devices" for i in range(alexa)}
    if ring:
        p.update({"event.front_door_ding": "ring", "event.front_door_motion": "ring",
                  "sensor.front_door_last_activity": "ring", "sensor.front_door_battery": "ring"})
    return p


def _states(alexa_down=0, alexa=10, ding="2026-11-30T23:35:47+00:00", motion="2026-12-06T16:35:31+00:00",
            activity="2026-12-06T16:35:30+00:00", ring_down=False):
    s = [{"entity_id": f"button.echo_{i}", "state": "unavailable" if i < alexa_down else "unknown"}
         for i in range(alexa)]
    ring = {"event.front_door_ding": ding, "event.front_door_motion": motion,
            "sensor.front_door_last_activity": activity, "sensor.front_door_battery": "80"}
    s += [{"entity_id": e, "state": "unavailable" if ring_down else v} for e, v in ring.items()]
    return s


def test_a_healthy_house_says_nothing():
    """Measured 2026-12-06: 92 of 207 Alexa entities unavailable is normal (old devices), so a share is used."""
    assert HH.review(_states(alexa_down=4), _plats()) == []


def test_alexa_down_is_named():
    said = HH.review(_states(alexa_down=9), _plats())
    assert said == ["Home Assistant can't reach Alexa, so routines and Echo announcements won't work."]


def test_ring_unreachable_is_named():
    assert HH.review(_states(ring_down=True), _plats()) == ["Home Assistant can't reach Ring."]


def test_ring_push_events_stopping_is_caught():
    """2026-10-15 to 11-15: event entities froze while last activity kept moving."""
    said = HH.review(_states(ding="2026-10-15T10:00:00+00:00", motion="2026-10-15T11:00:00+00:00",
                             activity="2026-11-15T12:00:00+00:00"), _plats())
    assert len(said) == 1 and said[0].startswith("Ring's doorbell events stopped arriving 31 days")


def test_a_quiet_doorbell_is_not_a_fault():
    """An old ding with recent motion is just nobody ringing: the newest event counts."""
    assert HH.review(_states(ding="2026-10-01T00:00:00+00:00"), _plats()) == []


def test_platforms_come_from_the_entity_registry():
    assert HH.platforms([{"entity_id": "a.b", "platform": "ring"}, {"platform": "x"}]) == {"a.b": "ring"}


def test_the_machine_review_includes_the_house_only_when_the_network_is_up():
    h = H.Health(wifi_state=lambda: {}, present=lambda: True, dns=lambda: True, failed=lambda: [],
                 disk_gb=lambda: 100, house=lambda: ["Home Assistant can't reach Ring."], clock=lambda: 1e6)
    assert h.review(0).say() == "Home Assistant can't reach Ring."
    asked = []
    down = H.Health(wifi_state=lambda: {"down_since": 0}, present=lambda: True, failed=lambda: [], disk_gb=lambda: 100,
                    house=lambda: asked.append(1) or [], start=lambda u, w: True, clock=lambda: 1e6)
    down.review(0)
    assert asked == []


def test_a_house_check_that_raises_says_home_assistant_is_unreachable():
    h = H.Health(wifi_state=lambda: {}, present=lambda: True, dns=lambda: True, failed=lambda: [],
                 disk_gb=lambda: 100, house=lambda: 1 / 0, clock=lambda: 1e6)
    assert h.review(0).say() == H.MSG_NO_HA


# --- outages only a reboot fixed --------------------------------------------------------------------------------

LINES = [(100.0, "wifi-watchdog: gateway 192.168.1.254 silent for 188s: reconnect"),
         (300.0, "wifi-watchdog: gateway 192.168.1.254 answers again after 1 action(s)"),
         (1000.0, "wifi-watchdog: gateway 192.168.1.254 silent for 190s: reconnect"),
         (1200.0, "  modprobe -r mt7925e -> 0"),
         (1400.0, "wifi-watchdog: gateway 192.168.1.254 silent for 590s: reload")]


def test_the_last_outage_that_never_ended_is_found():
    out = B.unresolved(LINES)
    assert out["down_since"] == 810.0 and [a["action"] for a in out["actions"]] == ["reconnect", "reload"]
    assert B.unresolved(LINES[:2]) is None and B.unresolved([]) is None


def _journal(lines, boot="b1", end=9e9):
    def journal(args):
        if "-n" in args:
            return [{"__REALTIME_TIMESTAMP": str(int(end * 1e6)), "_BOOT_ID": boot}]
        assert "-b" in args and "-1" in args and "homeai-wifi-watchdog.service" in args
        return [{"__REALTIME_TIMESTAMP": str(int(t * 1e6)), "MESSAGE": m} for t, m in lines]
    return journal


def test_previous_boot_outage_is_recorded_once_per_boot(tmp_path):
    out = tmp_path / "o.jsonl"
    B.check_at_start(_journal(LINES, end=5000.0), out)
    B.check_at_start(_journal(LINES, end=5000.0), out)
    [row] = [json.loads(x) for x in out.read_text().splitlines()]
    assert row["fixed_by"] == "reboot" and row["back_at"] == 5000.0 and row["boot"] == "b1" and "recorded_at" in row
    B.check_at_start(_journal(LINES, boot="b2"), out)
    assert len(out.read_text().splitlines()) == 2


def test_a_previous_boot_that_ended_fine_records_nothing(tmp_path):
    out = tmp_path / "o.jsonl"
    B.check_at_start(_journal(LINES[:2]), out)
    assert not out.exists()


def test_a_journal_failure_never_stops_jarvis(tmp_path):
    B.check_at_start(lambda args: 1 / 0, tmp_path / "o.jsonl")


# --- why a house command failed ---------------------------------------------------------------------------------

@pytest.fixture
def assistant(monkeypatch):
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
            patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant
        va = VoiceAssistant(Config())
    va.cfg = replace(va.cfg, wake=replace(va.cfg.wake, barge_in=False, verify=False))
    va.home = object()
    return va


def _home_turn(va, exc, monkeypatch):
    from homeai import daemon
    monkeypatch.setattr(va, "_home_intent", lambda text, source: type("I", (), {"kind": "routine", "args": {}})())

    def boom(*a):
        raise exc
    monkeypatch.setattr(daemon, "run_intent", boom)
    result = va.stt.transcribe_audio.return_value
    result.ok, result.text, result.error = True, "all clear", ""
    va._followup_armed.clear()
    va._handle(np.zeros(16000, dtype=np.float32), "wake")
    return va.transcript.write.call_args.args[0].reply


def test_a_failed_house_command_says_the_network_is_down(assistant, monkeypatch):
    from homeai.home import HomeError
    assistant.health = H.Health(wifi_state=lambda: {"down_since": 0}, present=lambda: False, clock=lambda: 1e6)
    reply = _home_turn(assistant, HomeError("I can't reach Alexa right now, so all clear didn't run."), monkeypatch)
    assert reply.startswith("I can't reach Alexa right now") and "My Wi-Fi card has disappeared" in reply


def test_house_controller_unreachable_with_the_network_down_says_so(assistant, monkeypatch):
    from homeai.ha_client import HAUnavailable
    assistant.health = H.Health(wifi_state=lambda: {"down_since": 0}, present=lambda: True, clock=lambda: 1e6)
    reply = _home_turn(assistant, HAUnavailable("I can't reach the house controller"), monkeypatch)
    assert "My network has been down" in reply


def test_with_the_network_up_the_reply_is_unchanged(assistant, monkeypatch):
    from homeai.home import HomeError
    assistant.health = H.Health(wifi_state=lambda: {}, present=lambda: True, clock=lambda: 1e6)
    reply = _home_turn(assistant, HomeError("I can't reach Alexa right now, so all clear didn't run."), monkeypatch)
    assert reply == "I can't reach Alexa right now, so all clear didn't run."
