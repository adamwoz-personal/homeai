# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Jarvis reviews and repairs his own machine (homeai/health.py, plans/SELF_HEALING_PLAN.md; 2026-12-04)."""
from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest

from homeai import health as H
from homeai.audio_out import Recovery
from homeai.config import Config
from homeai.status_update import MSG_MACHINE_FAILED, StatusUpdate

NOW = 1_000_000.0


def make(wifi=None, present=True, dns=True, failed=(), disk=200.0, recs=(), start_ok=True, dns_after_fix=True):
    started = []
    dns_seq = iter([dns, dns_after_fix])

    def start(unit, wait):
        started.append((unit, wait))
        return start_ok
    h = H.Health(wifi_state=lambda: dict(wifi or {}), present=lambda: present, dns=lambda: next(dns_seq, dns_after_fix),
                 failed=lambda: list(failed), disk_gb=lambda: disk, recoveries=lambda t: [r for r in recs if r.at >= t],
                 free_speaker=lambda: "PipeWire had my speaker; I've asked it to let go.", start=start,
                 clock=lambda: NOW)
    return h, started


@pytest.mark.parametrize("text,what", [
    ("this server seems to have lost DNS. Can you fix it?", "network"),     # what Adam said on 2026-12-04
    ("Can you fix the DNS?", "network"), ("fix the network", "network"), ("please reset your wifi", "network"),
    ("fix your sound", "sound"), ("can you repair your speaker", "sound"), ("restart the music on the kitchen speaker", None), ("check your machine", "check"),
    ("review the system", "check"), ("fix me a drink", None), ("how is the network", None), ("what's the weather", None),
])
def test_requests_are_recognised(text, what):
    assert H.parse_request(text) == what


def test_a_healthy_machine_says_so_and_starts_nothing():
    h, started = make()
    r = h.review(NOW - 3600)
    assert r.say() == H.MSG_FINE and started == []


def test_a_short_blip_is_not_an_outage():
    h, started = make(wifi={"down_since": NOW - 30})
    assert h.review(0).say() == H.MSG_FINE and started == []


def test_a_network_outage_is_reported_and_the_repair_started_without_waiting():
    h, started = make(wifi={"down_since": NOW - 600})
    said = h.review(0).say()
    assert "My network has been down since" in said and "started a repair" in said
    assert started == [("homeai-fix-wifi.service", False)]


def test_a_vanished_card_is_named_and_repaired():
    """2026-12-04: the MT7925 dropped off after a driver reload."""
    h, started = make(wifi={"down_since": NOW - 600}, present=False)
    said = h.review(0).say()
    assert said.startswith("My Wi-Fi card has disappeared") and started == [("homeai-fix-wifi.service", False)]


def test_after_the_watchdog_gives_up_jarvis_asks_for_a_reboot_and_does_not_retry():
    h, started = make(wifi={"down_since": NOW - 9000, "gave_up": True}, present=False)
    assert "I need a reboot" in h.review(0).say() and started == []


def test_a_repair_that_cannot_start_says_so():
    h, _ = make(wifi={"down_since": NOW - 600}, start_ok=False)
    assert "couldn't start the repair" in h.review(0).say()


def test_dns_failing_on_a_working_network_restarts_the_resolver_and_rechecks():
    h, started = make(dns=False, dns_after_fix=True)
    assert "restarted the resolver and they work again" in h.review(0).say()
    assert started == [("homeai-fix-dns.service", True)]
    h, _ = make(dns=False, dns_after_fix=False)
    assert "but they still fail" in h.review(0).say()


def test_dns_is_not_checked_while_the_network_is_down():
    h, started = make(wifi={"down_since": NOW - 600}, dns=False)
    h.review(0)
    assert ("homeai-fix-dns.service", True) not in started


def test_speaker_recoveries_since_the_last_update_are_reported():
    recs = [Recovery(NOW - 100, "s", "suspended"), Recovery(NOW - 50, "s", "pipewire")]
    h, _ = make(recs=recs)
    assert "held my speaker twice; I spoke through PipeWire instead" in h.review(NOW - 3600).say()
    assert h.review(NOW - 60).say() == "Another program held my speaker once; I spoke through PipeWire instead."
    assert h.review(NOW).say() == H.MSG_FINE


def test_failed_units_and_low_disk_are_reported():
    h, _ = make(failed=["a.service", "b.service", "c.service", "d.service"], disk=4.2)
    said = h.review(0).say()
    assert "Failed services: a, b, c and 1 more." in said and "4 gigabytes free" in said


def test_spoken_requests():
    h, started = make()
    assert h.handle("network", 0).startswith("My network is working") and started == []
    assert h.handle("sound", 0).startswith("PipeWire had my speaker")
    assert h.handle("check", 0) == H.MSG_FINE


def test_free_speaker_now_suspends_only_a_holding_sink():
    with patch("homeai.audio_out.find_sink", return_value=None):
        assert H.free_speaker_now("plughw:2,0") == ""
    with patch("homeai.audio_out.find_sink", return_value="s"), patch("homeai.audio_out.suspend", return_value=True):
        assert "let go" in H.free_speaker_now("plughw:2,0")


def test_probes_fail_safe(tmp_path):
    assert H.read_wifi_state(tmp_path / "none") == {}
    assert not H.wifi_present(tmp_path / "none")
    (tmp_path / "wlp9s0" / "wireless").mkdir(parents=True)
    assert H.wifi_present(tmp_path)


# --- in the status update ---------------------------------------------------------------------------------------

class _Ledger:
    def last(self, who):
        return NOW - 3600

    def mark(self, who, t):
        pass


def status(machine):
    return StatusUpdate(lambda: [], None, lambda: "Sunny.", ledger=_Ledger(), clock=lambda: NOW, machine=machine)


def test_the_status_update_includes_the_machine_review_since_the_last_update():
    seen = []
    said = status(lambda since: seen.append(since) or "My network has been down.").compose("Adam")
    assert "My network has been down." in said and seen == [NOW - 3600]
    assert "My network" not in status(lambda since: "My network has been down.").compose("Ani")   # admins only


def test_a_broken_review_never_spoils_the_status_update():
    said = status(lambda since: 1 / 0).compose("Adam")
    assert MSG_MACHINE_FAILED in said and "Sunny." in said


# --- in Jarvis ---------------------------------------------------------------------------------------------------

@pytest.fixture
def assistant(monkeypatch):
    monkeypatch.setattr("homeai.daemon.FOLLOWUP_SETTLE_S", 0.0)
    with patch("homeai.daemon.Microphone"), patch("homeai.daemon.Transcriber"), patch("homeai.daemon.Speaker"), \
            patch("homeai.daemon.build_agent_client"), patch("homeai.daemon.TranscriptLog"):
        from homeai.daemon import VoiceAssistant
        va = VoiceAssistant(Config())
    va.cfg = replace(va.cfg, wake=replace(va.cfg.wake, barge_in=False, verify=False))
    va.health, va.started = make(wifi={"down_since": NOW - 600})
    return va


def _say(va, text, who):
    result = va.stt.transcribe_audio.return_value
    result.ok, result.text, result.error = True, text, ""
    va._followup_armed.clear()
    with patch.object(va, "_identify", return_value=(type("I", (), {"name": who})(), None)):
        import numpy as np
        va._handle(np.zeros(16000, dtype=np.float32), "wake")
    return va.transcript.write.call_args.args[0]


def test_adam_asking_jarvis_to_fix_the_network_starts_the_repair_without_the_agent(assistant):
    turn = _say(assistant, "Can you fix the network?", "Adam")
    assert turn.verdict == "repair" and "started a repair" in turn.reply
    assert assistant.started == [("homeai-fix-wifi.service", False)]
    assistant.agent.ask.assert_not_called()


def test_someone_else_cannot_trigger_a_repair(assistant):
    turn = _say(assistant, "Can you fix the network?", None)
    assert turn.verdict == "repair" and "Only an admin" in turn.reply and assistant.started == []
