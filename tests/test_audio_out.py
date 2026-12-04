# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""A busy speaker gets freed or bypassed instead of leaving Jarvis silent (homeai/audio_out.py; 2026-12-04)."""
from __future__ import annotations

import json
import os
import stat
from subprocess import CompletedProcess

import pytest

from homeai import audio_out as A
from homeai.tts import Speaker
from tests.test_tts_engine import FakeEngine, cfg_for, tone, voice_dir  # noqa: F401 - fixture
from homeai.tts_engine import PcmChunk

SINKS = json.dumps([
    {"name": "alsa_output.hdmi", "properties": {"alsa.card": "0", "alsa.device": "3"}},
    {"name": "alsa_output.analog", "properties": {"alsa.card": "2", "alsa.device": "0"}},
    {"name": "alsa_output.iec958", "properties": {"alsa.card": "2", "alsa.device": "1"}},
    {"name": "alsa_output.usb", "state": "SUSPENDED", "properties": {"alsa.card": "1", "alsa.device": "0"}},
])
BUSY_MSG = "aplay: main:850: audio open error: Device or resource busy"


def test_busy_is_recognised_from_aplays_message():
    assert A.is_busy(f"aplay exited 1: {BUSY_MSG}")
    assert not A.is_busy("aplay exited 1: No such file") and not A.is_busy("")


@pytest.mark.parametrize("dev,want", [("plughw:2,0", ("2", "0")), ("hw:1", ("1", "0")),
                                      ("plughw:CARD=2,DEV=1", ("2", "1")), ("default", None), ("null", None)])
def test_card_and_device_come_from_the_alsa_name(dev, want):
    assert A.card_device(dev) == want


def test_the_sink_on_our_card_and_device_is_found():
    assert A.holding_sink(SINKS, "2", "0") == "alsa_output.analog"
    assert A.holding_sink(SINKS, "2", "1") == "alsa_output.iec958"
    assert A.holding_sink(SINKS, "1", "0") is None            # suspended: it isn't holding the device
    assert A.holding_sink(SINKS, "3", "0") is None
    assert A.holding_sink("not json", "2", "0") is None


def test_find_sink_asks_pactl_and_suspend_reports_success():
    calls = []

    def run(cmd):
        calls.append(cmd)
        return CompletedProcess(cmd, 0, SINKS, "")
    assert A.find_sink("plughw:2,0", run) == "alsa_output.analog"
    assert A.find_sink("default", run) is None
    assert A.suspend("alsa_output.analog", run)
    assert calls[-1] == ["pactl", "suspend-sink", "alsa_output.analog", "1"]
    assert not A.suspend("x", lambda cmd: CompletedProcess(cmd, 1, "", "no such sink"))


def test_recoveries_are_kept_by_time():
    r = A.Recoveries(keep=2)
    for t in (1, 2, 3):
        r.add(A.Recovery(t, "s", "suspended"))
    assert [x.at for x in r.since(0)] == [2, 3] and [x.at for x in r.since(3)] == [3]


# --- inside the Speaker: a fake aplay that is busy on the hardware device until freed ----------------------

@pytest.fixture
def fake_aplay(tmp_path):
    """aplay stand-in: busy on any device but 'pipewire' while the 'held' file exists; records each device."""
    held, log = tmp_path / "held", tmp_path / "devices"
    script = tmp_path / "aplay"
    script.write_text(f"""#!/bin/sh
dev="$1"
echo "$dev ${{PIPEWIRE_NODE:-}}" >> {log}
if [ "$dev" != pipewire ] && [ -e {held} ]; then echo "{BUSY_MSG}" >&2; exit 1; fi
cat > /dev/null
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    held.touch()
    return script, held, log


def speaker(voice_dir, fake_aplay, suspend_frees: bool):  # noqa: F811
    script, held, _ = fake_aplay
    sp = Speaker(cfg_for(voice_dir), "plughw:2,0", engine=FakeEngine([PcmChunk(tone(100), 22050, None)]))
    sp._aplay_cmd = lambda rate: [str(script), sp._device]
    sp._find_sink = lambda dev: "alsa_output.analog"
    suspended = []

    def suspend(sink):
        suspended.append(sink)
        if suspend_frees:
            held.unlink()
        return True
    sp._suspend = suspend
    return sp, suspended


def devices(fake_aplay):
    return fake_aplay[2].read_text().split("\n")[:-1]


def test_a_busy_speaker_is_freed_by_suspending_pipewire_and_jarvis_speaks(voice_dir, fake_aplay):  # noqa: F811
    sp, suspended = speaker(voice_dir, fake_aplay, suspend_frees=True)
    result = sp.say("Hello.")
    assert result.ok and suspended == ["alsa_output.analog"]
    assert devices(fake_aplay) == ["plughw:2,0 ", "plughw:2,0 "]          # tried, freed, spoke on our device
    assert [r.how for r in sp.recoveries.since(0)] == ["suspended"]


def test_still_busy_plays_through_pipewire_on_the_same_speakers_then_goes_back(voice_dir, fake_aplay):  # noqa: F811
    sp, _ = speaker(voice_dir, fake_aplay, suspend_frees=False)
    assert sp.say("Hello.").ok
    assert devices(fake_aplay)[-1] == "pipewire alsa_output.analog"
    assert [r.how for r in sp.recoveries.since(0)] == ["pipewire"]
    assert sp._device == "plughw:2,0" and sp._env is None                 # the next reply tries the speaker first
    fake_aplay[1].unlink()
    assert sp.say("Again.").ok and devices(fake_aplay)[-1] == "plughw:2,0 "


def test_other_failures_are_not_treated_as_busy(voice_dir, fake_aplay):  # noqa: F811
    sp, suspended = speaker(voice_dir, fake_aplay, suspend_frees=True)
    sp._aplay_cmd = lambda rate: ["/bin/sh", "-c", "echo 'no such device' >&2; exit 1"]
    assert not sp.say("Hello.").ok and suspended == [] and sp.recoveries.since(0) == []


def test_fallback_env_targets_the_sink():
    assert A.fallback_env("s") == {"PIPEWIRE_NODE": "s"} and A.fallback_env(None) == {}
    assert "PATH" in {**os.environ, **A.fallback_env("s")}
