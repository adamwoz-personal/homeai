"""tools/net/wifi_watchdog.py: when to reconnect, when to reload the driver, and what it records for Jarvis."""
from __future__ import annotations

import json

from tools.net import wifi_watchdog as W


def run(times_up: list[tuple[float, bool]], present: bool = True) -> list[tuple[float, str]]:
    acted, _ = run_state(times_up, present)
    return acted


def run_state(times_up, present=True):
    state: dict = {}
    acted = []
    for now, up in times_up:
        action, state = W.decide(state, up, now, present=present)
        if action:
            acted.append((now, action))
    return acted, state


def test_up_does_nothing():
    assert run([(t, True) for t in range(0, 3600, 60)]) == []


def test_a_short_blip_does_nothing_and_isnt_recorded():
    """A router reboot takes ~2 min: no action inside DOWN_S, and back again isn't an outage to report."""
    assert run([(0, False), (60, False), (120, False), (170, True)]) == []


def test_escalates_reconnect_then_reload_then_reset_then_paces_itself():
    acted, state = run_state([(t, False) for t in range(0, 7300, 60)])
    assert acted[:3] == [(180, "reconnect"), (360, "reload"), (540, "reset")]   # DOWN_S apart
    gaps = [b[0] - a[0] for a, b in zip(acted[2:], acted[3:])]
    assert all(g >= W.RETRY_S for g in gaps)              # then no more often than RETRY_S
    reloads = [t for t, a in acted if a == "reload"]
    assert reloads[0] == 360 and all(b - a >= W.RELOAD_S for a, b in zip(reloads, reloads[1:]))
    resets = [t for t, a in acted if a == "reset"]
    assert len(resets) == W.MAX_RESETS and all(b - a >= W.RESET_S for a, b in zip(resets, resets[1:]))
    assert state["gave_up"] and len(acted) > len(resets) + 2   # gave up resetting, still reconnects


def test_a_missing_wifi_device_goes_straight_to_a_reset_and_nothing_else():
    """2026-12-04: the card vanished after a reload; reconnecting it is pointless."""
    acted, state = run_state([(t, False) for t in range(0, 7300, 60)], present=False)
    assert acted[0] == (180, "reset") and {a for _, a in acted} == {"reset"}
    assert len(acted) == W.MAX_RESETS and state["gave_up"]


def test_now_skips_the_waiting_but_not_the_limits():
    action, state = W.decide({}, False, 0, urgent=True)
    assert action == "reconnect"
    assert W.decide(state, False, 5, urgent=True)[0] == "reload"
    action, state = W.decide(state, False, 10, present=False, urgent=True)
    assert action == "reset"
    assert W.decide(state, False, 20, present=False, urgent=True)[0] is None    # RESET_S still applies
    assert W.decide({}, False, 0)[0] is None                                    # without it, DOWN_S applies
    assert W.decide({}, True, 0, urgent=True) == (None, {})                     # nothing to fix when it's up


def test_recovery_after_acting_is_reported_once_and_state_clears():
    state: dict = {}
    for now in (0, 180):
        _, state = W.decide(state, False, now)
    assert state["acted"] == 1
    action, state = W.decide(state, True, 240)
    assert (action, state) == ("recovered", {})
    assert W.decide(state, True, 300) == (None, {})


def test_reload_commands_reload_the_driver_then_reconnect():
    cmds = W.commands("reload", "bednarz", "mt7925e")
    assert cmds[:2] == [["modprobe", "-r", "mt7925e"], ["modprobe", "mt7925e"]]
    assert cmds[-1] == ["nmcli", "connection", "up", "bednarz"]
    assert W.commands("reconnect", "bednarz", "mt7925e") == [["nmcli", "device", "wifi", "rescan"],
                                                             ["nmcli", "connection", "up", "bednarz"]]


def test_reset_unloads_resets_the_card_rescans_then_loads_and_reconnects():
    cmds = W.commands("reset", "bednarz", "mt7925e", "0000:09:00.0")
    assert cmds[0] == ["modprobe", "-r", "mt7925e"]
    i = cmds.index(["write", "/sys/bus/pci/devices/0000:09:00.0/reset", "1"])
    assert i < cmds.index(["write", "/sys/bus/pci/rescan", "1"]) < cmds.index(["modprobe", "mt7925e"])
    assert cmds[-1] == ["nmcli", "connection", "up", "bednarz"]
    assert not any("reset" in c[1] for c in W.commands("reset", "b", "d", "") if c[0] == "write")


def test_write_steps_write_the_file_without_a_shell(tmp_path):
    f = tmp_path / "reset"
    assert W.execute(["write", str(f), "1"]) == (0, "") and f.read_text() == "1"
    assert W.execute(["write", str(tmp_path / "no" / "x"), "1"])[0] == -1


def test_wifi_present_looks_for_a_wireless_interface(tmp_path):
    (tmp_path / "lo").mkdir()
    assert not W.wifi_present(tmp_path)
    (tmp_path / "wlp9s0" / "wireless").mkdir(parents=True)
    assert W.wifi_present(tmp_path)
    assert not W.wifi_present(tmp_path / "missing")


def test_a_second_run_leaves_it_to_the_one_acting(tmp_path, monkeypatch, capsys):
    import fcntl
    lock = tmp_path / "lock"
    held = lock.open("a")
    fcntl.flock(held, fcntl.LOCK_EX)
    monkeypatch.setattr(W, "gateway", lambda: (_ for _ in ()).throw(AssertionError("checked")))
    assert W.main(["--state", str(tmp_path / "s"), "--lock", str(lock)]) == 0
    assert "another run" in capsys.readouterr().out


def test_main_runs_the_commands_and_records_the_outage_for_jarvis(tmp_path, monkeypatch):
    state, events = tmp_path / "state.json", tmp_path / "events.jsonl"
    clock = iter([0.0, 200.0, 260.0])
    up = iter([False, False, True])
    ran = []
    monkeypatch.setattr(W.time, "time", lambda: next(clock))
    monkeypatch.setattr(W, "gateway", lambda: "192.168.1.254")
    monkeypatch.setattr(W, "is_up", lambda gw: next(up))
    monkeypatch.setattr(W, "wifi_present", lambda: True)

    class Done:
        returncode, stdout, stderr = 0, "", ""
    monkeypatch.setattr(W.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or Done())
    for _ in range(3):
        W.main(["--state", str(state), "--events", str(events), "--lock", str(tmp_path / "lock")])
    assert ["nmcli", "connection", "up", "bednarz"] in ran
    [line] = events.read_text().splitlines()
    event = json.loads(line)
    assert event["down_since"] == 0.0 and event["back_at"] == 260.0
    assert event["actions"] == [{"at": 200.0, "action": "reconnect", "ok": True}]


def test_dry_run_changes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(W, "gateway", lambda: "192.168.1.254")
    monkeypatch.setattr(W, "is_up", lambda gw: False)
    monkeypatch.setattr(W.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"down_since": 0}))
    monkeypatch.setattr(W, "wifi_present", lambda: True)
    W.main(["--state", str(state), "--events", str(tmp_path / "e"), "--lock", str(tmp_path / "l"), "--dry-run"])
    assert "would run: nmcli connection up bednarz" in capsys.readouterr().out
    assert json.loads(state.read_text()) == {"down_since": 0}
