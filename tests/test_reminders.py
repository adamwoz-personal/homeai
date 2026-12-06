# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Reminders and messages (homeai/reminders.py, plans/REMINDERS_PLAN.md)."""
from __future__ import annotations

from datetime import datetime

import pytest

from homeai import reminders as R

NOW = datetime(2026, 12, 6, 13, 0).timestamp()            # Sunday 1 pm
NAMES = ["Adam", "Ani", "Izzy"]


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute).timestamp()


def p(text, speaker="Adam"):
    return R.parse(text, speaker, NAMES, NOW)


@pytest.mark.parametrize("text,to,thing,due", [
    ("Remind me at 4 to call the dentist.", "Adam", "call the dentist", at(6, 16)),
    ("remind me to call the dentist at 4", "Adam", "call the dentist", at(6, 16)),
    ("Jarvis, remind me at four to call my mom.", "Adam", "call your mom", at(6, 16)),
    ("can you remind me in twenty minutes to check the oven", "Adam", "check the oven", NOW + 1200),
    ("remind me to check the oven in 20 minutes please", "Adam", "check the oven", NOW + 1200),
    ("remind me in an hour and a half to stretch", "Adam", "stretch", NOW + 5400),
    ("remind Ani in 20 minutes to feed the cat", "Ani", "feed the cat", NOW + 1200),
    ("remind Annie at 6 to set the table", "Ani", "set the table", at(6, 18)),    # Whisper's usual slip
    ("remind me at 4:30 pm to leave", "Adam", "leave", at(6, 16, 30)),
    ("remind me at 9 am to leave", "Adam", "leave", at(7, 9)),                     # 9 am has passed: tomorrow
    ("remind me at 11 to stretch", "Adam", "stretch", at(6, 11 + 12)),             # 11 am passed: 11 pm? no: 23 > 21
    ("remind me tomorrow to buy milk", "Adam", "buy milk", at(7, 8)),
    ("remind me tomorrow morning to buy milk", "Adam", "buy milk", at(7, 8)),
    ("remind me tomorrow at 8 to buy milk", "Adam", "buy milk", at(7, 8)),
    ("remind me at 8 tomorrow to buy milk", "Adam", "buy milk", at(7, 8)),
    ("remind me tonight to lock the door", "Adam", "lock the door", at(6, 19)),
    ("remind me this evening to lock the door", "Adam", "lock the door", at(6, 19)),
    ("remind me at half past four to go", "Adam", "go", at(6, 16, 30)),
    ("remind me at four thirty to go", "Adam", "go", at(6, 16, 30)),
    ("remind me at 2 to go to the store", "Adam", "go to the store", at(6, 14)),   # a "to" inside the thing
    ("remind me that the oven is on in ten minutes", "Adam", "the oven is on", NOW + 600),
])
def test_timed_reminders(text, to, thing, due):
    got = p(text)
    if text == "remind me at 11 to stretch":           # 11:00 passed and 23:00 is outside the day: tomorrow 11
        due = at(7, 11)
    assert got == R.SetItem(to, thing, due)


@pytest.mark.parametrize("text,to,msg,private", [
    ("tell Ani dinner's at 6", "Ani", "dinner's at 6", False),
    ("Tell Ani dinner's at 6 when she talks to you.", "Ani", "dinner's at 6", False),
    ("let Izzy know that practice is cancelled", "Izzy", "practice is cancelled", False),
    ("tell Adam privately the present is in the closet", "Adam", "the present is in the closet", True),
    ("tell annie to call grandma next time you see her", "Ani", "to call grandma", False),
])
def test_messages(text, to, msg, private):
    assert p(text, "Izzy") == R.SetItem(to, msg, None, private)


@pytest.mark.parametrize("text", ["tell me a joke", "tell Bob a joke", "remind me what you said",
                                  "what's the weather", "tell them a story", "set a timer for 5 minutes",
                                  "remind me again", "tell us about Mars"])
def test_other_requests_are_left_alone(text):
    assert p(text) is None


def test_problems_are_answered_not_guessed():
    assert "I don't know your voice yet" in p("remind me at 4 to go", speaker=None).text
    assert "I don't know Bob's voice" in p("remind Bob at 4 to go").text
    assert "I don't know Bob's voice" in p("let Bob know dinner is ready").text
    assert p("remind me to call the dentist").text.startswith("When should I remind you?")
    assert "shorter" in p("remind me at 4 to " + "x " * 120).text


def test_managing():
    assert p("what reminders do I have?") == R.Listing()
    assert p("cancel the dentist reminder") == R.Cancel("dentist")
    assert p("forget the reminder about the oven") == R.Cancel("the oven")
    assert p("did Ani get my message?") == R.DidGet("Ani")
    assert p("read my messages") == R.ReadMine()


def test_clock_resolution_rules():
    now = datetime(2026, 12, 6, 13, 0)
    assert R.resolve_clock(4, 0, now, None, None, None) == datetime(2026, 12, 6, 16, 0)   # never 4 am
    assert R.resolve_clock(4, 0, now, "a", None, None) == datetime(2026, 12, 7, 4, 0)    # said explicitly
    assert R.resolve_clock(8, 0, now, None, None, 1) == datetime(2026, 12, 7, 8, 0)
    assert R.resolve_clock(8, 0, now, None, None, None) == datetime(2026, 12, 6, 20, 0)
    assert R.resolve_clock(25, 0, now, None, None, None) is None
    assert R.resolve_clock(4, 75, now, None, None, None) is None


# --- store ------------------------------------------------------------------------------------------------------

def store(tmp_path, t=NOW):
    clock = [t]
    s = R.Store(tmp_path / "r.json", clock=lambda: clock[0])
    return s, clock


def test_store_round_trips_and_survives_a_restart(tmp_path):
    s, _ = store(tmp_path)
    s.add(R.SetItem("Ani", "feed the cat", NOW + 60), "Adam")
    again = R.Store(tmp_path / "r.json")
    assert [(i.to, i.text, i.sender) for i in again.items] == [("Ani", "feed the cat", "Adam")]


def test_due_messages_repeat_and_expiry(tmp_path):
    s, clock = store(tmp_path)
    r = s.add(R.SetItem("Adam", "call", NOW + 60), "Adam")
    m = s.add(R.SetItem("Ani", "dinner", None), "Adam")
    assert s.due(NOW) == [] and s.due(NOW + 61) == [r]
    assert s.messages_for("ani") == [m] and s.due(NOW + 1e6) == [r]          # messages are never "due"
    s.mark([r], NOW + 61)
    assert s.due(NOW + 100) == [] and s.to_repeat("Adam", NOW + 200) == [r]
    s.mark([r], NOW + 300)
    assert s.to_repeat("Adam", NOW + 400) == []                              # said twice: done
    r2 = s.add(R.SetItem("Adam", "x", NOW), "Adam")
    s.mark([r2], NOW)
    s.ack([r2.id], NOW + 1)
    assert r2 not in s.to_repeat("Adam", NOW + 2)                            # acknowledged: never repeated
    s.mark([m], NOW)
    clock[0] = NOW + R.KEEP_S + 1000
    s.save()
    assert m not in s.items                                                   # kept 7 days after delivery


def test_unacked_reminder_is_not_repeated_after_12_hours(tmp_path):
    s, _ = store(tmp_path)
    r = s.add(R.SetItem("Adam", "call", NOW), "Adam")
    s.mark([r], NOW)
    assert s.to_repeat("Adam", NOW + R.REPEAT_WITHIN_S + 1) == []


def test_per_person_limit(tmp_path):
    s, _ = store(tmp_path)
    for i in range(R.MAX_PENDING):
        assert s.add(R.SetItem("Ani", f"m{i}", None), "Adam")
    assert s.add(R.SetItem("Ani", "one more", None), "Adam") is None
    assert s.add(R.SetItem("Adam", "fine", None), "Ani")


def test_cancel_picks_the_best_match_among_mine(tmp_path):
    s, _ = store(tmp_path)
    s.add(R.SetItem("Adam", "call the dentist", NOW + 60), "Adam")
    oven = s.add(R.SetItem("Adam", "check the oven", NOW + 60), "Adam")
    s.add(R.SetItem("Ani", "the oven thing", NOW + 60), "Ani")
    assert s.cancel("Adam", "oven") is oven and len(s.items) == 2
    assert s.cancel("Adam", "piano") is None


def test_a_corrupt_file_starts_empty(tmp_path):
    (tmp_path / "r.json").write_text("{nope")
    assert R.Store(tmp_path / "r.json").items == []


# --- gate and words ----------------------------------------------------------------------------------------------

def test_quiet_moment_needs_everything_quiet():
    ok = dict(speaking=False, capturing=False, queue_empty=True, since_turn_s=30, art_active=False, quiet_hours=False)
    assert R.quiet_moment(**ok)
    for k, bad in (("speaking", True), ("capturing", True), ("queue_empty", False), ("since_turn_s", 5),
                   ("art_active", True), ("quiet_hours", True)):
        assert not R.quiet_moment(**{**ok, k: bad}), k


class Ident:
    def __init__(self, name, score, margin):
        self.name, self.score, self.margin = name, score, margin


def test_strict_match_is_stricter_than_who_is_talking():
    assert R.strict_match(Ident("Ani", 0.6, 0.2), "ani", 0.55, 0.15)
    assert not R.strict_match(Ident("Ani", 0.5, 0.2), "Ani", 0.55, 0.15)
    assert not R.strict_match(Ident("Ani", 0.6, 0.1), "Ani", 0.55, 0.15)
    assert not R.strict_match(Ident("Adam", 0.9, 0.5), "Ani", 0.55, 0.15)
    assert not R.strict_match(None, "Ani", 0.55, 0.15)


def _item(**kw):
    base = dict(id="x", created=NOW, sender="Adam", to="Adam", text="call the dentist", due=NOW)
    return R.Item(**{**base, **kw})


def test_wording():
    assert R.confirm(_item(due=at(6, 16)), "Adam", NOW) == "OK, at 4 pm today I'll remind you to call the dentist."
    assert R.confirm(_item(to="Ani", due=NOW + 1200), "Adam", NOW).startswith("OK, at 1:20 pm today I'll remind Ani")
    assert R.confirm(_item(to="Ani", due=None), "Adam", NOW) == "OK, I'll tell Ani the next time I hear them."
    assert R.reminder_words([_item()], NOW + 10) == "Adam, a reminder: call the dentist."
    assert R.reminder_words([_item(to="Ani", text="feed the cat")], NOW) == "Ani, a reminder from Adam: feed the cat."
    late = R.reminder_words([_item(due=at(6, 4 + 12))], at(6, 19))
    assert late == "Adam, earlier, at 4 pm, you asked me to remind you: call the dentist."
    assert R.reminder_words([_item(tries=1)], NOW).startswith("Adam, earlier I reminded you")
    assert R.message_words([_item(to="Ani", due=None, text="dinner's at 6")]) == \
        "By the way, Adam left you a message: dinner's at 6."
    two = R.message_words([_item(due=None, text="a"), _item(due=None, sender="Izzy", text="b")])
    assert two == "You have 2 messages. From Adam: a. From Izzy: b."
    priv = R.message_words([_item(due=None, private=True, text="secret")])
    assert "private message" in priv and "secret" not in priv
    assert R.listing_words([], "Adam", NOW) == "You have no reminders or messages waiting."


def test_acks():
    assert R.is_ack("Got it, thanks.") and R.is_ack("ok") and R.is_ack("Thank you")
    assert not R.is_ack("what time is it") and not R.is_ack("")
