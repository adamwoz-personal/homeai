# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Reminders and messages for a person (plans/REMINDERS_PLAN.md; Adam agreed the design 2026-11-24).

"Remind me at 4 to call the dentist", "remind Ani in 20 minutes to feed the cat": at the time Jarvis says it on
his own speaker. "Tell Ani dinner's at 6": said the next time voice ID is sure it's Ani, after her answer.
Also "what reminders do I have", "cancel the dentist reminder", "did Ani get my message", "read my messages".

Deterministic, never a model tool: an MCP call can't know who is speaking, and a parser can't invent a
recipient. Nothing here touches the house or Alexa; it only speaks on Jarvis's speaker, so it is fine for Ani.
The text is spoken as it was heard (STT), with "me/my" turned into "you/your" for reminders to yourself.

Pure: parsing, time resolution, the store, the quiet-moment gate and the wording. homeai/daemon.py wires it.
"""
from __future__ import annotations

import difflib
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .fsutil import atomic_write_json
from .home_intents import parse_duration, parse_number

PATH = Path.home() / ".local/share/homeai/reminders.json"
MAX_PENDING = 20                     # per recipient
MAX_TEXT = 200                       # characters
KEEP_S = 7 * 86400                   # delivered items kept for "did Ani get my message"
REPEAT_WITHIN_S = 12 * 3600          # an unacknowledged reminder is said once more within this
LATE_S = 5 * 60                      # said this long after its time: "earlier, at 4 pm, ..."
HINT_EVERY_S = 3600                  # "I have a message for Ani" at most this often
QUIET_AFTER_TURN_S = 20.0            # no reminder within this of a conversation turn
DAY_START, DAY_END = 7, 21           # "at 4" means the next 4:00 between 07:00 and 21:59
PART_HOURS = {"morning": 8, "afternoon": 14, "evening": 19, "night": 19, "tonight": 19}
NOT_NAMES = {"me", "us", "you", "him", "her", "them", "it", "a", "an", "the", "my", "your", "what", "how",
             "why", "when", "where", "who", "everyone", "everybody", "someone", "somebody", "jokes", "stories"}


# --- requests -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SetItem:
    to: str
    text: str
    due: float | None               # None: a message, said the next time voice ID is sure it's them
    private: bool = False


@dataclass(frozen=True)
class Listing:
    pass


@dataclass(frozen=True)
class Cancel:
    words: str


@dataclass(frozen=True)
class DidGet:
    who: str


@dataclass(frozen=True)
class ReadMine:
    pass


@dataclass(frozen=True)
class Reply:
    """A request understood but not doable as said; Jarvis says ``text``."""
    text: str


def _clean(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"^(?:hey )?(?:jarvis|jeeves)[,.!]?\s+", "", t)
    t = re.sub(r"^(?:(?:can|could|would|will) you|please|i want you to|i need you to)[, ]+", "", t)
    t = re.sub(r"^please[, ]+", "", t)
    t = re.sub(r"[, ]+please$", "", t)
    t = re.sub(r"[.!?]+$", "", t).strip()
    return re.sub(r"\s+", " ", t)


def _hour_words(text: str) -> tuple[int, int] | None:
    """'4', '4:30', 'four', 'four thirty', "four o'clock", 'half past four' -> (hour, minute)."""
    t = text.strip().replace("o'clock", "").replace("oclock", "").strip()
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?", t)
    if m:
        return int(m.group(1)), int(m.group(2) or 0)
    m = re.fullmatch(r"(half|quarter) past (.+)", t)
    if m:
        h = parse_number(m.group(2))
        return (int(h), 30 if m.group(1) == "half" else 15) if h is not None else None
    words = t.split()
    if not words:
        return None
    h = parse_number(words[0])
    if h is None or h != int(h):
        return None
    mins = parse_number(" ".join(words[1:])) if len(words) > 1 else 0
    if mins is None:
        return None
    return int(h), int(mins)


_WHEN = re.compile(
    r"^(?:(?P<day>tomorrow|tonight|today|this (?:morning|afternoon|evening))"
    r"(?: (?P<part>morning|afternoon|evening|night))?)?"
    r"(?:\s*at (?P<clock>[a-z0-9: ']+?)(?:\s*(?P<ampm>[ap])\.?\s?m\.?)?)?"
    r"(?: (?P<day2>tomorrow|today|tonight))?$")


def resolve_clock(hour: int, minute: int, now: datetime, ampm: str | None, part: str | None,
                  day_offset: int | None) -> datetime | None:
    """The next matching time. Without am/pm: the next one between DAY_START and DAY_END ("at 4" = 16:00)."""
    if not (0 <= minute < 60) or not (0 <= hour <= 23):
        return None
    if ampm:
        if hour > 12 or hour == 0:
            return None
        cands = [hour % 12 + (12 if ampm == "p" else 0)]
    elif part:
        cands = [hour % 12 + (12 if part in ("afternoon", "evening", "night", "tonight") else 0)]
    elif hour > 12:
        cands = [hour]
    else:
        cands = [h for h in (hour % 12, hour % 12 + 12) if DAY_START <= h <= DAY_END] or [hour]
    days = [day_offset] if day_offset is not None else [0, 1]
    for d in days:
        base = (now + timedelta(days=d)).replace(second=0, microsecond=0)
        for h in sorted(cands):
            at = base.replace(hour=h, minute=minute)
            if at > now:
                return at
    return None


def parse_when(text: str, now: float) -> float | None:
    """'in 20 minutes', 'at 4', 'at 4:30 pm', 'tomorrow', 'tomorrow at 8', 'tonight', 'this evening' -> epoch."""
    t = text.strip()
    if t.startswith("in "):
        secs = parse_duration(t[3:])
        return now + secs if secs else None
    m = _WHEN.match(t)
    if not m or not (m.group("day") or m.group("clock") or m.group("day2")):
        return None
    day = m.group("day") or m.group("day2")
    part = m.group("part") or ({"tonight": "tonight"}.get(day or "") or
                               (day.split()[1] if day and day.startswith("this ") else None))
    offset = 1 if day == "tomorrow" else 0 if day in ("today", "tonight") or (day or "").startswith("this ") else None
    dt_now = datetime.fromtimestamp(now)
    if m.group("clock"):
        hm = _hour_words(m.group("clock"))
        if hm is None:
            return None
        at = resolve_clock(hm[0], hm[1], dt_now, m.group("ampm"), part, offset)
    else:
        hour = PART_HOURS.get(part or "", 8)
        at = resolve_clock(hour, 0, dt_now, None, None, offset if offset is not None else 0)
    return at.timestamp() if at else None


def _split_when_thing(rest: str, now: float) -> tuple[float, str] | None:
    """'at 4 to call the dentist' / 'to call the dentist at 4' -> (due, 'call the dentist')."""
    words = rest.split()
    for i, w in enumerate(words):                                 # when first
        if w in ("to", "that") and i:
            due = parse_when(" ".join(words[:i]), now)
            if due:
                return due, " ".join(words[i + 1:])
    if words and words[0] in ("to", "that"):                      # thing first: the longest time phrase at the end
        for i in range(1, len(words)):
            if words[i] in ("in", "at", "tomorrow", "tonight", "today", "this"):
                due = parse_when(" ".join(words[i:]), now)
                if due:
                    return due, " ".join(words[1:i])
    return None


def _swap_person(text: str) -> str:
    """For a reminder to yourself: 'call my mom' -> 'call your mom'."""
    swaps = {"my": "your", "me": "you", "i": "you", "i'm": "you're", "myself": "yourself", "mine": "yours"}
    return " ".join(swaps.get(w, w) for w in text.split())


def match_name(word: str, names: list[str]) -> str | None:
    """An enrolled name for a heard word, allowing Whisper's slips ('Annie' for Ani)."""
    low = {n.lower(): n for n in names}
    if word in low:
        return low[word]
    close = difflib.get_close_matches(word, list(low), n=1, cutoff=0.7)
    return low[close[0]] if close else None


_REMIND = re.compile(r"^remind (?P<who>[a-z']+) (?P<rest>.+)$")
_TELL = re.compile(r"^(?:tell|let) (?P<who>[a-z']+)(?P<know> know)?(?: (?P<priv>privately))?(?: that)? (?P<msg>.+?)"
                   r"(?: (?:when|next time) (?:she|he|they|you) (?:next )?(?:talks?|speaks?|see|hear|sees|hears)"
                   r"(?: to)?(?: you| her| him| them)?(?: next)?)?(?: (?P<priv2>privately))?$")
_LIST = re.compile(r"^(?:what|which) reminders (?:do i have|have i got|are there|are set)"
                   r"|^(?:list|read|tell me) my reminders$|^do i have any reminders$")
_CANCEL = re.compile(r"^(?:cancel|forget|delete|remove|drop) (?:the |my |that )?(?P<w>.+?) reminder$"
                     r"|^(?:cancel|forget|delete|remove) (?:the |my )?reminder (?:to|about|for) (?P<w2>.+)$")
_DIDGET = re.compile(r"^did (?P<who>[a-z']+) get my messages?$")
_READ = re.compile(r"^read (?:me )?my messages?$|^(?:what are|play) my messages$|^do i have (?:any )?messages$")


def parse(text: str, speaker: str | None, names: list[str], now: float) -> object | None:
    """A reminders request, or None if ``text`` is something else. ``names``: enrolled voices."""
    t = _clean(text)
    if _LIST.search(t):
        return Listing()
    if _READ.search(t):
        return ReadMine()
    m = _CANCEL.match(t)
    if m:
        return Cancel(m.group("w") or m.group("w2"))
    m = _DIDGET.match(t)
    if m:
        who = match_name(m.group("who"), names)
        return DidGet(who) if who else Reply(f"I don't know anyone called {m.group('who').capitalize()}.")
    m = _REMIND.match(t)
    if m and m.group("rest").split()[0] in ("to", "that", "at", "in", "tomorrow", "tonight", "today", "this"):
        word = m.group("who")
        if word == "me":
            if not speaker:
                return Reply("I don't know your voice yet, so I can't tell who to remind. "
                             "Say remind, then the name.")
            to = speaker
        else:
            to = match_name(word, names)
            if to is None:
                return Reply(f"I don't know {word.capitalize()}'s voice yet, so I can't remind them. "
                             f"They can say remember my voice as {word.capitalize()}.")
        split = _split_when_thing(m.group("rest"), now)
        if split is None:
            return Reply("When should I remind you? For example: remind me at 4 to call the dentist.")
        due, thing = split
        if word == "me":
            thing = _swap_person(thing)
        return _checked(SetItem(to, thing, due))
    m = _TELL.match(t)
    if m:
        word = m.group("who")
        if word in NOT_NAMES:
            return None
        to = match_name(word, names)
        if to is None:
            if not m.group("know"):
                return None                       # "tell Bob a joke" is for the agent
            return Reply(f"I don't know {word.capitalize()}'s voice yet, so I can't wait for them. "
                         f"I can remind someone at a time instead.")
        return _checked(SetItem(to, m.group("msg"), None, bool(m.group("priv") or m.group("priv2"))))
    return None


def _checked(item: SetItem) -> object:
    if not item.text.strip():
        return Reply("What should I say?")
    if len(item.text) > MAX_TEXT:
        return Reply("That's long; can you say it shorter?")
    return item


# --- the store ------------------------------------------------------------------------------------------------------

@dataclass
class Item:
    id: str
    created: float
    sender: str | None
    to: str
    text: str
    due: float | None
    private: bool = False
    delivered_at: float | None = None
    acked_at: float | None = None
    tries: int = 0
    hinted_at: float | None = None


class Store:
    """JSON file, atomic writes, survives restarts. Not long-term memory: this is a queue with due times."""

    def __init__(self, path: Path | None = None, clock=time.time) -> None:
        self.path = path or PATH
        self._clock = clock
        self.items: list[Item] = self._load()

    def _load(self) -> list[Item]:
        try:
            raw = json.loads(self.path.read_text())
            return [Item(**r) for r in raw]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError):
            return []

    def save(self) -> None:
        now = self._clock()
        self.items = [i for i in self.items if not (i.delivered_at and now - i.delivered_at > KEEP_S)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.path, [asdict(i) for i in self.items])

    def pending(self, to: str | None = None) -> list[Item]:
        return [i for i in self.items if i.delivered_at is None and (to is None or i.to.lower() == to.lower())]

    def add(self, req: SetItem, sender: str | None) -> Item | None:
        """None when the recipient already has MAX_PENDING waiting."""
        if len(self.pending(req.to)) >= MAX_PENDING:
            return None
        item = Item(uuid.uuid4().hex[:8], self._clock(), sender, req.to, req.text, req.due, req.private)
        self.items.append(item)
        self.save()
        return item

    def due(self, now: float) -> list[Item]:
        return sorted((i for i in self.pending() if i.due is not None and i.due <= now), key=lambda i: i.due)

    def messages_for(self, who: str) -> list[Item]:
        return [i for i in self.pending(who) if i.due is None]

    def to_repeat(self, who: str, now: float) -> list[Item]:
        """Timed reminders said once, not acknowledged, within REPEAT_WITHIN_S: said once more."""
        return [i for i in self.items if i.to.lower() == who.lower() and i.due is not None and i.delivered_at
                and i.acked_at is None and i.tries == 1 and now - i.delivered_at <= REPEAT_WITHIN_S]

    def mine(self, who: str) -> list[Item]:
        """Pending things for or from ``who``, timed first."""
        return sorted((i for i in self.pending() if who.lower() in (i.to.lower(), (i.sender or "").lower())),
                      key=lambda i: (i.due is None, i.due or 0))

    def cancel(self, who: str | None, words: str) -> Item | None:
        """The best-matching pending item for or from ``who`` (any if unknown)."""
        want = set(words.split()) - {"the", "a", "my", "to", "about"}
        pool = self.mine(who) if who else self.pending()
        scored = [(len(want & set(i.text.lower().split())), i) for i in pool]
        scored = [s for s in scored if s[0]]
        if not scored:
            return None
        item = max(scored, key=lambda s: s[0])[1]
        self.items.remove(item)
        self.save()
        return item

    def mark(self, items: list[Item], now: float) -> None:
        for i in items:
            i.delivered_at = i.delivered_at or now
            i.tries += 1
        self.save()

    def ack(self, ids: list[str], now: float) -> None:
        for i in self.items:
            if i.id in ids:
                i.acked_at = now
        self.save()

    def last_message(self, sender: str | None, to: str) -> Item | None:
        sent = [i for i in self.items if i.due is None and i.to.lower() == to.lower()
                and (i.sender or "").lower() == (sender or "").lower()]
        return max(sent, key=lambda i: i.created) if sent else None


# --- when to speak, and what to say ---------------------------------------------------------------------------------

def quiet_moment(*, speaking: bool, capturing: bool, queue_empty: bool, since_turn_s: float, art_active: bool,
                 quiet_hours: bool) -> bool:
    """A due reminder is said only when nothing else is going on. The core guard."""
    return (not speaking and not capturing and queue_empty and since_turn_s >= QUIET_AFTER_TURN_S
            and not art_active and not quiet_hours)


def strict_match(ident, to: str, score: float, margin: float) -> bool:
    """A message is read only when voice ID is sure: stricter than 'who is talking' (REMINDERS_PLAN 3.4)."""
    return (ident is not None and (ident.name or "").lower() == to.lower() and ident.score >= score
            and ident.margin >= margin)


def clock_words(t: float, now: float) -> str:
    at, today = datetime.fromtimestamp(t), datetime.fromtimestamp(now).date()
    hm = at.strftime("%-I:%M %p").lower().replace(":00 ", " ")
    if at.date() == today:
        return f"{hm} today"
    if at.date() == today + timedelta(days=1):
        return f"{hm} tomorrow"
    return f"{hm} on {at.strftime('%A')}"


def confirm(item: Item, speaker: str | None, now: float) -> str:
    whom = "you" if speaker and item.to.lower() == speaker.lower() else item.to
    if item.due is None:
        if item.private:
            return f"OK, I'll tell {item.to} I have a private message the next time I hear them."
        return f"OK, I'll tell {item.to} the next time I hear them."
    return f"OK, at {clock_words(item.due, now)} I'll remind {whom} to {item.text}." \
        if not item.text.startswith(("that ", "about ")) else \
        f"OK, at {clock_words(item.due, now)} I'll remind {whom} {item.text}."


def reminder_words(items: list[Item], now: float) -> str:
    parts = []
    for i in items:
        frm = f" from {i.sender}" if i.sender and i.sender.lower() != i.to.lower() else ""
        if i.tries >= 1:
            parts.append(f"{i.to}, earlier I reminded you: {i.text}.")
        elif now - (i.due or now) > LATE_S:
            parts.append(f"{i.to}, earlier, at {clock_words(i.due, now).removesuffix(' today')}, "
                         f"{'you' if not frm else i.sender} asked me to remind you: {i.text}.")
        else:
            parts.append(f"{i.to}, a reminder{frm}: {i.text}.")
    return " ".join(parts)


def message_words(items: list[Item]) -> str:
    public = [i for i in items if not i.private]
    private = [i for i in items if i.private]
    parts = []
    if len(public) == 1:
        i = public[0]
        parts.append(f"By the way, {i.sender or 'someone'} left you a message: {i.text}.")
    elif public:
        parts.append(f"You have {len(public)} messages. " +
                     " ".join(f"From {i.sender or 'someone'}: {i.text}." for i in public))
    if private:
        parts.append(f"I also have {'a private message' if len(private) == 1 else f'{len(private)} private messages'}"
                     f" for you; say read my messages when you're alone.")
    return " ".join(parts)


def listing_words(items: list[Item], who: str, now: float) -> str:
    if not items:
        return "You have no reminders or messages waiting."
    said = []
    for i in items[:5]:
        if i.due is not None:
            target = "you" if i.to.lower() == who.lower() else i.to
            said.append(f"at {clock_words(i.due, now)}, remind {target} to {i.text}")
        else:
            said.append(f"a message for {i.to}" + ("" if i.to.lower() == who.lower() else f": {i.text}"))
    more = f" And {len(items) - 5} more." if len(items) > 5 else ""
    return f"You have {len(items)}: " + "; ".join(said) + "." + more


ACK = re.compile(r"^\W*(?:ok(?:ay)?|got it|thanks?(?: you)?|thank you|will do|on it|yes|yep|done|sure|"
                 r"i know|noted|understood)\b", re.IGNORECASE)


def is_ack(text: str) -> bool:
    return bool(ACK.search(text or ""))
