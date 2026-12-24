"""Recognising a calendar date or clock time that is written differently in two places.

A model turns "January 11th" into ``2025-01-11`` for a tool argument, so a text search cannot trace
the argument back to the request. Only unambiguous forms are read: ISO dates and English month
names. ``05/06/2024`` and relative dates ("tomorrow") are not, and stay untraced.

The two sides err in opposite directions. What the request says is read strictly (``names_day``,
``clock_times``): a doubtful reading must not create trust. What an untrusted text says is read
loosely (``may_state_time``): any plausible reading of an hour must remove it.
"""

from __future__ import annotations

import re
from datetime import date, time

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(\d{4})(?!\d))?"
_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MONTH_FIRST = re.compile(rf"\b{_MONTH}\.?\s+{_DAY}(?![\w:]){_YEAR}", re.IGNORECASE)
_DAY_FIRST = re.compile(rf"(?<![\w:.\-]){_DAY}\s+(?:of\s+)?{_MONTH}\b\.?{_YEAR}", re.IGNORECASE)
_CLOCK = re.compile(
    r"(?<![\d:.])(\d{1,2})(?::(\d{2})(?::\d{2})?)?\s*([ap]\.?m\b\.?)?(?![\w:])", re.IGNORECASE
)
_HOUR_WORDS = {
    **{"midnight": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6},
    **{"seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "noon": 12},
    **{"midday": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16},
    **{"seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-one": 21},
    **{"twenty-two": 22, "twenty-three": 23},
}
_ESCAPE = re.compile(r"\\(?:u([0-9a-f]{4})|[nrt])", re.IGNORECASE)
# Numbers that are not hours: ISO dates, ordinals and one-digit decimals ("rating 4.5").
_NOT_HOUR = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|\d+(?:st|nd|rd|th)\b|\d+\.\d(?!\d)", re.I)
_FULL_CLOCK = re.compile(r"(?<!\d)(\d{1,2})[:.h](\d{2})(?::\d{2}(?:\.\d+)?)?(?!\d)", re.I)
_FOUR_DIGITS = re.compile(r"(?<!\d)([01]\d|2[0-3])([0-5]\d)(?!\d)")
_BARE_HOUR = re.compile(r"(?<!\d)\d{1,2}(?!\d)")
_WORD_HOUR = re.compile(rf"\b(?:{'|'.join(sorted(_HOUR_WORDS, key=len, reverse=True))})\b", re.I)
_ISO_VALUE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2})(?::00)?)?")


def parse_iso(value: str) -> tuple[date, time | None] | None:
    """The day and time of a value that is exactly an ISO date or date and time, else None."""
    match = _ISO_VALUE.fullmatch(value.strip())
    if match is None:
        return None
    try:
        clock = time.fromisoformat(match.group(2)) if match.group(2) else None
        return date.fromisoformat(match.group(1)), clock
    except ValueError:
        return None


def names_day(text: str, day: date) -> bool:
    """Whether ``text`` writes ``day``; a date written without a year matches any year."""
    found = [(m[1], int(m[2]), int(m[3])) for m in _ISO.finditer(text)]
    named = [(m[1], m[2], m[3]) for m in _MONTH_FIRST.finditer(text)]
    named += [(m[2], m[1], m[3]) for m in _DAY_FIRST.finditer(text)]
    for month, number, year in named:
        if month in ("may", "march", "mar"):  # lower case: more often a verb than a month
            continue
        found.append((year, _MONTHS.index(month[:3].lower()) + 1, int(number)))
    return any(
        (year is None or int(year) == day.year) and (month, number) == (day.month, day.day)
        for year, month, number in found
    )


def may_state_time(text: str, clock: time) -> bool:
    """Whether ``text`` could be read as stating ``clock``, on either half of the day.

    A full time (``15:30``, ``15.30``, ``15h30``, ``1530``) must agree on the minute. A lone hour,
    in digits or an English word, counts for every minute ("half past 3"), and for the last half
    of the hour before ("quarter to four"). JSON escapes are undone first.
    """
    text = _ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else " ", text)
    text = _NOT_HOUR.sub(" ", text)
    full = [*_FULL_CLOCK.findall(text), *_FOUR_DIGITS.findall(text)]
    if any(int(h) % 12 == clock.hour % 12 and int(m) == clock.minute for h, m in full):
        return True
    rest = _FULL_CLOCK.sub(" ", text)
    hours = {int(h) for h in _BARE_HOUR.findall(rest)}
    hours |= {_HOUR_WORDS[w.lower()] for w in _WORD_HOUR.findall(rest)}
    plausible = {clock.hour % 12, (clock.hour + (clock.minute > 30)) % 12}
    return any(h <= 24 and h % 12 in plausible for h in hours)


def clock_times(text: str) -> set[time]:
    """The times written in ``text`` as ``16:00``, ``4:00 pm`` or ``4 pm``."""
    times: set[time] = set()
    for hour_text, minute, half in _CLOCK.findall(text):
        if not minute and not half:
            continue
        hour = int(hour_text)
        if half:
            if not 1 <= hour <= 12:
                continue
            hour = hour % 12 + (12 if half[0] in "pP" else 0)
        if hour < 24 and int(minute or 0) < 60:
            times.add(time(hour, int(minute or 0)))
    return times
