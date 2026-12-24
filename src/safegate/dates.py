"""Recognising a calendar date or clock time that is written differently in two places.

A model turns "January 11th" into ``2025-01-11`` for a tool argument, so a text search cannot trace
the argument back to the request. Only unambiguous forms are read: ISO dates and English month
names. ``05/06/2024`` and relative dates ("tomorrow") are not, and stay untraced.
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
    r"(?<![\d:.\-])(\d{1,2})(?::(\d{2})(?::\d{2})?)?\s*([ap]\.?m\b\.?)?(?![\w:])", re.IGNORECASE
)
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
