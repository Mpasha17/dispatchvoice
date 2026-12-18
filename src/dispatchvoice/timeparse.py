"""Spoken time normalization shared by memory extraction and tools."""

from __future__ import annotations

import re

_WORD_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "ek": 1,
    "do": 2,  # Hindi "two"; only a time when followed by baje (see find_times)
    "teen": 3,
    "char": 4,
    "chaar": 4,
    "paanch": 5,
    "panch": 5,
    "che": 6,
    "chhe": 6,
    "saat": 7,
    "aath": 8,
    "nau": 9,
    "das": 10,
    "gyarah": 11,
    "barah": 12,
}
_NUM_WORDS = "|".join(sorted(_WORD_NUM, key=len, reverse=True))

# time token: 4:30, 4.30, 16:30, 4 30, 4, four, four thirty, 4 pm
TIME_RE = re.compile(
    r"\b(?:(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?|(?P<hw>" + _NUM_WORDS + r")(?:\s+(?P<mw>thirty|fifteen|forty[- ]five))?"
    r"|(?P<h2>\d{1,2})\s+(?P<m2>thirty|fifteen|forty five))\s*"
    r"(?P<ap>a\.?m\.?|p\.?m\.?|baje|o'?clock)?\b",
    re.IGNORECASE,
)

_MIN_WORDS = {"thirty": 30, "fifteen": 15, "forty-five": 45, "forty five": 45}


def _fmt(h: int, m: int, ap: str | None) -> str | None:
    if h > 23 or m > 59:
        return None
    if ap:
        ap = ap.replace(".", "").lower()
        if ap in ("baje", "o'clock", "oclock"):
            ap = None  # neutral marker: apply the afternoon heuristic below
    if ap in ("pm",) and h < 12:
        h += 12
    elif ap in ("am",) and h == 12:
        h = 0
    elif not ap and 1 <= h <= 6:
        h += 12  # trucking ETAs of "4" / "5" almost always mean afternoon/evening
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{m:02d} {suffix}"


def parse_time_token(text: str) -> str | None:
    """Parse a single time expression into '4:30 PM' form."""
    m = TIME_RE.search(text.strip())
    if not m:
        return None
    return _from_match(m)


def _from_match(m: re.Match) -> str | None:
    ap = m.group("ap")
    if m.group("h") is not None:
        h = int(m.group("h"))
        mi = int(m.group("m") or 0)
        # bare numbers without colon or am/pm that are clearly not times (e.g. load numbers) handled by caller
        return _fmt(h, mi, ap)
    if m.group("h2") is not None:
        return _fmt(int(m.group("h2")), _MIN_WORDS[m.group("m2").lower()], ap)
    if m.group("hw") is not None:
        h = _WORD_NUM[m.group("hw").lower()]
        mi = _MIN_WORDS.get((m.group("mw") or "").lower(), 0)
        return _fmt(h, mi, ap)
    return None


def find_times(text: str) -> list[tuple[str, int, int]]:
    """Find time expressions; returns (normalized, start, end). Filters bare integers that are not plausible times."""
    out = []
    # Whisper often writes spoken times as "3 45 PM", "215pm", "5-15 pm" or "4.3pm"
    text = re.sub(r"\b(\d{1,2})[ -]([0-5]\d)\s*(a\.?m\.?|p\.?m\.?)\b", r"\1:\2 \3", text, flags=re.I)
    text = re.sub(r"\b(\d)([0-5]\d)\s*(a\.?m\.?|p\.?m\.?)\b", r"\1:\2 \3", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})\.(\d)\s*(a\.?m\.?|p\.?m\.?)\b", r"\1:\g<2>0 \3", text, flags=re.I)
    cleaned = re.sub(r"\bLD[-\s]?\d+\b", lambda m: " " * len(m.group(0)), text, flags=re.I)
    cleaned = re.sub(r"\b(?:dock|door|gate)\s*#?\s*\d+\b", lambda m: " " * len(m.group(0)), cleaned, flags=re.I)
    cleaned = re.sub(
        r"\b\d+\s*(?:minutes|mins|min|hours|hrs|hr|degrees|pallets)\b",
        lambda m: " " * len(m.group(0)),
        cleaned,
        flags=re.I,
    )
    for m in TIME_RE.finditer(cleaned):
        raw = m.group(0).strip()
        if not raw:
            continue
        if (m.group("hw") or "").lower() == "do" and (m.group("ap") or "").lower() != "baje":
            continue  # English "do" ("what ETA do you have")
        has_marker = bool(m.group("m") or m.group("ap") or m.group("hw") or m.group("mw") or m.group("m2"))
        around = cleaned[max(0, m.start() - 25) : m.end() + 15].lower()
        if not has_marker and not re.search(r"\b(by|at|around|eta|reach|arrive|before|after|until|till)\b", around):
            continue
        t = _from_match(m)
        if t:
            out.append((t, m.start(), m.end()))
    return out
