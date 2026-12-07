"""Evidence verification rules, kept free of I/O so they are easy to unit-test.

A drafted finding passes only if:
  1. every referenced log id exists in the store,
  2. every number and timestamp in the explanation/action appears in the fact sheet (allowing percent and rounding forms),
  3. it names no service other than the one in the fact sheet,
  4. it does not call something a confirmed incident unless the status is "confirmed incident",
  5. any quoted log text is a substring of a real evidence line.
If wording from a language model fails, the deterministic wording is restored and the reason is recorded.
"""
from __future__ import annotations

import json
import re

TS_RX = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?|(?<![\d:])\d{2}:\d{2}(?::\d{2})?(?![\d:])")
NUM_RX = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")
QUOTE_RX = re.compile(r"\"([^\"]{12,})\"")
CONFIRMED_RX = re.compile(r"\bconfirmed (?:incident|outage|failure)\b", re.I)
NEGATED_CONFIRMED_RX = re.compile(r"\bnot (?:a |yet )?confirmed\b", re.I)


def _to_float(tok: str) -> float | None:
    try:
        return float(tok.rstrip("%").replace(",", ""))
    except ValueError:
        return None


def _timestamps(text: str) -> list[str]:
    return [t.replace("T", " ") for t in TS_RX.findall(text)]


def unknown_timestamps(text: str, facts: dict) -> list[str]:
    """Timestamps in the text must be (a prefix of) a timestamp in the facts."""
    known = _timestamps(json.dumps(facts, default=str))
    # a full date must be a prefix of a known timestamp; a bare clock time must occur inside one
    return [t for t in _timestamps(text)
            if not any((k.startswith(t) if "-" in t else t in k) for k in known)]


def allowed_numbers(facts: dict) -> set[float]:
    """All numbers that occur in the fact sheet, plus their percent and rounded forms."""
    out: set[float] = set()
    for tok in NUM_RX.findall(TS_RX.sub(" ", json.dumps(facts, default=str))):
        v = _to_float(tok)
        if v is None:
            continue
        for x in (v, v * 100 if abs(v) <= 1 else v):
            for d in (0, 1, 2):
                out.add(round(x, d))
            out.add(round(x, 2))
    return out


def unknown_numbers(text: str, facts: dict) -> list[str]:
    allowed = allowed_numbers(facts)
    bad = []
    for tok in NUM_RX.findall(TS_RX.sub(" ", text)):
        v = _to_float(tok)
        if v is None:
            continue
        if not any(abs(v - a) <= max(0.051, abs(a) * 0.005) for a in allowed):
            bad.append(tok)
    return bad


def check_text(text: str, facts: dict, known_services: set[str], evidence_messages: list[str]) -> list[str]:
    """Return the list of rule violations for one piece of generated text (empty list = passes)."""
    problems = []
    nums = unknown_numbers(text, facts)
    if nums:
        problems.append(f"numbers not in the facts: {', '.join(nums[:5])}")
    ts = unknown_timestamps(text, facts)
    if ts:
        problems.append(f"timestamps not in the facts: {', '.join(ts[:3])}")
    others = [s for s in known_services if s != facts.get("service") and re.search(rf"\b{re.escape(s)}\b", text)]
    if others:
        problems.append(f"mentions other services: {', '.join(sorted(others))}")
    if (CONFIRMED_RX.search(text) and not NEGATED_CONFIRMED_RX.search(text)
            and facts.get("status") != "confirmed incident"):
        problems.append("claims a confirmed incident without enough evidence")
    for q in QUOTE_RX.findall(text):
        if not any(q.rstrip(".").strip() in m for m in evidence_messages):
            problems.append("quotes a log message that is not in the evidence")
            break
    return problems


def missing_ids(referenced: list[int], existing: set[int]) -> list[int]:
    return [i for i in referenced if int(i) not in existing]
