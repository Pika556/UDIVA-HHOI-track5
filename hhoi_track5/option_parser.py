from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable


PARTICIPANT_RE = re.compile(r"\bParticipant\s+([AB])\b", re.IGNORECASE)
BRICK_RE = re.compile(r"\bbrick[_\s-]*(\d+)\b", re.IGNORECASE)
TO_WHOM_RE = re.compile(r"\bto\s+Participant\s+([AB])\b", re.IGNORECASE)
NEAR_WHOM_RE = re.compile(r"\bnear\s+Participant\s+([AB])\b", re.IGNORECASE)
HAND_RE = re.compile(
    r"\b(?:using|with)\s+(?:their\s+)?(left|right|both)\s+(?:hand|hands|finger|fingers)\b|"
    r"\b(left|right|both)\s+(?:hand|hands|finger|fingers)\b|"
    r"\busing\s+gaze\b",
    re.IGNORECASE,
)
STEP_RE = re.compile(r"\bstep\s*#?\s*(\d+)\b", re.IGNORECASE)
PAGE_RE = re.compile(r"\bpages?\s*#?\s*(\d+)(?:\s*(?:-|to|and)\s*(\d+))?\b", re.IGNORECASE)
PRONOUN_RE = re.compile(
    r"\b(he|him|his|himself|she|her|hers|herself)\b",
    re.IGNORECASE,
)
COLOR_RE = re.compile(
    r"\b(?:medium|dark|light)?[-\s]?"
    r"(?:azur|azure|blue|red|yellow|green|black|white|orange|brown|tan|"
    r"grey|gray|stone[-\s]?grey|stone[-\s]?gray|purple|pink)\b",
    re.IGNORECASE,
)


ACTION_ALIASES: list[tuple[str, str]] = [
    ("positive acknowledgement", "positive_acknowledgement"),
    ("negative acknowledgement", "negative_acknowledgement"),
    ("seek confirmation", "seek_confirmation"),
    ("confirm selection", "confirm_selection"),
    ("resolve conflict", "resolve_conflict"),
    ("inspect check", "inspect_check"),
    ("declare step", "declare_step"),
    ("pick up", "pick_up"),
    ("put down", "put_down"),
    ("look at", "look_at"),
    ("point at", "point_at"),
    ("point", "point"),
    ("place", "place"),
    ("placed", "place"),
    ("put", "place"),
    ("attach", "attach"),
    ("attached", "attach"),
    ("detach", "detach"),
    ("move", "move"),
    ("moved", "move"),
    ("rotate", "rotate"),
    ("flip", "flip"),
    ("hold", "hold"),
    ("held", "hold"),
    ("show", "show"),
    ("give", "give"),
    ("take", "take"),
    ("command", "command"),
    ("ask", "ask"),
    ("explain", "explain"),
    ("suggest", "suggest"),
    ("doubt", "doubt"),
    ("agree", "agree"),
    ("praise", "praise"),
    ("prepare", "prepare"),
    ("select", "select"),
    ("verify", "verify"),
    ("express", "express"),
    ("observe", "observe"),
    ("read", "read"),
    ("search", "search"),
    ("reach", "reach"),
]


OBJECT_TERMS = [
    "leaflet",
    "model",
    "instruction",
    "manual",
    "table",
    "brick",
]


SLOT_VERIFIABILITY = {
    "subject": {"level": "high", "weight": 1.0},
    "near_whom": {"level": "high", "weight": 0.9},
    "to_whom": {"level": "medium", "weight": 0.7},
    "hand": {"level": "medium", "weight": 0.7},
    "brick_ids": {"level": "medium", "weight": 0.65},
    "step_ids": {"level": "medium", "weight": 0.6},
    "page_ids": {"level": "medium", "weight": 0.6},
    "color_terms": {"level": "medium", "weight": 0.45},
    "object_terms": {"level": "medium", "weight": 0.55},
    "pronouns": {"level": "medium", "weight": 0.5},
    "primary_action": {"level": "low", "weight": 0.35},
}


def participant_name(letter: str) -> str:
    return f"Participant {letter.upper()}"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _unique_keep_order(values: Iterable[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def extract_actions(text: str) -> list[str]:
    low = f" {_normalize_text(text).lower()} "
    actions = []
    for phrase, name in ACTION_ALIASES:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", low):
            actions.append(name)
    return _unique_keep_order(actions)


def extract_hand(text: str) -> str:
    match = HAND_RE.search(text or "")
    if not match:
        return ""
    raw = next((g for g in match.groups() if g), "")
    if raw:
        return raw.lower()
    if "gaze" in match.group(0).lower():
        return "gaze"
    return ""


def extract_pages(text: str) -> list[str]:
    pages: list[str] = []
    for first, second in PAGE_RE.findall(text or ""):
        if first:
            pages.append(first)
        if second:
            pages.append(second)
    return _unique_keep_order(pages)


def extract_pronouns(text: str) -> list[str]:
    return _unique_keep_order(p.lower() for p in PRONOUN_RE.findall(text or ""))


def extract_color_terms(text: str) -> list[str]:
    values = []
    for match in COLOR_RE.findall(text or ""):
        value = re.sub(r"\s+", "-", match.lower())
        values.append(value)
    return _unique_keep_order(values)


def parse_option_text(text: str, label: str = "") -> dict:
    """Parse one HHOI option/effect sentence into stable, lightweight slots."""
    clean = _normalize_text(text)
    participants = [participant_name(p) for p in PARTICIPANT_RE.findall(clean)]
    bricks = [f"brick_{num}" for num in BRICK_RE.findall(clean)]
    actions = extract_actions(clean)
    to_match = TO_WHOM_RE.search(clean)
    near_match = NEAR_WHOM_RE.search(clean)
    object_terms = [
        term
        for term in OBJECT_TERMS
        if re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", clean, flags=re.IGNORECASE)
    ]
    return {
        "label": label,
        "text": clean,
        "subject": participants[0] if participants else "",
        "participants": _unique_keep_order(participants),
        "primary_action": actions[0] if actions else "",
        "actions": actions,
        "brick_ids": _unique_keep_order(bricks),
        "step_ids": _unique_keep_order(STEP_RE.findall(clean)),
        "page_ids": extract_pages(clean),
        "color_terms": extract_color_terms(clean),
        "pronouns": extract_pronouns(clean),
        "object_terms": _unique_keep_order(object_terms),
        "to_whom": participant_name(to_match.group(1)) if to_match else "",
        "near_whom": participant_name(near_match.group(1)) if near_match else "",
        "hand": extract_hand(clean),
    }


def parse_options(options: dict[str, str]) -> dict[str, dict]:
    return {str(label): parse_option_text(text, str(label)) for label, text in sorted(options.items())}


def _canonical_slot_value(value) -> str:
    if isinstance(value, list):
        return ", ".join(value)
    return str(value or "")


def diff_option_slots(parsed_options: dict[str, dict], slots: Iterable[str] | None = None) -> dict:
    slots = list(slots or SLOT_VERIFIABILITY.keys())
    contested = {}
    pattern = []
    for slot in slots:
        buckets: dict[str, list[str]] = defaultdict(list)
        for label, parsed in parsed_options.items():
            buckets[_canonical_slot_value(parsed.get(slot))].append(label)
        if len(buckets) <= 1:
            continue
        non_empty = {k: v for k, v in buckets.items() if k}
        values = {k if k else "__missing__": v for k, v in sorted(buckets.items())}
        meta = SLOT_VERIFIABILITY.get(slot, {"level": "unknown", "weight": 0.0})
        contested[slot] = {
            "values": values,
            "non_empty_values": sorted(non_empty.keys()),
            "verifiability": meta["level"],
            "weight": meta["weight"],
        }
        pattern.append(slot)
    return {
        "contested_slots": contested,
        "contested_slot_count": len(contested),
        "single_slot_perturbation": len(contested) == 1,
        "pattern": "+".join(pattern) if pattern else "none",
        "weighted_verifiability": sum(v["weight"] for v in contested.values()),
    }


def option_focus_slots(label: str, parsed: dict, diff: dict) -> dict[str, str]:
    focus = {}
    for slot in diff.get("contested_slots", {}):
        value = _canonical_slot_value(parsed.get(slot))
        focus[slot] = value or "__missing__"
    return focus


def build_option_queries(effect: dict, options: dict[str, str], parsed_options: dict[str, dict], diff: dict) -> dict[str, str]:
    effect_desc = effect.get("description", "")
    queries = {}
    for label, option_text in sorted(options.items()):
        focus = option_focus_slots(label, parsed_options[label], diff)
        focus_text = "; ".join(f"{slot}={value}" for slot, value in focus.items()) or "no contested slot"
        queries[label] = (
            f"Find evidence before/around the effect that matches option {label}. "
            f"Effect: {effect_desc}. Option: {option_text}. "
            f"Focus only on contested attributes: {focus_text}."
        )
    return queries


def analyze_options(effect: dict, options: dict[str, str]) -> dict:
    parsed = parse_options(options)
    diff = diff_option_slots(parsed)
    return {
        "parsed_options": parsed,
        "option_diff": diff,
        "option_guided_queries": build_option_queries(effect, options, parsed, diff),
    }
