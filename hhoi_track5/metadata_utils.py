from __future__ import annotations

import csv
from pathlib import Path

from .io_utils import norm_vid


def _first_existing(root: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def _gender_name(value: str) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"m", "male", "man"}:
        return "male"
    if raw in {"f", "female", "woman"}:
        return "female"
    return raw


def _safe_int(value) -> int | None:
    try:
        if value in {None, ""}:
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _read_csv(path: Path | None) -> list[dict]:
    if not path or not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_metadata(metadata_dir: str | Path | None) -> dict[str, dict]:
    """Load session metadata in a tolerant format.

    The development/test folders use files named like parts_spotting.csv and
    sessions_spotting.csv. Some docs refer to parts_segment.csv, so this loader
    searches both naming conventions.
    """
    if not metadata_dir:
        return {}
    root = Path(metadata_dir)
    if not root.exists():
        return {}

    parts_path = _first_existing(root, ["parts*.csv", "*parts*.csv"])
    sessions_path = _first_existing(root, ["sessions*.csv", "*sessions*.csv"])

    parts_by_id: dict[str, dict] = {}
    for row in _read_csv(parts_path):
        pid = str(row.get("ID") or row.get("id") or "").strip()
        if not pid:
            continue
        parts_by_id[pid] = {
            "part_id": pid,
            "gender": _gender_name(row.get("GENDER") or row.get("gender") or ""),
            "age": _safe_int(row.get("AGE") or row.get("age")),
            "country": row.get("COUNTRY") or row.get("country") or "",
            "education": row.get("EDUCATION") or row.get("education") or "",
        }

    sessions: dict[str, dict] = {}
    for row in _read_csv(sessions_path):
        sid = norm_vid(row.get("ID") or row.get("id") or "")
        part1 = str(row.get("PART.1") or row.get("PART_1") or row.get("part1") or "").strip()
        part2 = str(row.get("PART.2") or row.get("PART_2") or row.get("part2") or "").strip()
        a_meta = dict(parts_by_id.get(part1, {}))
        b_meta = dict(parts_by_id.get(part2, {}))
        a_meta.setdefault("part_id", part1)
        b_meta.setdefault("part_id", part2)
        sessions[sid] = {
            "A": a_meta,
            "B": b_meta,
            "session": {
                "id": sid,
                "lego": row.get("LEGO") or "",
                "which_lego": row.get("WHICH_LEGO") or "",
                "language": row.get("LANGUAGE") or "",
                "known": row.get("KNOWN") or "",
                "notes": row.get("NOTES") or "",
            },
        }
    return sessions


MASCULINE_PRONOUNS = {"he", "him", "his", "himself"}
FEMININE_PRONOUNS = {"she", "her", "hers", "herself"}


def pronoun_gender(pronouns: list[str]) -> str:
    values = {str(p).lower() for p in pronouns}
    has_m = bool(values & MASCULINE_PRONOUNS)
    has_f = bool(values & FEMININE_PRONOUNS)
    if has_m and not has_f:
        return "male"
    if has_f and not has_m:
        return "female"
    if has_m and has_f:
        return "mixed"
    return ""


def check_subject_pronoun(parsed_option: dict, session_meta: dict | None) -> dict:
    """Conservative subject-pronoun check.

    We bind gendered pronouns to the grammatical subject of the option. This is
    intentionally conservative because nearest-mention binding is unreliable in
    HHOI option text.
    """
    subject = parsed_option.get("subject") or ""
    label = subject[-1:] if subject.startswith("Participant ") else ""
    p_gender = pronoun_gender(parsed_option.get("pronouns") or [])
    participant = (session_meta or {}).get(label, {}) if label else {}
    subject_gender = participant.get("gender") or ""
    contradiction = bool(
        p_gender in {"male", "female"}
        and subject_gender in {"male", "female"}
        and p_gender != subject_gender
    )
    support = bool(
        p_gender in {"male", "female"}
        and subject_gender in {"male", "female"}
        and p_gender == subject_gender
    )
    return {
        "subject": subject,
        "subject_gender": subject_gender,
        "pronoun_gender": p_gender,
        "pronouns": parsed_option.get("pronouns") or [],
        "contradiction": contradiction,
        "support": support,
    }

