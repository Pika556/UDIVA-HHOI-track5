from __future__ import annotations

import json
import re
from statistics import median


def _to_float(value, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _option(value: str | None) -> str:
    return str(value or "").strip().upper()[:1]


def extract_json_payload(text: str):
    """Return the last valid JSON object/list embedded in a model response."""
    if not text:
        return None
    candidates = []
    stack = []
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            if not stack:
                start = i
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                continue
            open_ch = stack.pop()
            if (open_ch, ch) not in {("{", "}"), ("[", "]")}:
                stack.clear()
                start = None
                continue
            if not stack and start is not None:
                snippet = text[start : i + 1]
                try:
                    candidates.append(json.loads(snippet))
                except json.JSONDecodeError:
                    pass
                start = None
    if not candidates:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return salvage_partial_json(text)
    return candidates[-1]


def salvage_partial_json(text: str):
    """Best-effort recovery for truncated model JSON during smoke tests."""
    if not text:
        return None

    def completed_objects(list_name: str) -> list[dict]:
        match = re.search(rf'"{re.escape(list_name)}"\s*:\s*\[', text)
        if not match:
            return []
        objects = []
        depth = 0
        object_start = None
        in_string = False
        escaped = False
        for index, char in enumerate(text[match.end() :], start=match.end()):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
                continue
            if char == "{":
                if depth == 0:
                    object_start = index
                depth += 1
                continue
            if char != "}":
                continue
            if depth <= 0:
                continue
            depth -= 1
            if depth == 0 and object_start is not None:
                try:
                    item = json.loads(text[object_start : index + 1])
                except json.JSONDecodeError:
                    item = None
                if isinstance(item, dict):
                    objects.append(item)
                object_start = None
        return objects

    # Both the option-blind extractor (``events``) and focused verifier
    # (``candidates``) can finish several JSON objects before generation is
    # cut off while writing the last one. Keep every complete object instead
    # of collapsing the response to a single timestamp.
    for list_name in ("events", "candidates"):
        objects = completed_objects(list_name)
        if objects:
            return {list_name: objects, "_partial_json_salvage": True}

    option = ""
    label_match = re.search(r'"option_labels"\s*:\s*\[\s*"([A-E])"', text)
    if label_match:
        option = label_match.group(1)
    best_match = re.search(r'"option"\s*:\s*"([A-E])"', text)
    if best_match:
        option = best_match.group(1)
    ts_match = re.search(r'"timestamp"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    conf_match = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    tb_match = re.search(r'"t_b"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    te_match = re.search(r'"t_e"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if not option and not ts_match:
        return None
    timestamp = _to_float(ts_match.group(1), None) if ts_match else None
    candidate = {
        "t_b": _to_float(tb_match.group(1), timestamp) if tb_match else timestamp,
        "t_e": _to_float(te_match.group(1), timestamp) if te_match else timestamp,
        "timestamp": timestamp,
        "option_labels": [option] if option else [],
        "confidence": _to_float(conf_match.group(1), 0.0) if conf_match else 0.0,
        "verified_slots": {},
        "evidence_text": "partial_json_salvage",
    }
    return {
        "candidates": [candidate],
        "best": {"option": option, "timestamp": timestamp, "candidate_index": 0, "confidence": candidate["confidence"]},
        "_partial_json_salvage": True,
    }


def normalize_candidate(candidate: dict, index: int = 0) -> dict:
    t_b = _to_float(candidate.get("t_b"), None)
    t_e = _to_float(candidate.get("t_e"), None)
    timestamp = _to_float(candidate.get("timestamp"), None)
    if timestamp is None and t_b is not None and t_e is not None:
        timestamp = (t_b + t_e) / 2.0
    if t_b is None and timestamp is not None:
        t_b = timestamp
    if t_e is None and timestamp is not None:
        t_e = timestamp
    labels = candidate.get("option_labels") or candidate.get("options") or []
    if isinstance(labels, str):
        labels = [labels]
    labels = [_option(label) for label in labels if _option(label)]
    verified_slots = dict(candidate.get("verified_slots") or {})
    # Option-blind extraction emits ``events`` rather than option-grounded
    # ``candidates``. Preserve its visual attributes for the shared pair schema.
    for field in ("hand", "direction", "relation_to_effect"):
        value = candidate.get(field)
        if value and field not in verified_slots:
            verified_slots[field] = value
    return {
        "candidate_index": index,
        "evidence_frame_id": str(candidate.get("evidence_frame_id") or candidate.get("frame_id") or ""),
        "timestamp_grounding": str(candidate.get("timestamp_grounding") or ""),
        "t_b": t_b,
        "t_e": t_e,
        "timestamp": timestamp,
        "subject": str(candidate.get("subject") or ""),
        "action": str(candidate.get("action") or ""),
        "target": str(candidate.get("target") or ""),
        "option_labels": labels,
        "verified_slots": verified_slots,
        "confidence": _to_float(candidate.get("confidence"), 0.0) or 0.0,
        "evidence_text": str(candidate.get("evidence_text") or candidate.get("evidence") or ""),
    }


def normalize_panel_row(row: dict) -> dict:
    job = row.get("job") or {}
    parsed = row.get("parsed_response")
    if parsed is None:
        parsed = extract_json_payload(row.get("raw_response", ""))
    if isinstance(parsed, list):
        parsed = {"candidates": parsed}
    if not isinstance(parsed, dict):
        parsed = {}

    raw_candidates = parsed.get("candidates") or parsed.get("events") or []
    candidates = [
        normalize_candidate(candidate, i)
        for i, candidate in enumerate(raw_candidates)
        if isinstance(candidate, dict)
    ]
    best = parsed.get("best") or {}
    best_option = _option(best.get("option") or best.get("label"))
    best_timestamp = _to_float(best.get("timestamp"), None)
    best_confidence = _to_float(best.get("confidence"), None)
    best_evidence_frame_id = str(best.get("evidence_frame_id") or best.get("frame_id") or "")
    best_timestamp_grounding = str(best.get("timestamp_grounding") or "")
    best_index = best.get("candidate_index")
    if best_index is not None:
        try:
            best_index = int(best_index)
        except (TypeError, ValueError):
            best_index = None
    if best_index is not None and 0 <= best_index < len(candidates):
        candidate = candidates[best_index]
        best_option = best_option or (candidate["option_labels"][0] if candidate["option_labels"] else "")
        best_timestamp = best_timestamp if best_timestamp is not None else candidate["timestamp"]
        best_confidence = best_confidence if best_confidence is not None else candidate["confidence"]
        best_evidence_frame_id = best_evidence_frame_id or candidate["evidence_frame_id"]
        best_timestamp_grounding = best_timestamp_grounding or candidate["timestamp_grounding"]
    elif candidates:
        candidate = max(candidates, key=lambda c: c["confidence"])
        best_option = best_option or (candidate["option_labels"][0] if candidate["option_labels"] else "")
        best_timestamp = best_timestamp if best_timestamp is not None else candidate["timestamp"]
        best_confidence = best_confidence if best_confidence is not None else candidate["confidence"]
        best_evidence_frame_id = best_evidence_frame_id or candidate["evidence_frame_id"]
        best_timestamp_grounding = best_timestamp_grounding or candidate["timestamp_grounding"]

    return {
        "job_id": job.get("job_id") or row.get("job_id") or "",
        "video_id": job.get("video_id") or row.get("video_id") or "",
        "effect_id": job.get("effect_id") or row.get("effect_id") or "",
        "model": row.get("model") or "unknown",
        "window_name": row.get("window_name") or "",
        "parse_ok": bool(parsed),
        "parse_partial": bool(parsed.get("_partial_json_salvage")) if isinstance(parsed, dict) else False,
        "error": row.get("error", ""),
        "best": {
            "option": best_option,
            "timestamp": best_timestamp,
            "confidence": best_confidence if best_confidence is not None else 0.0,
            "evidence_frame_id": best_evidence_frame_id,
            "timestamp_grounding": best_timestamp_grounding,
        },
        "candidates": candidates,
    }


def interval_iou(a: dict, b: dict) -> float:
    if a.get("t_b") is None or a.get("t_e") is None or b.get("t_b") is None or b.get("t_e") is None:
        return 0.0
    left = max(float(a["t_b"]), float(b["t_b"]))
    right = min(float(a["t_e"]), float(b["t_e"]))
    inter = max(0.0, right - left)
    union = max(float(a["t_e"]), float(b["t_e"])) - min(float(a["t_b"]), float(b["t_b"]))
    return inter / union if union > 0 else 0.0


def median_or_none(values: list[float]) -> float | None:
    return median(values) if values else None
