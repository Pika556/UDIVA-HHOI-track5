from __future__ import annotations

import argparse
import json
from collections import Counter

from .io_utils import read_jsonl, write_json
from .model_panel_schema import extract_json_payload


def _option(value: str | None) -> str:
    return str(value or "").strip().upper()[:1]


def _to_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_one(raw: str) -> dict:
    parsed = extract_json_payload(raw or "")
    return parsed if isinstance(parsed, dict) else {}


def _merge_samples(row: dict) -> tuple[dict, dict]:
    raw_samples = row.get("raw_responses")
    if not isinstance(raw_samples, list) or not raw_samples:
        raw_samples = [row.get("raw_response", "")]

    parsed_samples = [_parse_one(raw) for raw in raw_samples]
    valid = [sample for sample in parsed_samples if _option(sample.get("option"))]
    if not valid:
        return {}, {
            "sample_count": len(raw_samples),
            "parse_ok_count": 0,
            "option_votes": {},
            "split": False,
        }

    option_votes = Counter(_option(sample.get("option")) for sample in valid)
    top_option, top_votes = option_votes.most_common(1)[0]
    top_samples = [sample for sample in valid if _option(sample.get("option")) == top_option]
    timestamps = [
        _to_float(sample.get("timestamp"))
        for sample in top_samples
        if _to_float(sample.get("timestamp")) is not None
    ]
    timestamps.sort()
    representative = dict(top_samples[0])
    if timestamps:
        representative["timestamp"] = timestamps[len(timestamps) // 2]
    confidence_values = [
        _to_float(sample.get("confidence"))
        for sample in top_samples
        if _to_float(sample.get("confidence")) is not None
    ]
    if confidence_values:
        representative["confidence"] = sum(confidence_values) / len(confidence_values)
    representative["option"] = top_option
    needs_visual = any(bool(sample.get("needs_visual_check", False)) for sample in valid)
    split = len(option_votes) > 1
    representative["needs_visual_check"] = bool(needs_visual or split)
    return representative, {
        "sample_count": len(raw_samples),
        "parse_ok_count": len(valid),
        "option_votes": dict(option_votes.most_common()),
        "top_votes": top_votes,
        "split": split,
    }


def merge(args: argparse.Namespace) -> tuple[dict, dict]:
    predictions = {"SEGMENT": {}}
    diagnostics = {"rows": 0, "parse_ok": 0, "items": {}}
    for row in read_jsonl(args.inputs):
        diagnostics["rows"] += 1
        job = row.get("job") or {}
        video_id = job.get("video_id", "")
        effect_id = job.get("effect_id", "")
        parsed, sample_diag = _merge_samples(row)
        option = _option(parsed.get("option"))
        timestamp = _to_float(parsed.get("timestamp"))
        if option:
            diagnostics["parse_ok"] += 1
        else:
            option = _option((job.get("rule_decision") or {}).get("option")) or "A"
        if timestamp is None:
            effect = job.get("effect") or {}
            timestamp = max(0.0, float(effect.get("t_b", 0.0)) - args.fallback_offset)
        predictions["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "option": option,
            "timestamp": round(float(timestamp), 3),
            "family_text_judge": {
                "parse_ok": bool(parsed),
                "confidence": _to_float(parsed.get("confidence")) or 0.0,
                "evidence_type": parsed.get("evidence_type", ""),
                "evidence": parsed.get("evidence", ""),
                "needs_visual_check": bool(parsed.get("needs_visual_check", False)),
                "raw": parsed,
                "sample_diagnostics": sample_diag,
            },
        }
        diagnostics["items"][f"{video_id}:{effect_id}"] = {
            "option": option,
            "timestamp": round(float(timestamp), 3),
            "parse_ok": bool(parsed),
            "confidence": _to_float(parsed.get("confidence")) or 0.0,
            "needs_visual_check": bool(parsed.get("needs_visual_check", False)),
            **sample_diag,
            "error": row.get("error", ""),
        }
    return predictions, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", default="")
    parser.add_argument("--fallback-offset", type=float, default=1.5)
    args = parser.parse_args()
    predictions, diagnostics = merge(args)
    write_json(args.out, predictions)
    if args.diagnostics_out:
        write_json(args.diagnostics_out, diagnostics)
    print(json.dumps({k: diagnostics[k] for k in ["rows", "parse_ok"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
