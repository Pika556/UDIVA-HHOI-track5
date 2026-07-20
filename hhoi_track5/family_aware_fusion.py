from __future__ import annotations

import argparse
import json

from .io_utils import load_json, norm_vid, read_jsonl, write_json
from .model_panel_schema import normalize_panel_row


def _option(value: str | None) -> str:
    return str(value or "").strip().upper()[:1]


def load_predictions(path: str) -> dict[tuple[str, str], dict]:
    if not path:
        return {}
    obj = load_json(path)
    out = {}
    for video_key, effects in obj.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        for effect_id, pred in effects.items():
            out[(video_id, effect_id)] = {
                "option": _option(pred.get("option") or pred.get("predicted_option") or pred.get("label")),
                "timestamp": pred.get("timestamp", pred.get("predicted_cause_timestamp")),
                "raw": pred,
            }
    return out


def load_rule_details(path: str) -> dict[tuple[str, str], dict]:
    obj = load_json(path)
    out = {}
    for video_key, effects in obj.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        for effect_id, row in effects.items():
            out[(video_id, effect_id)] = row
    return out


def load_keys_jsonl(paths: list[str] | None) -> set[tuple[str, str]] | None:
    if not paths:
        return None
    keys: set[tuple[str, str]] = set()
    for path in paths:
        for row in read_jsonl(path):
            normalized = normalize_panel_row(row)
            video_id = norm_vid(normalized.get("video_id", ""))
            effect_id = str(normalized.get("effect_id") or "")
            if video_id and effect_id:
                keys.add((video_id, effect_id))
    return keys


def _to_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def choose_option(rule_row: dict, base: dict | None, text: dict | None, args: argparse.Namespace) -> tuple[str, str, dict]:
    decision = rule_row.get("decision") or {}
    rule_option = _option(decision.get("option"))
    base_option = _option((base or {}).get("option"))
    text_option = _option((text or {}).get("option"))
    eliminated = set(decision.get("eliminated") or [])
    source = "rule_fallback"
    debug = {
        "rule_source": decision.get("source", ""),
        "rule_lock": bool(decision.get("lock")),
        "rule_confidence": float(decision.get("confidence") or 0.0),
        "base_option": base_option,
        "text_option": text_option,
        "eliminated": sorted(eliminated),
    }

    text_raw = (text or {}).get("raw") or {}
    text_judge = text_raw.get("family_text_judge") or {}
    text_conf = float(
        text_raw.get("confidence")
        or text_judge.get("confidence")
        or (text or {}).get("confidence")
        or 0.0
    )
    text_needs_visual = bool(text_judge.get("needs_visual_check", False))
    if (
        args.allow_hard_elimination_override
        and base_option
        and base_option in eliminated
        and rule_option
        and rule_option not in eliminated
    ):
        return rule_option, "rule_hard_eliminated_base", debug

    if (
        decision.get("lock")
        and float(decision.get("confidence") or 0.0) >= args.min_rule_lock_confidence
        and rule_option
    ):
        return rule_option, f"rule_{decision.get('source', 'lock')}", debug

    if (
        args.allow_text_option_override
        and text_option
        and text_conf >= args.min_text_confidence
        and text_option not in eliminated
        and not text_needs_visual
    ):
        return text_option, "text_judge", debug

    if base_option and base_option not in eliminated:
        return base_option, "base", debug

    if rule_option:
        return rule_option, "rule_nonlock_fallback", debug

    return "A", "alphabetical_fallback", debug


def choose_timestamp(
    option: str,
    rule_row: dict,
    base: dict | None,
    text: dict | None,
    timestamp_pred: dict | None,
    transcript: dict | None,
    args: argparse.Namespace,
) -> tuple[float | None, str]:
    base_timestamp = _to_float((base or {}).get("timestamp"))
    text_timestamp = _to_float((text or {}).get("timestamp"))
    text_option = _option((text or {}).get("option"))
    text_raw = (text or {}).get("raw") or {}
    text_judge = text_raw.get("family_text_judge") or {}
    text_diag = text_judge.get("sample_diagnostics") or {}
    text_conf = float(text_judge.get("confidence") or text_raw.get("confidence") or 0.0)
    text_needs_visual = bool(text_judge.get("needs_visual_check", False))
    text_split = bool(text_diag.get("split", False))
    text_top_votes = int(text_diag.get("top_votes") or 0)
    text_sample_count = int(text_diag.get("sample_count") or 0)
    text_evidence_type = str(text_judge.get("evidence_type") or "")

    if (
        args.allow_text_timestamp_refine
        and base_timestamp is not None
        and text_timestamp is not None
        and (not text_option or text_option == option)
        and text_conf >= args.min_text_timestamp_confidence
        and not text_needs_visual
        and not text_split
        and (text_sample_count == 0 or text_top_votes == text_sample_count)
        and text_evidence_type in {"transcript", "family"}
        and abs(text_timestamp - base_timestamp) <= args.max_text_timestamp_shift
    ):
        return round(text_timestamp, 3), "text_timestamp_refine"

    candidates = [
        ("timestamp_pred", timestamp_pred),
        ("base", base),
        ("transcript", transcript),
        ("text_judge", text),
    ]
    for source, pred in candidates:
        if not pred:
            continue
        pred_option = _option(pred.get("option"))
        timestamp = _to_float(pred.get("timestamp"))
        if timestamp is not None and (not pred_option or pred_option == option):
            return round(timestamp, 3), source
    timestamp = _to_float(rule_row.get("timestamp"))
    if timestamp is not None:
        return round(timestamp, 3), "rule_prior"
    effect = rule_row.get("effect") or {}
    return round(max(0.0, float(effect.get("t_b", 0.0)) - 1.5), 3), "effect_prior"


def build(args: argparse.Namespace) -> tuple[dict, dict]:
    rule_rows = load_rule_details(args.rule_prior)
    base_predictions = load_predictions(args.base_predictions)
    text_predictions = load_predictions(args.text_predictions)
    timestamp_predictions = load_predictions(args.timestamp_predictions)
    transcript_predictions = load_predictions(args.transcript_predictions)
    keys = load_keys_jsonl(args.keys_jsonl)

    predictions = {"SEGMENT": {}}
    diagnostics = {"n": 0, "source_counts": {}, "timestamp_source_counts": {}, "items": {}}
    source_counts: dict[str, int] = {}
    ts_counts: dict[str, int] = {}

    for key, rule_row in sorted(rule_rows.items()):
        if keys is not None and key not in keys:
            continue
        video_id, effect_id = key
        option, source, debug = choose_option(
            rule_row,
            base_predictions.get(key),
            text_predictions.get(key),
            args,
        )
        timestamp, ts_source = choose_timestamp(
            option,
            rule_row,
            base_predictions.get(key),
            text_predictions.get(key),
            timestamp_predictions.get(key),
            transcript_predictions.get(key),
            args,
        )
        source_counts[source] = source_counts.get(source, 0) + 1
        ts_counts[ts_source] = ts_counts.get(ts_source, 0) + 1
        predictions["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "option": option,
            "timestamp": timestamp,
            "family_aware_fusion": {
                "option_source": source,
                "timestamp_source": ts_source,
                **debug,
            },
        }
        diagnostics["items"][f"{video_id}:{effect_id}"] = {
            "option": option,
            "timestamp": timestamp,
            "option_source": source,
            "timestamp_source": ts_source,
            **debug,
        }
    diagnostics["n"] = sum(len(effects) for effects in predictions["SEGMENT"].values())
    diagnostics["source_counts"] = dict(sorted(source_counts.items()))
    diagnostics["timestamp_source_counts"] = dict(sorted(ts_counts.items()))
    return predictions, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule-prior", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", default="")
    parser.add_argument("--base-predictions", default="")
    parser.add_argument("--text-predictions", default="")
    parser.add_argument("--timestamp-predictions", default="")
    parser.add_argument("--transcript-predictions", default="")
    parser.add_argument(
        "--keys-jsonl",
        nargs="*",
        default=None,
        help="Emit only keys present in these JSONL artifacts while retaining full rule context.",
    )
    parser.add_argument("--min-rule-lock-confidence", type=float, default=0.7)
    parser.add_argument("--min-text-confidence", type=float, default=0.9)
    parser.add_argument("--allow-text-option-override", action="store_true")
    parser.add_argument(
        "--allow-text-timestamp-refine",
        action="store_true",
        help="Allow very small, high-confidence same-option text timestamp refinements.",
    )
    parser.add_argument("--min-text-timestamp-confidence", type=float, default=0.9)
    parser.add_argument("--max-text-timestamp-shift", type=float, default=0.3)
    parser.add_argument(
        "--allow-hard-elimination-override",
        action="store_true",
        help="Allow noisy rule eliminations to override the base option. Off by default.",
    )
    args = parser.parse_args()
    predictions, diagnostics = build(args)
    write_json(args.out, predictions)
    if args.diagnostics_out:
        write_json(args.diagnostics_out, diagnostics)
    print(json.dumps({k: diagnostics[k] for k in ["n", "source_counts", "timestamp_source_counts"]}, indent=2))


if __name__ == "__main__":
    main()
