from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations

from .io_utils import read_jsonl, write_json
from .model_panel_schema import interval_iou, median_or_none, normalize_panel_row


def _weighted_option_votes(rows: list[dict]) -> dict[str, float]:
    votes = defaultdict(float)
    for row in rows:
        option = row["best"]["option"]
        if not option:
            continue
        confidence = float(row["best"].get("confidence") or 0.0)
        votes[option] += max(0.05, confidence)
    return dict(votes)


def _slot_agreement(rows: list[dict]) -> dict:
    slot_values = defaultdict(Counter)
    for row in rows:
        best_option = row["best"]["option"]
        for cand in row.get("candidates", []):
            if best_option and best_option not in cand.get("option_labels", []):
                continue
            for slot, value in (cand.get("verified_slots") or {}).items():
                if value:
                    slot_values[slot][str(value)] += 1
    agreement = {}
    for slot, counter in slot_values.items():
        total = sum(counter.values()) or 1
        value, count = counter.most_common(1)[0]
        agreement[slot] = {"value": value, "support": count, "rate": count / total}
    return agreement


def _interval_agreement(rows: list[dict], option: str) -> float:
    intervals = []
    for row in rows:
        for cand in row.get("candidates", []):
            if option in cand.get("option_labels", []):
                intervals.append(cand)
                break
    if len(intervals) < 2:
        return 0.0
    vals = [interval_iou(a, b) for a, b in combinations(intervals, 2)]
    return sum(vals) / len(vals) if vals else 0.0


def choose_timestamp(rows: list[dict], option: str, policy: str) -> tuple[float | None, list[float]]:
    selected = [
        row
        for row in rows
        if row["best"].get("option") == option and row["best"].get("timestamp") is not None
    ]
    if not selected:
        selected = [row for row in rows if row["best"].get("timestamp") is not None]
    timestamps = [float(row["best"]["timestamp"]) for row in selected]
    if not selected:
        return None, []
    if policy == "first":
        return float(selected[0]["best"]["timestamp"]), timestamps
    if policy == "highest_confidence":
        best = max(selected, key=lambda row: float(row["best"].get("confidence") or 0.0))
        return float(best["best"]["timestamp"]), timestamps
    if policy == "shortest_window":
        rank = {"short_window": 0, "mid_window": 1, "coarse_window": 2}
        best = min(
            selected,
            key=lambda row: (
                rank.get(row.get("window_name", ""), 9),
                -float(row["best"].get("confidence") or 0.0),
            ),
        )
        return float(best["best"]["timestamp"]), timestamps
    return median_or_none(timestamps), timestamps


def merge_group(rows: list[dict], timestamp_policy: str = "median") -> dict:
    votes = _weighted_option_votes(rows)
    if votes:
        option = max(votes.items(), key=lambda kv: kv[1])[0]
    else:
        option = "A"
    timestamp, timestamps = choose_timestamp(rows, option, timestamp_policy)
    parse_ok = sum(1 for row in rows if row.get("parse_ok"))
    parse_partial = sum(1 for row in rows if row.get("parse_partial"))
    features = {
        "models": [row["model"] for row in rows],
        "windows": [row.get("window_name", "") for row in rows],
        "parse_ok": parse_ok,
        "parse_partial": parse_partial,
        "model_count": len(rows),
        "timestamp_policy": timestamp_policy,
        "option_votes": votes,
        "option_agreement_score": votes.get(option, 0.0) / (sum(votes.values()) or 1.0),
        "timestamp_median": timestamp,
        "timestamp_spread": (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0,
        "timestamp_grounding_counts": dict(
            Counter(
                row["best"].get("timestamp_grounding") or "ungrounded"
                for row in rows
            )
        ),
        "evidence_frame_ids": [
            row["best"].get("evidence_frame_id") or "" for row in rows
        ],
        "interval_iou_score": _interval_agreement(rows, option),
        "slot_agreement": _slot_agreement(rows),
    }
    return {
        "option": option,
        "timestamp": round(float(timestamp), 3) if timestamp is not None else None,
        "features": features,
    }


def merge(inputs: list[str], timestamp_policy: str = "median") -> tuple[dict, dict]:
    groups = defaultdict(list)
    for path in inputs:
        for row in read_jsonl(path):
            normalized = normalize_panel_row(row)
            key = normalized["job_id"] or f"{normalized['video_id']}:{normalized['effect_id']}"
            groups[key].append(normalized)

    predictions = {"SEGMENT": {}}
    diagnostics = {"jobs": len(groups), "groups": {}}
    for key, rows in sorted(groups.items()):
        video_id = rows[0]["video_id"]
        effect_id = rows[0]["effect_id"]
        merged = merge_group(rows, timestamp_policy=timestamp_policy)
        predictions["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "option": merged["option"],
            "timestamp": merged["timestamp"],
            "model_panel": merged["features"],
        }
        diagnostics["groups"][key] = merged["features"]
    return predictions, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", default="")
    parser.add_argument(
        "--timestamp-policy",
        choices=["median", "first", "highest_confidence", "shortest_window"],
        default="median",
    )
    args = parser.parse_args()
    predictions, diagnostics = merge(args.inputs, timestamp_policy=args.timestamp_policy)
    write_json(args.out, predictions)
    if args.diagnostics_out:
        write_json(args.diagnostics_out, diagnostics)
    print(json.dumps({"predictions": args.out, "diagnostics": args.diagnostics_out, "jobs": diagnostics["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
