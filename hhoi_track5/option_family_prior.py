from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .io_utils import load_json, norm_vid, tokenize, write_json
from .metadata_utils import check_subject_pronoun, load_metadata
from .option_parser import parse_option_text, parse_options


LEAKAGE_RE = re.compile(r"\b(?:why\s+started|why\s+modifier|other)\s*:", re.IGNORECASE)


def normalize_option_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"brick[\s_-]*(\d+)", r"brick_\1", text)
    text = re.sub(r"participant\s+([ab])", r"participant \1", text)
    text = re.sub(r"[^a-z0-9_#]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def neutralize_option_text(text: str) -> str:
    text = normalize_option_text(text)
    replacements = [
        (r"\bparticipant [ab]\b", "participant_x"),
        (r"\bbrick_\d+\b", "brick_x"),
        (r"\bstep\s*\d+\b", "step_x"),
        (r"\bpage\s*\d+\b", "page_x"),
        (r"\bpages\s*\d+\b", "pages_x"),
        (r"\b(left|right|both)\b", "hand_x"),
        (r"\b(he|him|his|himself|she|her|hers|herself)\b", "pronoun_x"),
        (r"\b(medium|dark|light)?\s*(azur|azure|blue|red|yellow|green|black|white|orange|brown|tan|grey|gray|purple|pink)\b", "color_x"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)
    return re.sub(r"\s+", " ", text).strip()


def token_bag_distance(a: str, b: str) -> int:
    ca = Counter(re.findall(r"[a-z0-9_#]+", normalize_option_text(a)))
    cb = Counter(re.findall(r"[a-z0-9_#]+", normalize_option_text(b)))
    keys = set(ca) | set(cb)
    return sum(abs(ca[k] - cb[k]) for k in keys)


def iter_mcq_effects(mcqs: dict):
    for video_key, effects in mcqs.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        for effect_id, node in effects.items():
            yield video_id, effect_id, node


@dataclass(frozen=True)
class FamilyTables:
    exact_counts: dict[tuple[str, str], int]
    near_counts: dict[tuple[str, str], int]
    exact_ids: dict[tuple[str, str], str]
    near_ids: dict[tuple[str, str], str]


def build_family_tables(mcqs: dict) -> FamilyTables:
    exact_buckets: dict[str, Counter] = defaultdict(Counter)
    near_buckets: dict[str, Counter] = defaultdict(Counter)
    for video_id, _effect_id, node in iter_mcq_effects(mcqs):
        for option_text in (node.get("options") or {}).values():
            exact_buckets[video_id][normalize_option_text(option_text)] += 1
            near_buckets[video_id][neutralize_option_text(option_text)] += 1

    exact_counts: dict[tuple[str, str], int] = {}
    near_counts: dict[tuple[str, str], int] = {}
    exact_ids: dict[tuple[str, str], str] = {}
    near_ids: dict[tuple[str, str], str] = {}
    for video_id, counter in exact_buckets.items():
        for i, (key, count) in enumerate(sorted(counter.items())):
            exact_counts[(video_id, key)] = count
            exact_ids[(video_id, key)] = f"ex_{video_id}_{i:04d}"
    for video_id, counter in near_buckets.items():
        for i, (key, count) in enumerate(sorted(counter.items())):
            near_counts[(video_id, key)] = count
            near_ids[(video_id, key)] = f"nr_{video_id}_{i:04d}"
    return FamilyTables(exact_counts, near_counts, exact_ids, near_ids)


def median_distances(options: dict[str, str]) -> dict[str, dict]:
    out = {}
    labels = sorted(options)
    for label in labels:
        distances = {
            other: token_bag_distance(options[label], options[other])
            for other in labels
            if other != label
        }
        out[label] = {
            "sum": sum(distances.values()),
            "min": min(distances.values()) if distances else 0,
            "distances": distances,
        }
    return out


SLOT_WEIGHTS = {
    "brick_ids": 3.0,
    "step_ids": 2.0,
    "page_ids": 1.7,
    "color_terms": 1.0,
    "object_terms": 0.8,
}
HARD_CONFLICT_SLOTS = {"brick_ids", "step_ids", "page_ids"}


def effect_slot_features(effect: dict, parsed_options: dict[str, dict]) -> dict[str, dict]:
    effect_parsed = parse_option_text(effect.get("description", ""), "effect")
    any_overlap_by_slot = {}
    for slot in SLOT_WEIGHTS:
        effect_vals = set(effect_parsed.get(slot) or [])
        any_overlap_by_slot[slot] = bool(
            effect_vals
            and any(effect_vals & set(parsed.get(slot) or []) for parsed in parsed_options.values())
        )

    features = {}
    for label, parsed in parsed_options.items():
        score = 0.0
        matched = {}
        conflicts = []
        missing = []
        for slot, weight in SLOT_WEIGHTS.items():
            effect_vals = set(effect_parsed.get(slot) or [])
            option_vals = set(parsed.get(slot) or [])
            if not effect_vals:
                continue
            if not option_vals:
                missing.append(slot)
                continue
            shared = sorted(effect_vals & option_vals)
            if shared:
                score += weight * len(shared)
                matched[slot] = shared
            elif any_overlap_by_slot.get(slot):
                score -= weight
                conflicts.append(slot)
        features[label] = {
            "score": round(score, 4),
            "matched": matched,
            "conflicts": conflicts,
            "hard_conflict": any(slot in HARD_CONFLICT_SLOTS for slot in conflicts),
            "missing_effect_slots": missing,
        }
    return features


def leakage_features(options: dict[str, str]) -> dict[str, dict]:
    return {
        label: {
            "has_leakage": bool(LEAKAGE_RE.search(text or "")),
            "patterns": LEAKAGE_RE.findall(text or ""),
        }
        for label, text in options.items()
    }


def family_features(video_id: str, options: dict[str, str], tables: FamilyTables) -> dict[str, dict]:
    out = {}
    for label, text in options.items():
        exact_key = normalize_option_text(text)
        near_key = neutralize_option_text(text)
        out[label] = {
            "exact_family_id": tables.exact_ids.get((video_id, exact_key), ""),
            "near_family_id": tables.near_ids.get((video_id, near_key), ""),
            "exact_repeat_count": tables.exact_counts.get((video_id, exact_key), 0),
            "near_repeat_count": tables.near_counts.get((video_id, near_key), 0),
            "normalized_text": exact_key,
            "near_signature": near_key,
        }
    return out


def pronoun_features(parsed_options: dict[str, dict], session_meta: dict | None) -> dict[str, dict]:
    return {
        label: check_subject_pronoun(parsed, session_meta)
        for label, parsed in parsed_options.items()
    }


def _repeat_flags(features: dict[str, dict], active: list[str]) -> dict:
    repeated_exact = [
        label for label in active if features[label]["family"]["exact_repeat_count"] >= 2
    ]
    repeated_near = [
        label for label in active if features[label]["family"]["near_repeat_count"] >= 3
    ]
    exact_counts = Counter(
        features[label]["family"]["exact_repeat_count"] for label in repeated_exact
    )
    top_exact = max(exact_counts) if exact_counts else 0
    top_exact_labels = [
        label
        for label in repeated_exact
        if features[label]["family"]["exact_repeat_count"] == top_exact
    ]
    repeated_exact_family_ids = {
        features[label]["family"]["exact_family_id"]
        for label in repeated_exact
        if features[label]["family"]["exact_family_id"]
    }
    repeated_near_family_ids = {
        features[label]["family"]["near_family_id"]
        for label in repeated_near
        if features[label]["family"]["near_family_id"]
    }
    return {
        "repeated_exact": repeated_exact,
        "repeated_near": repeated_near,
        "repeated_exact_family_count": len(repeated_exact_family_ids),
        "repeated_near_family_count": len(repeated_near_family_ids),
        "top_exact": top_exact,
        "top_exact_labels": top_exact_labels,
        "competing_family": top_exact >= 2 and len(top_exact_labels) > 1,
        "multi_family": len(repeated_exact_family_ids) > 1 or len(repeated_near_family_ids) > 1,
    }


def choose_rule_option(
    features: dict[str, dict],
    family_lock_mode: str = "claude",
    hard_elimination_lock: bool = False,
) -> dict:
    labels = sorted(features)
    eliminated = {
        label
        for label, row in features.items()
        if row["pronoun"]["contradiction"] or row["effect_slots"]["hard_conflict"]
    }
    active = [label for label in labels if label not in eliminated] or labels
    repeat = _repeat_flags(features, active)
    common = {
        "family_flags": {
            "repeated_exact": repeat["repeated_exact"],
            "repeated_near": repeat["repeated_near"],
            "repeated_exact_family_count": repeat["repeated_exact_family_count"],
            "repeated_near_family_count": repeat["repeated_near_family_count"],
            "competing_family": repeat["competing_family"],
            "multi_family": repeat["multi_family"],
        }
    }

    if len(active) == 1:
        only = active[0]
        if not hard_elimination_lock:
            return {
                "option": only,
                "source": "hard_elimination_single_survivor_prior",
                "lock": False,
                "confidence": 0.58,
                "eliminated": sorted(eliminated),
                "needs_llm": True,
                "needs_vlm": False,
                "flags": ["hard_eliminations_present", "hard_elimination_not_lock"],
                **common,
            }
        return {
            "option": only,
            "source": "hard_elimination_single_survivor",
            "lock": True,
            "confidence": 0.9,
            "eliminated": sorted(eliminated),
            "needs_llm": False,
            "needs_vlm": False,
            "flags": ["hard_eliminations_present"],
            **common,
        }

    exact_rank = sorted(
        active,
        key=lambda label: (
            features[label]["family"]["exact_repeat_count"],
            features[label]["family"]["near_repeat_count"],
            features[label]["effect_slots"]["score"],
            -features[label]["median_distance"]["sum"],
        ),
        reverse=True,
    )
    top = exact_rank[0]
    top_exact = features[top]["family"]["exact_repeat_count"]
    second_exact = features[exact_rank[1]]["family"]["exact_repeat_count"] if len(exact_rank) > 1 else 0
    competing_family = repeat["competing_family"]
    multi_family = repeat["multi_family"]

    if top_exact >= 2 and top_exact > second_exact:
        unique_repeated_family = (
            len(repeat["repeated_exact"]) == 1
            and repeat["repeated_exact"][0] == top
            and not competing_family
            and not multi_family
        )
        claude_lock = family_lock_mode == "claude" and unique_repeated_family
        aggressive_lock = family_lock_mode == "aggressive"
        if not (claude_lock or aggressive_lock):
            return {
                "option": top,
                "source": "exact_family_prior",
                "lock": False,
                "confidence": min(0.72, 0.48 + 0.05 * top_exact),
                "eliminated": sorted(eliminated),
                "needs_llm": True,
                "needs_vlm": competing_family,
                "flags": [
                    "exact_family_not_lock",
                    *(["multi_family"] if multi_family else []),
                    *(["competing_family"] if competing_family else []),
                ],
                **common,
            }
        return {
            "option": top,
            "source": "unique_exact_family_lock" if claude_lock else "exact_family_lock",
            "lock": True,
            "confidence": min(0.95, 0.62 + 0.08 * top_exact),
            "eliminated": sorted(eliminated),
            "needs_llm": False,
            "needs_vlm": False,
            "flags": [],
            **common,
        }

    leakage = [
        label
        for label in active
        if features[label]["leakage"]["has_leakage"] and not features[label]["effect_slots"]["hard_conflict"]
    ]
    if len(leakage) == 1:
        label = leakage[0]
        return {
            "option": label,
            "source": "leakage_semantic_candidate",
            "lock": False,
            "confidence": 0.66,
            "eliminated": sorted(eliminated),
            "needs_llm": True,
            "needs_vlm": False,
            "flags": ["leakage_needs_semantic_gate"],
            **common,
        }

    effect_rank = sorted(
        active,
        key=lambda label: (
            features[label]["effect_slots"]["score"],
            features[label]["family"]["near_repeat_count"],
            -features[label]["median_distance"]["sum"],
        ),
        reverse=True,
    )
    effect_top = effect_rank[0]
    effect_best = features[effect_top]["effect_slots"]["score"]
    effect_second = features[effect_rank[1]]["effect_slots"]["score"] if len(effect_rank) > 1 else -999.0
    if effect_best >= 2.0 and effect_best - effect_second >= 1.5:
        return {
            "option": effect_top,
            "source": "effect_slot_lock",
            "lock": True,
            "confidence": min(0.82, 0.55 + 0.08 * (effect_best - effect_second)),
            "eliminated": sorted(eliminated),
            "needs_llm": False,
            "needs_vlm": False,
            "flags": [],
            **common,
        }

    near_rank = sorted(
        active,
        key=lambda label: (
            features[label]["family"]["near_repeat_count"],
            features[label]["effect_slots"]["score"],
            -features[label]["median_distance"]["sum"],
        ),
        reverse=True,
    )
    near_top = near_rank[0]
    near_best = features[near_top]["family"]["near_repeat_count"]
    near_second = features[near_rank[1]]["family"]["near_repeat_count"] if len(near_rank) > 1 else 0
    if near_best >= 3 and near_best > near_second:
        return {
            "option": near_top,
            "source": "near_family_prior",
            "lock": False,
            "confidence": 0.58,
            "eliminated": sorted(eliminated),
            "needs_llm": True,
            "needs_vlm": competing_family,
            "flags": [
                "near_family_not_lock",
                *(["multi_family"] if multi_family else []),
                *(["competing_family"] if competing_family else []),
            ],
            **common,
        }

    median_rank = sorted(
        active,
        key=lambda label: (
            features[label]["median_distance"]["sum"],
            -features[label]["effect_slots"]["score"],
            label,
        ),
    )
    flags = []
    if competing_family:
        flags.append("competing_family")
    if multi_family:
        flags.append("multi_family")
    if leakage:
        flags.append("multiple_leakage_or_blocked_leakage")
    if eliminated:
        flags.append("hard_eliminations_present")
    return {
        "option": median_rank[0],
        "source": "median_fallback",
        "lock": False,
        "confidence": 0.35,
        "eliminated": sorted(eliminated),
        "needs_llm": True,
        "needs_vlm": competing_family,
        "flags": flags,
        **common,
    }


def fallback_timestamp(effect: dict, offset: float) -> float:
    return round(max(0.0, float(effect.get("t_b", 0.0)) - offset), 3)


def reference_option_hits(reference: dict, decisions: dict) -> dict:
    by_source = defaultdict(lambda: {"n": 0, "option_ok": 0, "lock_n": 0, "lock_ok": 0})
    total = {"n": 0, "option_ok": 0, "lock_n": 0, "lock_ok": 0}
    for video_key, effects in reference.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        for effect_id, node in effects.items():
            decision = decisions.get((video_id, effect_id))
            if not decision:
                continue
            gt = {cause["option"] for cause in node.get("causes", [])}
            ok = decision["option"] in gt
            source = decision["source"]
            by_source[source]["n"] += 1
            by_source[source]["option_ok"] += int(ok)
            total["n"] += 1
            total["option_ok"] += int(ok)
            if decision["lock"]:
                by_source[source]["lock_n"] += 1
                by_source[source]["lock_ok"] += int(ok)
                total["lock_n"] += 1
                total["lock_ok"] += int(ok)
    result = {
        "n": total["n"],
        "option_accuracy": total["option_ok"] / total["n"] if total["n"] else 0.0,
        "lock_n": total["lock_n"],
        "lock_accuracy": total["lock_ok"] / total["lock_n"] if total["lock_n"] else 0.0,
        "by_source": {},
    }
    for source, row in sorted(by_source.items()):
        result["by_source"][source] = {
            "n": row["n"],
            "option_accuracy": row["option_ok"] / row["n"] if row["n"] else 0.0,
            "lock_n": row["lock_n"],
            "lock_accuracy": row["lock_ok"] / row["lock_n"] if row["lock_n"] else 0.0,
        }
    return result


def build(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    mcqs = load_json(args.mcqs)
    metadata = load_metadata(args.metadata_dir)
    tables = build_family_tables(mcqs)
    details = {"SEGMENT": {}}
    predictions = {"SEGMENT": {}}
    source_counter = Counter()
    flag_counter = Counter()
    lock_count = 0
    decisions_for_eval = {}

    for video_id, effect_id, node in iter_mcq_effects(mcqs):
        options = node.get("options") or {}
        effect = node.get("effect") or {}
        parsed = parse_options(options)
        session_meta = metadata.get(video_id, {})
        per_option = {}
        family = family_features(video_id, options, tables)
        med = median_distances(options)
        leakage = leakage_features(options)
        effect_slots = effect_slot_features(effect, parsed)
        pronouns = pronoun_features(parsed, session_meta)
        for label in sorted(options):
            per_option[label] = {
                "text": options[label],
                "parsed": parsed[label],
                "family": family[label],
                "median_distance": med[label],
                "leakage": leakage[label],
                "effect_slots": effect_slots[label],
                "pronoun": pronouns[label],
            }
        decision = choose_rule_option(
            per_option,
            family_lock_mode=args.family_lock_mode,
            hard_elimination_lock=args.hard_elimination_lock,
        )
        source_counter[decision["source"]] += 1
        lock_count += int(decision["lock"])
        for flag in decision["flags"]:
            flag_counter[flag] += 1

        timestamp = fallback_timestamp(effect, args.fallback_offset)
        details["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "effect": effect,
            "options": options,
            "metadata": session_meta,
            "features": per_option,
            "decision": decision,
            "timestamp": timestamp,
        }
        predictions["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "option": decision["option"],
            "timestamp": timestamp,
            "rule_prior": {
                "source": decision["source"],
                "lock": decision["lock"],
                "confidence": decision["confidence"],
                "needs_llm": decision["needs_llm"],
                "needs_vlm": decision["needs_vlm"],
                "flags": decision["flags"],
                "eliminated": decision["eliminated"],
            },
        }
        decisions_for_eval[(video_id, effect_id)] = decision

    total = sum(source_counter.values())
    summary = {
        "mcqs": total,
        "lock_n": lock_count,
        "lock_rate": lock_count / total if total else 0.0,
        "source_counts": dict(source_counter.most_common()),
        "flag_counts": dict(flag_counter.most_common()),
    }
    if args.reference:
        summary["reference_option_eval"] = reference_option_hits(load_json(args.reference), decisions_for_eval)
    return details, predictions, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcqs", required=True)
    parser.add_argument("--out", required=True, help="Detailed rule prior features JSON.")
    parser.add_argument("--predictions-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--metadata-dir", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--fallback-offset", type=float, default=1.5)
    parser.add_argument(
        "--family-lock-mode",
        choices=["conservative", "claude", "aggressive"],
        default="claude",
        help=(
            "conservative keeps repeated-family as a prior; claude locks only a "
            "single uncontested exact repeated family; aggressive locks any "
            "exact-family count winner."
        ),
    )
    parser.add_argument(
        "--aggressive-family-lock",
        action="store_true",
        help="Deprecated alias for --family-lock-mode aggressive.",
    )
    parser.add_argument(
        "--hard-elimination-lock",
        action="store_true",
        help=(
            "Allow pronoun/effect-slot hard eliminations to lock the single "
            "surviving option. Disabled by default because it can be noisy."
        ),
    )
    args = parser.parse_args()
    if args.aggressive_family_lock:
        args.family_lock_mode = "aggressive"

    details, predictions, summary = build(args)
    write_json(args.out, details)
    if args.predictions_out:
        write_json(args.predictions_out, predictions)
    if args.summary_out:
        write_json(args.summary_out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
