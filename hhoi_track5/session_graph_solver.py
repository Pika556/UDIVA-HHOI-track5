from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .family_aware_fusion import load_predictions, load_rule_details
from .io_utils import load_json, norm_vid, read_jsonl, write_json
from .model_panel_schema import normalize_panel_row
from .option_family_prior import normalize_option_text
from .option_parser import parse_option_text


def _option(value: str | None) -> str:
    return str(value or "").strip().upper()[:1]


def _to_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_keys_jsonl(paths: list[str] | None) -> set[tuple[str, str]] | None:
    if not paths:
        return None
    keys: set[tuple[str, str]] = set()
    for path in paths:
        for row in read_jsonl(path):
            normalized = normalize_panel_row(row)
            video_id = norm_vid(normalized.get("video_id", ""))
            effect_id = normalized.get("effect_id", "")
            if video_id and effect_id:
                keys.add((video_id, effect_id))
    return keys


def _load_visual_timestamp_candidates(path: str) -> dict[tuple[str, str], list[dict]]:
    """Load only explicitly frame-grounded visual points for family timing."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if not path:
        return out
    for row in read_jsonl(path):
        if str(row.get("schema_version") or "") != "multiscale_option_evidence_v3":
            continue
        normalized = normalize_panel_row(row)
        key = (norm_vid(normalized.get("video_id", "")), normalized.get("effect_id", ""))
        for rank, candidate in enumerate(normalized.get("candidates") or []):
            if str(candidate.get("timestamp_grounding") or "") != "evidence_frame":
                continue
            timestamp = _to_float(candidate.get("timestamp"))
            if timestamp is None:
                continue
            for label in candidate.get("option_labels") or []:
                out[key].append(
                    {
                        "label": _option(label),
                        "timestamp": timestamp,
                        "confidence": float(candidate.get("confidence") or 0.0),
                        "rank": rank,
                    }
                )
    return out


def _safe_log1p(value: int) -> float:
    return math.log1p(max(0, int(value)))


def _weighted_median(values: list[tuple]) -> float | None:
    rows = sorted(
        (float(item[0]), float(item[1]))
        for item in values
        if len(item) >= 2 and item[0] is not None and float(item[1]) > 0
    )
    if not rows:
        return None
    total = sum(w for _v, w in rows)
    acc = 0.0
    for i, (value, weight) in enumerate(rows):
        acc += weight
        if abs(acc - total / 2.0) <= 1e-9 and i + 1 < len(rows):
            return round((value + rows[i + 1][0]) / 2.0, 3)
        if acc >= total / 2.0:
            return round(value, 3)
    return round(rows[-1][0], 3)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _slot_overlap_score(option_slots: dict, effect_slots: dict) -> float:
    score = 0.0
    if option_slots.get("subject") and option_slots.get("subject") == effect_slots.get("subject"):
        score += 0.7
    for slot, weight in [
        ("brick_ids", 2.5),
        ("step_ids", 1.8),
        ("page_ids", 1.4),
        ("object_terms", 0.9),
        ("actions", 0.9),
        ("color_terms", 0.6),
    ]:
        a = set(option_slots.get(slot) or [])
        b = set(effect_slots.get(slot) or [])
        if a and b:
            score += weight * _jaccard(a, b)
    if option_slots.get("hand") and option_slots.get("hand") == effect_slots.get("hand"):
        score += 0.4
    return round(score, 4)


def _text_judge_raw(pred: dict | None) -> dict:
    raw = (pred or {}).get("raw") or {}
    return raw.get("family_text_judge") or raw


def _text_reliable(pred: dict | None, args: argparse.Namespace) -> bool:
    if not pred:
        return False
    raw = _text_judge_raw(pred)
    conf = float(raw.get("confidence") or 0.0)
    diag = raw.get("sample_diagnostics") or {}
    split = bool(diag.get("split", False))
    needs_visual = bool(raw.get("needs_visual_check", False))
    top_votes = int(diag.get("top_votes") or 0)
    sample_count = int(diag.get("sample_count") or 0)
    if conf < args.min_text_confidence or needs_visual or split:
        return False
    if sample_count and top_votes < sample_count:
        return False
    return True


@dataclass
class Occurrence:
    video_id: str
    effect_id: str
    label: str
    text: str
    family_key: str
    effect: dict
    option_slots: dict
    effect_slots: dict


@dataclass
class FamilyNode:
    video_id: str
    family_key: str
    text_example: str = ""
    occurrences: list[Occurrence] = field(default_factory=list)
    base_votes: Counter = field(default_factory=Counter)
    text_votes: Counter = field(default_factory=Counter)
    # (timestamp, weight, source question key). The source key is required for
    # leave-one-question-out inference; otherwise a prediction confirms itself.
    timestamp_candidates: list[tuple[float, float, tuple[str, str]]] = field(default_factory=list)
    effect_match_candidates: list[tuple[float, float, tuple[str, str]]] = field(default_factory=list)
    shared_timestamp: float | None = None

    def support_count(self, exclude_key: tuple[str, str] | None = None) -> int:
        support_keys = set()
        for occ in self.occurrences:
            key = (occ.video_id, occ.effect_id)
            if exclude_key and key == exclude_key:
                continue
            if (
                self.base_votes.get((occ.effect_id, occ.label), 0)
                or self.text_votes.get((occ.effect_id, occ.label), 0)
            ):
                support_keys.add(key)
        return len(support_keys)

    def shared_timestamp_excluding(self, exclude_key: tuple[str, str] | None = None) -> float | None:
        values = self.timestamp_candidates + self.effect_match_candidates
        if exclude_key is not None:
            values = [item for item in values if len(item) < 3 or item[2] != exclude_key]
        return _weighted_median(values)

    def timestamp_clusters_excluding(
        self,
        exclude_key: tuple[str, str] | None,
        threshold: float,
    ) -> list[dict]:
        values = self.timestamp_candidates + self.effect_match_candidates
        if exclude_key is not None:
            values = [item for item in values if len(item) < 3 or item[2] != exclude_key]
        values = sorted(values, key=lambda item: float(item[0]))
        clusters: list[list[tuple]] = []
        for item in values:
            if not clusters:
                clusters.append([item])
                continue
            center = _weighted_median(clusters[-1])
            if center is not None and abs(float(item[0]) - center) <= threshold:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        out = []
        for cluster in clusters:
            center = _weighted_median(cluster)
            source_keys = {item[2] for item in cluster if len(item) >= 3}
            out.append(
                {
                    "timestamp": center,
                    "support": len(source_keys),
                    "weight": round(sum(float(item[1]) for item in cluster), 4),
                    "source_keys": sorted(f"{key[0]}:{key[1]}" for key in source_keys),
                }
            )
        return out

    def best_feasible_cluster(
        self,
        *,
        exclude_key: tuple[str, str],
        effect_start: float,
        effect_end: float,
        threshold: float,
        after_margin: float,
        max_pre: float,
    ) -> dict | None:
        clusters = self.timestamp_clusters_excluding(exclude_key, threshold)
        feasible = [
            cluster
            for cluster in clusters
            if cluster["timestamp"] is not None
            and float(cluster["timestamp"]) <= effect_end + after_margin
            and float(cluster["timestamp"]) >= max(0.0, effect_start - max_pre)
        ]
        if not feasible:
            return None
        return max(
            feasible,
            key=lambda cluster: (
                int(cluster["support"]),
                float(cluster["timestamp"]),
                float(cluster["weight"]),
            ),
        )


def _iter_rule_rows(rule_details: dict, keys: set[tuple[str, str]] | None = None):
    for key, row in sorted(rule_details.items()):
        if keys is not None and key not in keys:
            continue
        yield key, row


def build_families(
    rule_details: dict,
    base_predictions: dict[tuple[str, str], dict],
    text_predictions: dict[tuple[str, str], dict],
    args: argparse.Namespace,
    keys: set[tuple[str, str]] | None = None,
    visual_timestamp_candidates: dict[tuple[str, str], list[dict]] | None = None,
) -> dict[tuple[str, str], FamilyNode]:
    families: dict[tuple[str, str], FamilyNode] = {}
    all_effects_by_video: dict[str, list[tuple[str, dict, dict]]] = defaultdict(list)
    for (video_id, effect_id), row in _iter_rule_rows(rule_details, keys=None):
        effect = row.get("effect") or {}
        all_effects_by_video[video_id].append(
            (effect_id, effect, parse_option_text(effect.get("description", ""), "effect"))
        )

    # Families are always built from the complete session. `keys` controls only
    # which questions are emitted by solve(), never the graph context.
    for (video_id, effect_id), row in _iter_rule_rows(rule_details, keys=None):
        effect = row.get("effect") or {}
        effect_slots = parse_option_text(effect.get("description", ""), "effect")
        for label, option_text in sorted((row.get("options") or {}).items()):
            family_key = normalize_option_text(option_text)
            fkey = (video_id, family_key)
            family = families.setdefault(fkey, FamilyNode(video_id=video_id, family_key=family_key))
            if not family.text_example:
                family.text_example = option_text
            occ = Occurrence(
                video_id=video_id,
                effect_id=effect_id,
                label=label,
                text=option_text,
                family_key=family_key,
                effect=effect,
                option_slots=parse_option_text(option_text, label),
                effect_slots=effect_slots,
            )
            family.occurrences.append(occ)

            base = base_predictions.get((video_id, effect_id))
            if _option((base or {}).get("option")) == label:
                family.base_votes[(effect_id, label)] += 1
                ts = _to_float((base or {}).get("timestamp"))
                if ts is not None:
                    family.timestamp_candidates.append(
                        (ts, args.base_timestamp_weight, (video_id, effect_id))
                    )

            text = text_predictions.get((video_id, effect_id))
            if _option((text or {}).get("option")) == label and _text_reliable(text, args):
                family.text_votes[(effect_id, label)] += 1
                ts = _to_float((text or {}).get("timestamp"))
                if ts is not None:
                    family.timestamp_candidates.append(
                        (ts, args.text_timestamp_weight, (video_id, effect_id))
                    )

            visual_rows = [
                item
                for item in (visual_timestamp_candidates or {}).get((video_id, effect_id), [])
                if item.get("label") == label
            ]
            visual_rows.sort(
                key=lambda item: (
                    float(item.get("confidence") or 0.0),
                    -int(item.get("rank") or 0),
                ),
                reverse=True,
            )
            for item in visual_rows[: args.max_visual_timestamp_candidates]:
                confidence = max(0.25, min(1.0, float(item.get("confidence") or 0.0)))
                family.timestamp_candidates.append(
                    (
                        float(item["timestamp"]),
                        args.visual_timestamp_weight * confidence,
                        (video_id, effect_id),
                    )
                )

            best_effect_score = 0.0
            best_effect_ts = None
            effect_start = float(effect.get("t_b", 0.0))
            for other_effect_id, other_effect, other_slots in all_effects_by_video.get(video_id, []):
                if other_effect_id == effect_id:
                    continue
                other_mid = (
                    float(other_effect.get("t_b", 0.0))
                    + float(other_effect.get("t_e", other_effect.get("t_b", 0.0)))
                ) / 2.0
                if other_mid > effect_start + args.effect_match_after_margin:
                    continue
                score = _slot_overlap_score(occ.option_slots, other_slots)
                if score > best_effect_score:
                    best_effect_score = score
                    best_effect_ts = other_mid
            if best_effect_ts is not None and best_effect_score >= args.effect_match_min_score:
                family.effect_match_candidates.append(
                    (best_effect_ts, args.effect_match_timestamp_weight, (video_id, effect_id))
                )

    for family in families.values():
        family.shared_timestamp = family.shared_timestamp_excluding()
    return families


def _family_by_occurrence(families: dict[tuple[str, str], FamilyNode]) -> dict[tuple[str, str, str], FamilyNode]:
    out = {}
    for family in families.values():
        for occ in family.occurrences:
            out[(occ.video_id, occ.effect_id, occ.label)] = family
    return out


def _rule_feature(row: dict, label: str) -> dict:
    return ((row.get("features") or {}).get(label) or {})


def _score_label(
    *,
    video_id: str,
    effect_id: str,
    label: str,
    row: dict,
    family: FamilyNode,
    base: dict | None,
    text: dict | None,
    args: argparse.Namespace,
) -> tuple[float, dict]:
    score = 0.0
    reasons = {}
    base_option = _option((base or {}).get("option"))
    text_option = _option((text or {}).get("option"))
    if base_option == label:
        score += args.base_option_weight
        reasons["base_option"] = args.base_option_weight
    if text_option == label and _text_reliable(text, args):
        score += args.text_option_weight
        reasons["text_reliable"] = args.text_option_weight

    repeat_count = max(0, len(family.occurrences) - 1)
    if repeat_count:
        value = args.family_repeat_weight * _safe_log1p(repeat_count)
        score += value
        reasons["family_repeat"] = round(value, 4)

    external_support = family.support_count(exclude_key=(video_id, effect_id))
    if external_support:
        value = min(args.family_external_support_cap, external_support * args.family_external_support_weight)
        score += value
        reasons["family_external_support"] = round(value, 4)

    rule_feat = _rule_feature(row, label)
    effect_score = float(((rule_feat.get("effect_slots") or {}).get("score")) or 0.0)
    if effect_score:
        value = max(-args.effect_slot_cap, min(args.effect_slot_cap, effect_score * args.effect_slot_weight))
        score += value
        reasons["effect_slot_score"] = round(value, 4)
    if (rule_feat.get("effect_slots") or {}).get("hard_conflict"):
        score -= args.hard_conflict_penalty
        reasons["hard_conflict_penalty"] = -args.hard_conflict_penalty
    if (rule_feat.get("pronoun") or {}).get("contradiction"):
        score -= args.pronoun_conflict_penalty
        reasons["pronoun_conflict_penalty"] = -args.pronoun_conflict_penalty

    effect = row.get("effect") or {}
    effect_start = float(effect.get("t_b", 0.0))
    effect_end = float(effect.get("t_e", effect_start))
    time_cluster = family.best_feasible_cluster(
        exclude_key=(video_id, effect_id),
        effect_start=effect_start,
        effect_end=effect_end,
        threshold=args.family_time_cluster_threshold,
        after_margin=args.shared_timestamp_after_margin,
        max_pre=args.shared_timestamp_max_pre,
    )
    if time_cluster is not None:
        value = args.shared_timestamp_weight
        if int(time_cluster["support"]) >= 2:
            value += args.multi_support_time_bonus
        score += value
        reasons["family_time_cluster_feasible"] = round(value, 4)
    elif family.timestamp_clusters_excluding(
        (video_id, effect_id), args.family_time_cluster_threshold
    ):
        score -= args.shared_timestamp_after_penalty
        reasons["no_feasible_family_time_cluster"] = -args.shared_timestamp_after_penalty

    return round(score, 6), reasons


def _choose_timestamp(
    *,
    video_id: str,
    effect_id: str,
    selected_label: str,
    family: FamilyNode,
    row: dict,
    base: dict | None,
    text: dict | None,
    args: argparse.Namespace,
    temporal_prior: dict | None = None,
) -> tuple[float | None, str]:
    exclude_key = (video_id, effect_id)
    effect = row.get("effect") or {}
    effect_start = float(effect.get("t_b", 0.0))
    effect_end = float(effect.get("t_e", effect_start))
    time_cluster = family.best_feasible_cluster(
        exclude_key=exclude_key,
        effect_start=effect_start,
        effect_end=effect_end,
        threshold=args.family_time_cluster_threshold,
        after_margin=args.shared_timestamp_after_margin,
        max_pre=args.shared_timestamp_max_pre,
    )
    external_shared_ts = time_cluster.get("timestamp") if time_cluster else None
    external_support = family.support_count(exclude_key=exclude_key)
    base_option = _option((base or {}).get("option"))
    base_ts = _to_float((base or {}).get("timestamp"))
    if (
        args.allow_family_timestamp_refine
        and selected_label == base_option
        and base_ts is not None
        and external_shared_ts is not None
        and external_support >= args.min_family_timestamp_support
        and abs(float(external_shared_ts) - base_ts) <= args.max_family_timestamp_shift
    ):
        return round(float(external_shared_ts), 3), "family_shared_loo_refine"
    if selected_label == base_option and base_ts is not None:
        return round(base_ts, 3), "base"

    text_option = _option((text or {}).get("option"))
    text_ts = _to_float((text or {}).get("timestamp"))
    if selected_label == text_option and _text_reliable(text, args) and text_ts is not None:
        return round(text_ts, 3), "text_reliable"

    if external_shared_ts is not None:
        return round(float(external_shared_ts), 3), "family_shared_loo"

    rule_ts = _to_float(row.get("timestamp"))
    if rule_ts is not None:
        return round(rule_ts, 3), "rule_prior"

    fallback_offset = args.fallback_offset
    if temporal_prior:
        selected_text = (row.get("options") or {}).get(selected_label, "")
        action = str(parse_option_text(selected_text, selected_label).get("primary_action") or "")
        action_prior = (temporal_prior.get("by_action") or {}).get(action) or {}
        global_prior = temporal_prior.get("global") or {}
        fitted = _to_float(action_prior.get("median_offset_before_effect"))
        if fitted is None:
            fitted = _to_float(global_prior.get("median_offset_before_effect"))
        if fitted is not None:
            fallback_offset = fitted
            return round(max(0.0, float(effect.get("t_b", 0.0)) - fitted), 3), "dev_temporal_prior"

    return round(max(0.0, float(effect.get("t_b", 0.0)) - fallback_offset), 3), "effect_prior"


def solve(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    rule_details = load_rule_details(args.rule_prior)
    base_predictions = load_predictions(args.base_predictions)
    text_predictions = load_predictions(args.text_predictions)
    temporal_prior = load_json(args.temporal_prior) if args.temporal_prior else None
    visual_timestamp_candidates = _load_visual_timestamp_candidates(args.visual_raw)
    keys = _load_keys_jsonl(args.keys_jsonl)
    families = build_families(
        rule_details,
        base_predictions,
        text_predictions,
        args,
        keys=keys,
        visual_timestamp_candidates=visual_timestamp_candidates,
    )
    family_lookup = _family_by_occurrence(families)

    predictions = {"SEGMENT": {}}
    diagnostics = {"n": 0, "source_counts": {}, "items": {}}
    source_counts = Counter()

    for (video_id, effect_id), row in _iter_rule_rows(rule_details, keys=keys):
        options = row.get("options") or {}
        base = base_predictions.get((video_id, effect_id))
        text = text_predictions.get((video_id, effect_id))
        base_option = _option((base or {}).get("option"))
        scores = {}
        for label in sorted(options):
            family = family_lookup[(video_id, effect_id, label)]
            label_score, reasons = _score_label(
                video_id=video_id,
                effect_id=effect_id,
                label=label,
                row=row,
                family=family,
                base=base,
                text=text,
                args=args,
            )
            scores[label] = {
                "score": label_score,
                "reasons": reasons,
                "family_occurrences": len(family.occurrences),
                "family_external_support": family.support_count(exclude_key=(video_id, effect_id)),
                "family_shared_timestamp": family.shared_timestamp_excluding((video_id, effect_id)),
                "family_time_clusters": family.timestamp_clusters_excluding(
                    (video_id, effect_id), args.family_time_cluster_threshold
                ),
                "family_feasible_cluster": family.best_feasible_cluster(
                    exclude_key=(video_id, effect_id),
                    effect_start=float((row.get("effect") or {}).get("t_b", 0.0)),
                    effect_end=float((row.get("effect") or {}).get("t_e", (row.get("effect") or {}).get("t_b", 0.0))),
                    threshold=args.family_time_cluster_threshold,
                    after_margin=args.shared_timestamp_after_margin,
                    max_pre=args.shared_timestamp_max_pre,
                ),
            }
        ranked = sorted(scores, key=lambda label: (scores[label]["score"], label), reverse=True)
        top = ranked[0] if ranked else "A"
        top_score = scores[top]["score"] if top in scores else 0.0
        base_score = scores.get(base_option, {}).get("score") if base_option else None
        selected = top
        source = "graph_no_base"
        if base_option:
            selected = base_option
            source = "base"
            if top != base_option and base_score is not None:
                margin = top_score - float(base_score)
                family = family_lookup[(video_id, effect_id, top)]
                external_support = family.support_count(exclude_key=(video_id, effect_id))
                has_shared_time = family.shared_timestamp_excluding((video_id, effect_id)) is not None
                can_override = (
                    margin >= args.override_margin
                    and external_support >= args.min_override_external_support
                    and (has_shared_time or args.allow_override_without_shared_time)
                )
                if can_override:
                    selected = top
                    source = "graph_override"
            if source == "base" and args.enable_safe_family_rescue and base_score is not None:
                base_family = family_lookup[(video_id, effect_id, base_option)]
                effect = row.get("effect") or {}
                effect_start = float(effect.get("t_b", 0.0))
                effect_end = float(effect.get("t_e", effect_start))
                base_cluster = base_family.best_feasible_cluster(
                    exclude_key=(video_id, effect_id),
                    effect_start=effect_start,
                    effect_end=effect_end,
                    threshold=args.family_time_cluster_threshold,
                    after_margin=args.shared_timestamp_after_margin,
                    max_pre=args.shared_timestamp_max_pre,
                )
                rescue_candidates = []
                if base_family.support_count((video_id, effect_id)) == 0 and base_cluster is None:
                    for label in ranked:
                        if label == base_option:
                            continue
                        candidate_family = family_lookup[(video_id, effect_id, label)]
                        cluster = candidate_family.best_feasible_cluster(
                            exclude_key=(video_id, effect_id),
                            effect_start=effect_start,
                            effect_end=effect_end,
                            threshold=args.family_time_cluster_threshold,
                            after_margin=args.shared_timestamp_after_margin,
                            max_pre=args.shared_timestamp_max_pre,
                        )
                        support = candidate_family.support_count((video_id, effect_id))
                        if (
                            cluster is not None
                            and support >= args.safe_rescue_min_support
                            and int(cluster.get("support") or 0) >= args.safe_rescue_min_support
                            and float(scores[label]["score"]) >= float(base_score) - args.safe_rescue_score_gap
                        ):
                            rescue_candidates.append((support, scores[label]["score"], label))
                if rescue_candidates:
                    rescue_candidates.sort(reverse=True)
                    selected = rescue_candidates[0][2]
                    source = "graph_safe_family_rescue"
        family = family_lookup[(video_id, effect_id, selected)]
        timestamp, ts_source = _choose_timestamp(
            video_id=video_id,
            effect_id=effect_id,
            selected_label=selected,
            family=family,
            row=row,
            base=base,
            text=text,
            args=args,
            temporal_prior=temporal_prior,
        )
        predictions["SEGMENT"].setdefault(video_id, {})[effect_id] = {
            "option": selected,
            "timestamp": timestamp,
            "session_graph": {
                "source": source,
                "timestamp_source": ts_source,
                "top_option": top,
                "top_score": top_score,
                "base_option": base_option,
                "base_score": base_score,
            },
        }
        diagnostics["items"][f"{video_id}:{effect_id}"] = {
            "source": source,
            "option": selected,
            "timestamp": timestamp,
            "timestamp_source": ts_source,
            "top_option": top,
            "top_score": top_score,
            "base_option": base_option,
            "base_score": base_score,
            "scores": scores,
        }
        source_counts[source] += 1

    family_report = {
        f"{video_id}:{family_key}": {
            "video_id": video_id,
            "family_key": family_key,
            "text_example": family.text_example,
            "occurrences": len(family.occurrences),
            "base_vote_count": sum(family.base_votes.values()),
            "text_vote_count": sum(family.text_votes.values()),
            "shared_timestamp": family.shared_timestamp,
            "timestamp_candidate_count": len(family.timestamp_candidates),
            "effect_match_candidate_count": len(family.effect_match_candidates),
        }
        for (video_id, family_key), family in sorted(families.items())
    }
    diagnostics["n"] = sum(len(effects) for effects in predictions["SEGMENT"].values())
    diagnostics["source_counts"] = dict(source_counts.most_common())
    diagnostics["families"] = family_report
    summary = {
        "n": diagnostics["n"],
        "source_counts": diagnostics["source_counts"],
        "family_count": len(families),
        "families_with_shared_timestamp": sum(
            1 for family in families.values() if family.shared_timestamp is not None
        ),
    }
    return predictions, diagnostics, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule-prior", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--base-predictions", default="")
    parser.add_argument("--text-predictions", default="")
    parser.add_argument(
        "--visual-raw",
        default="",
        help="Optional V3 raw visual evidence; only frame-grounded points enter family timing.",
    )
    parser.add_argument("--keys-jsonl", nargs="*", default=None)
    parser.add_argument("--base-option-weight", type=float, default=3.0)
    parser.add_argument("--text-option-weight", type=float, default=0.75)
    parser.add_argument("--min-text-confidence", type=float, default=0.88)
    parser.add_argument("--family-repeat-weight", type=float, default=0.08)
    parser.add_argument("--family-external-support-weight", type=float, default=0.55)
    parser.add_argument("--family-external-support-cap", type=float, default=1.65)
    parser.add_argument("--effect-slot-weight", type=float, default=0.08)
    parser.add_argument("--effect-slot-cap", type=float, default=0.5)
    parser.add_argument("--hard-conflict-penalty", type=float, default=0.8)
    parser.add_argument("--pronoun-conflict-penalty", type=float, default=0.8)
    parser.add_argument("--shared-timestamp-weight", type=float, default=0.45)
    parser.add_argument("--shared-timestamp-after-margin", type=float, default=1.0)
    parser.add_argument("--shared-timestamp-max-pre", type=float, default=60.0)
    parser.add_argument("--shared-timestamp-after-penalty", type=float, default=0.8)
    parser.add_argument("--family-time-cluster-threshold", type=float, default=1.25)
    parser.add_argument("--multi-support-time-bonus", type=float, default=0.25)
    parser.add_argument("--base-timestamp-weight", type=float, default=3.0)
    parser.add_argument("--text-timestamp-weight", type=float, default=1.0)
    parser.add_argument("--visual-timestamp-weight", type=float, default=0.8)
    parser.add_argument("--max-visual-timestamp-candidates", type=int, default=3)
    parser.add_argument("--effect-match-timestamp-weight", type=float, default=0.6)
    parser.add_argument("--effect-match-min-score", type=float, default=2.2)
    parser.add_argument("--effect-match-after-margin", type=float, default=0.5)
    parser.add_argument("--override-margin", type=float, default=1.15)
    parser.add_argument("--min-override-external-support", type=int, default=2)
    parser.add_argument("--allow-override-without-shared-time", action="store_true")
    parser.add_argument("--enable-safe-family-rescue", action="store_true")
    parser.add_argument("--safe-rescue-min-support", type=int, default=2)
    parser.add_argument("--safe-rescue-score-gap", type=float, default=0.5)
    parser.add_argument(
        "--allow-family-timestamp-refine",
        action="store_true",
        help="Refine a base timestamp only from leave-one-question-out family evidence.",
    )
    parser.add_argument("--min-family-timestamp-support", type=int, default=2)
    parser.add_argument("--max-family-timestamp-shift", type=float, default=1.0)
    # Development GT gives a median cause midpoint about 0.65s before the
    # effect onset. This is only a last-resort prior; family/transcript/video
    # evidence must take precedence when available.
    parser.add_argument("--fallback-offset", type=float, default=0.65)
    parser.add_argument(
        "--temporal-prior",
        default="",
        help="Optional JSON fitted from development GT; used only when no evidence timestamp exists.",
    )
    args = parser.parse_args()
    predictions, diagnostics, summary = solve(args)
    write_json(args.out, predictions)
    if args.diagnostics_out:
        write_json(args.diagnostics_out, diagnostics)
    if args.summary_out:
        write_json(args.summary_out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
