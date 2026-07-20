from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io_utils import load_json, norm_vid, parse_srt, write_jsonl
from .metadata_utils import load_metadata
from .family_aware_fusion import load_predictions
from .option_family_prior import normalize_option_text


SYSTEM_NOTES = """You are solving HHOI Track 5 causal MCQs from a two-person
LEGO-building study. Use an option-family-first, evidence-grounded method.
Do not reveal chain-of-thought. Return only JSON.

Key prior:
- The four distractors are often single-attribute perturbations of one
  annotation-like cause sentence.
- Check participant swaps, brick ids, hand, step/page, color, pronouns,
  target/to_whom, and dialogue order.
- Communicative effects are often caused by the other person's preceding
  question/action; correction effects are often caused by the same person's
  earlier mistake.
- A repeated option-family is strong only when it is uncontested and compatible
  with the effect and transcript. Competing or multi-family cases need evidence.
- Leakage strings such as "why started:" are candidates, not answers; verify
  that they causally explain this exact effect.
- Do not choose an option merely because it shares the effect subject/object.
  The cause may have a different subject/object, but it must explain the effect
  in time."""


def _line_mid(row: dict) -> float:
    return (float(row["start"]) + float(row["end"])) / 2.0


def _window_lines(rows: list[dict], start: float, end: float, max_lines: int) -> list[dict]:
    selected = [row for row in rows if start <= _line_mid(row) <= end]
    if len(selected) <= max_lines:
        return selected
    return selected[-max_lines:]


def _normalize_transcript_text(text: str) -> str:
    text = str(text or "")
    text = re_sub_part(text, "PART.1", "Participant A")
    text = re_sub_part(text, "PART.2", "Participant B")
    return text


def re_sub_part(text: str, part: str, participant: str) -> str:
    import re

    return re.sub(rf"\b{re.escape(part)}\b", participant, text)


def _locked_facts(rule_prior: dict, video_id: str, exclude_effect_id: str, max_items: int) -> list[dict]:
    facts = []
    effects = rule_prior.get("SEGMENT", {}).get(video_id, {})
    for effect_id, row in effects.items():
        if effect_id == exclude_effect_id:
            continue
        decision = row.get("decision") or {}
        if not decision.get("lock"):
            continue
        option = decision.get("option", "")
        option_text = (row.get("options") or {}).get(option, "")
        timestamp = row.get("timestamp")
        facts.append(
            {
                "effect_id": effect_id,
                "option": option,
                "source": decision.get("source", ""),
                "timestamp": timestamp,
                "cause_sentence": option_text,
                "effect": (row.get("effect") or {}).get("description", ""),
            }
        )
    facts.sort(key=lambda item: (str(item["source"]), str(item["effect_id"])))
    return facts[:max_items]


def _family_context(rule_prior: dict, video_id: str, effect_id: str, options: dict[str, str], max_items: int) -> list[dict]:
    signatures = {}
    for label, text in options.items():
        signatures[label] = normalize_option_text(text)
    out = []
    for other_effect_id, row in rule_prior.get("SEGMENT", {}).get(video_id, {}).items():
        if other_effect_id == effect_id:
            continue
        for label, text in (row.get("options") or {}).items():
            for current_label, current_text in signatures.items():
                if normalize_option_text(text) == current_text:
                    out.append(
                        {
                            "current_option": current_label,
                            "other_effect_id": other_effect_id,
                            "other_option": label,
                            "same_sentence": text,
                            "other_decision": row.get("decision") or {},
                        }
                    )
                    break
        if len(out) >= max_items:
            break
    return out[:max_items]


def _compact_features(row: dict) -> dict:
    out = {}
    for label, feat in (row.get("features") or {}).items():
        out[label] = {
            "family": {
                "exact_repeat_count": feat["family"]["exact_repeat_count"],
                "near_repeat_count": feat["family"]["near_repeat_count"],
                "exact_family_id": feat["family"]["exact_family_id"],
                "near_family_id": feat["family"]["near_family_id"],
            },
            "effect_slots": feat["effect_slots"],
            "pronoun": feat["pronoun"],
            "leakage": feat["leakage"],
            "median_sum": feat["median_distance"]["sum"],
        }
    return out


def _build_prompt(job: dict) -> str:
    options = "\n".join(f"{label}. {text}" for label, text in sorted(job["options"].items()))
    transcript = "\n".join(
        f"[{row['start']:.2f}-{row['end']:.2f}] {_normalize_transcript_text(row.get('text', ''))}"
        for row in job.get("transcript_window", [])
    ) or "No transcript lines in window."
    base_prediction = job.get("base_prediction") or {}
    fallback_rule = (
        "If the transcript/rule/metadata evidence is insufficient, keep the "
        "base prediction and set confidence <= 0.55 with needs_visual_check=true."
        if base_prediction
        else "If evidence is insufficient, mark needs_visual_check=true and use low confidence."
    )
    return f"""{SYSTEM_NOTES}

Task:
Choose the cause option A-E and a cause timestamp for one HHOI Track 5 question.
Use this dictionary-order policy:
1. Hard-eliminate options with pronoun-gender or explicit effect-slot conflict.
2. Trust an uncontested locked family only if it fits the effect and transcript.
3. Treat leakage as a semantic candidate, never as automatic truth.
4. For competing/multi-family, use transcript order and metadata to decide.
5. If still uncertain, prefer the base visual prediction and request visual check.
{fallback_rule}

Speaker mapping:
PART.1 = Participant A
PART.2 = Participant B

Effect:
id={job['effect_id']}
time={job['effect']['t_b']} to {job['effect']['t_e']}
description={job['effect']['description']}

Options:
{options}

Base visual prediction:
{json.dumps(base_prediction, ensure_ascii=False)}

Rule prior candidate, not an answer:
{json.dumps(job['rule_decision'], ensure_ascii=False)}

Per-option rule features:
{json.dumps(job['rule_features'], ensure_ascii=False)}

Locked cause facts from this session:
{json.dumps(job['locked_facts'], ensure_ascii=False)}

Repeated-family context involving this question's option texts:
{json.dumps(job.get('family_context') or [], ensure_ascii=False)}

Session metadata:
{json.dumps(job.get('metadata') or {}, ensure_ascii=False)}

Transcript window:
{transcript}

Return exactly this JSON schema:
{{"option":"A","timestamp":0.0,"evidence_type":"family|transcript|metadata|rule|leakage_semantic|prior|visual_needed","evidence":"brief evidence under 25 words","confidence":0.0,"needs_visual_check":false}}
"""


def build(args: argparse.Namespace) -> list[dict]:
    rule_prior = load_json(args.rule_prior)
    metadata = load_metadata(args.metadata_dir)
    base_predictions = {} if args.blind_to_base else load_predictions(args.base_predictions)
    srt_cache: dict[str, list[dict]] = {}
    jobs = []
    for video_key, effects in rule_prior.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        if video_id not in srt_cache:
            srt_cache[video_id] = parse_srt(Path(args.transcripts_en_dir) / f"{video_id}.srt")
        for effect_id, row in effects.items():
            effect = row.get("effect") or {}
            start = max(0.0, float(effect.get("t_b", 0.0)) - args.pre)
            end = float(effect.get("t_e", effect.get("t_b", 0.0))) + args.post
            job = {
                "job_id": f"{video_id}:{effect_id}",
                "video_id": video_id,
                "effect_id": effect_id,
                "effect": effect,
                "options": row.get("options") or {},
                "rule_decision": row.get("decision") or {},
                "rule_features": _compact_features(row),
                "locked_facts": _locked_facts(rule_prior, video_id, effect_id, args.max_locked_facts),
                "family_context": _family_context(
                    rule_prior,
                    video_id,
                    effect_id,
                    row.get("options") or {},
                    args.max_family_context,
                ),
                "metadata": metadata.get(video_id, row.get("metadata") or {}),
                "transcript_window": _window_lines(srt_cache[video_id], start, end, args.max_transcript_lines),
                "base_prediction": base_predictions.get((video_id, effect_id), {}),
            }
            job["prompt"] = _build_prompt(job)
            jobs.append(job)
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule-prior", required=True)
    parser.add_argument("--transcripts-en-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--metadata-dir", default="")
    parser.add_argument("--base-predictions", default="")
    parser.add_argument(
        "--blind-to-base",
        action="store_true",
        help="Omit the VLM answer so the text path provides independent evidence.",
    )
    parser.add_argument("--pre", type=float, default=40.0)
    parser.add_argument("--post", type=float, default=5.0)
    parser.add_argument("--max-transcript-lines", type=int, default=40)
    parser.add_argument("--max-locked-facts", type=int, default=20)
    parser.add_argument("--max-family-context", type=int, default=20)
    args = parser.parse_args()
    jobs = build(args)
    write_jsonl(args.out, jobs)
    print(json.dumps({"wrote": args.out, "jobs": len(jobs)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
