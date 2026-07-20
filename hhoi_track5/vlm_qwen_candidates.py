from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .frame_sheet import TimedFrame, sample_timed_frames_cv2
from .io_utils import read_jsonl, write_jsonl
from .model_panel_schema import extract_json_payload
from .shard_utils import existing_job_keys, iter_job_slice, job_key, load_existing_rows


SYSTEM_PROMPT = """You are a precise video event annotator for HHOI causal grounding.
Return exactly one compact valid JSON object and nothing else.
Do not write markdown fences, explanations, analysis, or chain-of-thought.
Do not guess timestamps outside the provided window.
Your job is not free-form multiple choice voting. Ground evidence, verify the
option attributes that differ across A-E, and return structured evidence for
every option. Each observed option record must include evidence_frame_id,
timestamp, subject, action, object, hand, confidence, and evidence_text.
The evidence_frame_id is mandatory: timestamps must be grounded to one of the
provided selectable cause frames, never inferred from image order alone.
Evaluate every option independently before naming a provisional best option.
Effect-reference frames explain the question but are never cause evidence."""


def _font(size: int = 24):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def label_timed_frame(frame: TimedFrame, frame_id: str) -> Image.Image:
    """Burn an absolute timestamp into a frame so vision and text stay aligned."""
    image = frame.image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    label = f"{frame_id}  t={frame.time:.3f}s"
    font = _font()
    bbox = draw.textbbox((0, 0), label, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    pad = 8
    draw.rectangle((0, 0, width + 2 * pad, height + 2 * pad), fill=(255, 255, 255))
    color = (20, 80, 190) if frame_id.upper().startswith("C") else (190, 0, 0)
    draw.text((pad, pad), label, fill=color, font=font)
    return image


def frame_manifest(frames: list[TimedFrame], prefix: str = "F", selectable: bool = True) -> list[dict]:
    return [
        {
            "frame_id": f"{prefix}{i:02d}",
            "timestamp": round(frame.time, 3),
            "selectable": selectable,
        }
        for i, frame in enumerate(frames)
    ]


def _dedupe_timed_frames(frames: list[TimedFrame]) -> list[TimedFrame]:
    by_time = {round(frame.time, 3): frame for frame in frames}
    return [by_time[t] for t in sorted(by_time)]


def sample_multiscale_frames(
    job: dict,
    window: list[float],
    max_cause_frames: int,
    dense_seconds: float,
) -> tuple[list[TimedFrame], list[TimedFrame]]:
    """Sample long-range cause context plus dense pre-effect context.

    Cause frames stop at effect onset. Effect frames are separate references and
    are not valid timestamp choices, preventing the old effect-frame shortcut.
    """
    effect = job.get("effect") or {}
    effect_start = float(effect.get("t_b", window[1]))
    effect_end = float(effect.get("t_e", effect_start))
    cause_start = max(0.0, float(window[0]))
    cause_end = max(cause_start, effect_start)
    dense_start = max(cause_start, cause_end - max(0.2, float(dense_seconds)))
    max_cause_frames = max(2, int(max_cause_frames))
    coarse_budget = max(1, int(round(max_cause_frames * 0.625)))
    dense_budget = max(1, max_cause_frames - coarse_budget)

    coarse: list[TimedFrame] = []
    if dense_start > cause_start + 1e-4:
        coarse = sample_timed_frames_cv2(
            job["video_path"], cause_start, dense_start, 1000.0, coarse_budget
        )
    dense = sample_timed_frames_cv2(
        job["video_path"], dense_start, cause_end, 1000.0, dense_budget,
        anchor_times=[cause_end],
    )
    cause_frames = _dedupe_timed_frames(coarse + dense)
    if len(cause_frames) > max_cause_frames:
        cause_frames = cause_frames[:max_cause_frames]

    effect_frames = sample_timed_frames_cv2(
        job["video_path"], effect_start, max(effect_end, effect_start + 0.04),
        1000.0, 2, anchor_times=[effect_start, effect_end],
    )
    return cause_frames, _dedupe_timed_frames(effect_frames)[:2]


def _expand_option_evidence(parsed: dict) -> dict:
    """Convert the v3 per-option schema into the legacy candidate panel schema."""
    evidence = parsed.get("option_evidence")
    if not isinstance(evidence, dict):
        return parsed
    candidates = []
    for label in sorted(evidence):
        item = evidence.get(label)
        if not isinstance(item, dict) or not bool(item.get("observed", False)):
            continue
        frame_id = str(item.get("evidence_frame_id") or item.get("frame_id") or "")
        candidates.append(
            {
                "evidence_frame_id": frame_id,
                "timestamp": item.get("timestamp"),
                "t_b": item.get("t_b", item.get("timestamp")),
                "t_e": item.get("t_e", item.get("timestamp")),
                "subject": item.get("subject", ""),
                "action": item.get("action", ""),
                "target": item.get("target", item.get("object", "")),
                "option_labels": [str(label).upper()[:1]],
                "verified_slots": item.get("verified_slots") or {
                    "subject": item.get("subject", ""),
                    "target": item.get("target", item.get("object", "")),
                    "hand": item.get("hand", ""),
                    "near_whom": item.get("near_whom", ""),
                    "to_whom": item.get("to_whom", ""),
                },
                "confidence": item.get("confidence", 0.0),
                "evidence_text": item.get("evidence_text", item.get("evidence", "")),
                "observed": True,
            }
        )
    parsed["candidates"] = candidates
    provisional = parsed.get("provisional_best") or {}
    provisional_option = str(
        provisional.get("option") if isinstance(provisional, dict) else provisional or ""
    ).upper()[:1]
    matching = [
        (i, candidate)
        for i, candidate in enumerate(candidates)
        if provisional_option in candidate.get("option_labels", [])
    ]
    if matching:
        best_index, best_candidate = matching[0]
    elif candidates:
        best_index, best_candidate = max(
            enumerate(candidates), key=lambda row: float(row[1].get("confidence") or 0.0)
        )
        provisional_option = best_candidate["option_labels"][0]
    else:
        best_index, best_candidate = -1, {}
    parsed["best"] = {
        "option": provisional_option,
        "timestamp": best_candidate.get("timestamp"),
        "evidence_frame_id": best_candidate.get("evidence_frame_id", ""),
        "candidate_index": best_index,
        "confidence": best_candidate.get("confidence", 0.0),
    }
    return parsed


def ground_response_to_frames(raw: str, manifest: list[dict], window: list[float]) -> dict | None:
    """Bind model timestamps to explicit frame evidence while preserving raw output."""
    parsed = extract_json_payload(raw)
    if not isinstance(parsed, dict):
        return None
    parsed = _expand_option_evidence(parsed)
    by_id = {row["frame_id"].upper(): float(row["timestamp"]) for row in manifest}
    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
        parsed["candidates"] = candidates
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        frame_id = str(candidate.get("evidence_frame_id") or candidate.get("frame_id") or "").upper()
        if frame_id in by_id:
            candidate["evidence_frame_id"] = frame_id
            candidate["model_timestamp"] = candidate.get("timestamp")
            candidate["timestamp"] = by_id[frame_id]
            candidate["t_b"] = by_id[frame_id]
            candidate["t_e"] = by_id[frame_id]
            candidate["timestamp_grounding"] = "evidence_frame"
        else:
            try:
                timestamp = float(candidate.get("timestamp"))
            except (TypeError, ValueError):
                timestamp = None
            if timestamp is not None:
                candidate["timestamp"] = round(max(float(window[0]), min(float(window[1]), timestamp)), 3)
                candidate["timestamp_grounding"] = "clamped_model_timestamp"

    best = parsed.get("best")
    if not isinstance(best, dict):
        best = {}
        parsed["best"] = best
    best_frame_id = str(best.get("evidence_frame_id") or best.get("frame_id") or "").upper()
    if best_frame_id in by_id:
        best["evidence_frame_id"] = best_frame_id
        best["model_timestamp"] = best.get("timestamp")
        best["timestamp"] = by_id[best_frame_id]
        best["timestamp_grounding"] = "evidence_frame"
    try:
        best_index = int(best.get("candidate_index"))
    except (TypeError, ValueError):
        best_index = -1
    if 0 <= best_index < len(candidates) and isinstance(candidates[best_index], dict):
        candidate = candidates[best_index]
        if candidate.get("timestamp") is not None:
            if "model_timestamp" not in best:
                best["model_timestamp"] = best.get("timestamp")
            best["timestamp"] = candidate["timestamp"]
        if candidate.get("evidence_frame_id"):
            best["evidence_frame_id"] = candidate["evidence_frame_id"]
            best["timestamp_grounding"] = "evidence_frame"
    return parsed


def build_prompt(
    job: dict,
    window_name: str,
    cause_manifest: list[dict],
    effect_manifest: list[dict],
) -> str:
    window = job[window_name]
    options = "\n".join(f"{k}: {v}" for k, v in sorted(job["options"].items()))
    effect = job["effect"]
    diff = job.get("option_diff", {})
    contested_lines = []
    for slot, meta in diff.get("contested_slots", {}).items():
        values = "; ".join(f"{value}: {','.join(labels)}" for value, labels in meta.get("values", {}).items())
        contested_lines.append(
            f"- {slot} ({meta.get('verifiability', 'unknown')}, weight={meta.get('weight', 0)}): {values}"
        )
    contested_text = "\n".join(contested_lines) or "- none detected"
    query_lines = []
    for label, query in sorted(job.get("option_guided_queries", {}).items()):
        query_lines.append(f"{label}: {query}")
    query_text = "\n".join(query_lines) or "No generated option-guided queries."
    manifest_text = "\n".join(
        f"- {row['frame_id']} = {row['timestamp']:.3f}s" for row in cause_manifest
    )
    effect_manifest_text = "\n".join(
        f"- {row['frame_id']} = {row['timestamp']:.3f}s" for row in effect_manifest
    )
    return f"""Video window: {window[0]:.3f}s to {window[1]:.3f}s.

Selectable cause-frame timeline (blue labels):
{manifest_text}

Effect-reference frames (red labels, NEVER valid as cause evidence):
{effect_manifest_text}

Effect event:
id: {job['effect_id']}
time: {effect['t_b']}s to {effect['t_e']}s
description: {effect['description']}

Candidate cause options:
{options}

Contested option attributes to verify:
{contested_text}

Option-guided retrieval queries:
{query_text}

Task:
Evaluate A-E independently. For each option, decide whether that exact event is
visibly present in the selectable C-frames before the effect. Match subject,
action transition, object/target, and hand. Do not prefer an option merely
because it resembles the effect or occurs nearest to it. Static hold/inspect is
not pick-up/attach unless a transition is visible.

For observed options, choose evidence_frame_id only from C-frames and set the
timestamp exactly to its printed time. E-frames explain the effect and cannot be
selected. Confidence means visual event-match confidence, not causal plausibility.
Keep each evidence_text under 18 words. After evaluating all five options, give
one provisional_best option with the strongest pre-effect event evidence.
Return only compact JSON with this schema:
{{
  "option_evidence": {{
    "A": {{"observed": true, "evidence_frame_id": "C00", "timestamp": 0.0, "subject": "", "action": "", "object": "", "hand": "", "confidence": 0.0, "evidence_text": ""}},
    "B": {{"observed": false, "evidence_frame_id": "", "timestamp": null, "subject": "", "action": "", "object": "", "hand": "", "confidence": 0.0, "evidence_text": ""}},
    "C": {{"observed": false, "evidence_frame_id": "", "timestamp": null, "subject": "", "action": "", "object": "", "hand": "", "confidence": 0.0, "evidence_text": ""}},
    "D": {{"observed": false, "evidence_frame_id": "", "timestamp": null, "subject": "", "action": "", "object": "", "hand": "", "confidence": 0.0, "evidence_text": ""}},
    "E": {{"observed": false, "evidence_frame_id": "", "timestamp": null, "subject": "", "action": "", "object": "", "hand": "", "confidence": 0.0, "evidence_text": ""}}
  }},
  "provisional_best": {{"option": "A", "reason": "strongest exact event match"}}
}}
No prose, no markdown fences, no comments before or after the JSON.
"""


def load_qwen(model_id: str, dtype: str, load_in_4bit: bool):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForMultimodalLM as ModelClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelClass

    kwargs = {"device_map": "auto", "trust_remote_code": True}
    if dtype == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
    elif dtype == "fp16":
        kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = "auto"
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.float16
        if dtype == "bf16":
            compute_dtype = torch.bfloat16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = ModelClass.from_pretrained(model_id, **kwargs)
    return processor, model


def apply_template(processor, messages: list[dict], enable_thinking: bool) -> str:
    if enable_thinking:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_one(
    processor,
    model,
    frames: list[Image.Image],
    prompt: str,
    max_new_tokens: int,
    enable_thinking: bool,
) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [{"type": "image", "image": frame} for frame in frames]
            + [{"type": "text", "text": prompt}],
        },
    ]
    text = apply_template(processor, messages, enable_thinking=enable_thinking)
    inputs = processor(text=[text], images=frames, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    input_len = inputs["input_ids"].shape[-1]
    generated = output[:, input_len:]
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    del inputs, output, generated
    return text


def clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--window-name", choices=["coarse_window", "mid_window", "short_window"], default="mid_window")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--dense-seconds", type=float, default=1.5)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--clear-cache-each", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    processor, model = load_qwen(args.model, args.dtype, args.load_in_4bit)
    rows = load_existing_rows(args.out, args.resume)
    done = existing_job_keys(rows)
    for i, job in iter_job_slice(args.jobs, args.start_index, args.limit):
        key = job_key(job)
        if args.resume and key in done:
            continue
        window = job[args.window_name]
        try:
            if args.clear_cache_each:
                clear_cuda_cache()
            cause_frames, effect_frames = sample_multiscale_frames(
                job, window, args.max_frames, args.dense_seconds
            )
            cause_manifest = frame_manifest(cause_frames, prefix="C", selectable=True)
            effect_manifest = frame_manifest(effect_frames, prefix="E", selectable=False)
            frames = [
                label_timed_frame(frame, cause_manifest[i]["frame_id"])
                for i, frame in enumerate(cause_frames)
            ] + [
                label_timed_frame(frame, effect_manifest[i]["frame_id"])
                for i, frame in enumerate(effect_frames)
            ]
            raw = generate_one(
                processor,
                model,
                frames,
                build_prompt(job, args.window_name, cause_manifest, effect_manifest),
                args.max_new_tokens,
                enable_thinking=args.enable_thinking,
            )
            grounded = ground_response_to_frames(raw, cause_manifest, window)
            rows.append(
                {
                    "job": job,
                    "raw_response": raw,
                    "parsed_response": grounded,
                    "frame_manifest": cause_manifest + effect_manifest,
                    "model": args.model,
                    "window_name": args.window_name,
                    "schema_version": "multiscale_option_evidence_v3",
                }
            )
            done.add(key)
            del frames, cause_frames, effect_frames
        except Exception as exc:
            rows.append(
                {
                    "job": job,
                    "error": repr(exc),
                    "model": args.model,
                    "window_name": args.window_name,
                    "schema_version": "multiscale_option_evidence_v3",
                }
            )
            done.add(key)
        if args.clear_cache_each:
            clear_cuda_cache()
        write_jsonl(args.out, rows)
    print(
        json.dumps(
            {
                "wrote": args.out,
                "rows": len(rows),
                "start_index": args.start_index,
                "limit": args.limit,
                "resume": args.resume,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
