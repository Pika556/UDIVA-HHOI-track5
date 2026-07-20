from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from .io_utils import load_json, norm_vid, write_json


def normalize_predictions(obj) -> dict[str, dict[str, dict]]:
    if "SEGMENT" in obj:
        out = {}
        for video_key, effects in obj["SEGMENT"].items():
            video_id = norm_vid(video_key)
            out[video_id] = {}
            for effect_id, pred in effects.items():
                out[video_id][effect_id] = {
                    "option": pred.get("option") or pred.get("predicted_option") or pred.get("label") or "",
                    "timestamp": pred.get("timestamp", pred.get("predicted_cause_timestamp")),
                }
        return out
    return obj


def fallback_from_mcqs(mcqs: dict | None, video_id: str, effect_id: str, offset: float) -> dict:
    if mcqs:
        per_video = mcqs.get("SEGMENT", {}).get(f"{video_id}.mp4") or mcqs.get("SEGMENT", {}).get(video_id)
        if per_video and effect_id in per_video:
            effect = per_video[effect_id]["effect"]
            return {"option": "A", "timestamp": max(0.0, float(effect["t_b"]) - offset)}
    return {"option": "A", "timestamp": 0.0}


def build(args: argparse.Namespace) -> dict:
    template = load_json(args.template)
    predictions = normalize_predictions(load_json(args.predictions))
    mcqs = load_json(args.mcqs) if args.mcqs else None
    # Keep all known wrappers. The official Codabench scoring package validates
    # the nested causal wrapper; the flat list is retained only for the public
    # webpage example until the platform-side format discrepancy is resolved.
    segment = {"SEGMENT": {}}
    causal = {"causal": {}}
    flat = []
    missing = 0

    for video_key, effects in template.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        segment["SEGMENT"][video_id] = {}
        causal["causal"][f"{video_id}.mp4"] = {}
        for effect_id in effects:
            pred = predictions.get(video_id, {}).get(effect_id)
            if not pred or not pred.get("option") or pred.get("timestamp") is None:
                missing += 1
                pred = fallback_from_mcqs(mcqs, video_id, effect_id, args.fallback_offset)
            option = str(pred["option"]).strip().upper()[:1] or "A"
            timestamp = round(float(pred["timestamp"]), 3)
            prediction = {
                "predicted_option": option,
                "predicted_cause_timestamp": timestamp,
            }
            segment["SEGMENT"][video_id][effect_id] = prediction
            causal["causal"][f"{video_id}.mp4"][effect_id] = dict(prediction)
            flat.append({"effect_id": effect_id, "causes": [{"label": option, "timestamp": timestamp}]})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    segment_path = out_dir / f"{args.name}_segment.json"
    causal_path = out_dir / f"{args.name}_causal.json"
    flat_path = out_dir / f"{args.name}_flat.json"
    zip_path = out_dir / f"{args.name}_flat.zip"
    write_json(segment_path, segment)
    write_json(causal_path, causal)
    write_json(flat_path, flat)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(flat_path, arcname=flat_path.name)
    return {
        "segment_json": str(segment_path),
        "causal_json": str(causal_path),
        "flat_json": str(flat_path),
        "flat_zip": str(zip_path),
        "missing_filled_by_fallback": missing,
        "effects": len(flat),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--mcqs", default="")
    parser.add_argument("--out", default="outputs/submission")
    parser.add_argument("--name", default="submission")
    parser.add_argument("--fallback-offset", type=float, default=0.904)
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
