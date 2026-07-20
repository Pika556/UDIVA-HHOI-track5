from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io_utils import load_json, norm_vid, write_jsonl
from .option_parser import analyze_options
from .paths import HHOIPaths


def find_video(video_dir: str, video_id: str) -> str:
    root = Path(video_dir)
    candidates = [
        root / f"{video_id}.mp4",
        root / f"{int(video_id)}.mp4" if video_id.isdigit() else root / f"{video_id}.mp4",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(root / f"{video_id}.mp4")


def build(args: argparse.Namespace) -> list[dict]:
    paths = HHOIPaths.from_json(args.paths) if args.paths else HHOIPaths(exo_video_dir=args.video_dir)
    mcqs = load_json(args.mcqs)
    rows = []
    for video_key, effects in mcqs.get("SEGMENT", {}).items():
        video_id = norm_vid(video_key)
        video_path = find_video(paths.exo_video_dir, video_id)
        ego_path = find_video(paths.ego_e1_video_dir, video_id) if paths.ego_e1_video_dir and args.include_ego else ""
        for effect_id, node in effects.items():
            effect = node["effect"]
            effect_start = float(effect["t_b"])
            effect_end = float(effect["t_e"])
            option_analysis = analyze_options(effect, node["options"])
            rows.append(
                {
                    "job_id": f"{video_id}:{effect_id}",
                    "video_id": video_id,
                    "effect_id": effect_id,
                    "video_path": video_path,
                    "ego_e1_path": ego_path,
                    "effect": effect,
                    "options": node["options"],
                    **option_analysis,
                    "coarse_window": [max(0.0, effect_start - args.coarse_pre), effect_end + args.post],
                    "mid_window": [max(0.0, effect_start - args.mid_pre), effect_end + args.post],
                    "short_window": [max(0.0, effect_start - args.short_pre), effect_end + args.short_post],
                }
            )
            if args.limit and len(rows) >= args.limit:
                return rows
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="")
    parser.add_argument("--mcqs", required=True)
    parser.add_argument("--video-dir", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--coarse-pre", type=float, default=45.0)
    parser.add_argument("--mid-pre", type=float, default=20.0)
    parser.add_argument("--short-pre", type=float, default=8.0)
    parser.add_argument("--post", type=float, default=5.0)
    parser.add_argument("--short-post", type=float, default=3.0)
    parser.add_argument("--include-ego", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = build(args)
    write_jsonl(args.out, rows)
    print(json.dumps({"jobs": len(rows), "out": args.out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
