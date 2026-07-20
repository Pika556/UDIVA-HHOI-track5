from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Iterator


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def norm_vid(value, width: int = 6) -> str:
    text = str(value).strip()
    if text.endswith(".mp4"):
        text = text[:-4]
    return text.zfill(width) if text.isdigit() else text


def mcq_video_key(video_id: str) -> str:
    return f"{norm_vid(video_id)}.mp4"


def parse_srt(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", text.strip()) if text.strip() else []
    time_re = re.compile(
        r"(\d\d):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*"
        r"(\d\d):(\d\d):(\d\d)[,.](\d{1,3})"
    )

    def to_seconds(h, m, s, ms) -> float:
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000

    rows = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = None
        match_i = 0
        for i, line in enumerate(lines[:3]):
            match = time_re.search(line)
            if match:
                match_i = i
                break
        if not match:
            continue
        rows.append(
            {
                "start": to_seconds(*match.groups()[:4]),
                "end": to_seconds(*match.groups()[4:]),
                "text": " ".join(lines[match_i + 1 :]),
            }
        )
    return rows


def tokenize(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_]+", text or "") if len(t) > 1}

