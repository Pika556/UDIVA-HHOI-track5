from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .io_utils import read_jsonl


def job_key(job: dict) -> str:
    return f"{job.get('video_id')}:{job.get('effect_id')}"


def row_job_key(row: dict) -> str:
    job = row.get("job") or {}
    return job_key(job)


def judge_job_key(job: dict) -> str:
    return str(job.get("job_id") or job_key(job))


def row_judge_job_key(row: dict) -> str:
    job = row.get("job") or {}
    return judge_job_key(job)


def load_existing_rows(path: str | Path, resume: bool) -> list[dict]:
    path = Path(path)
    if not resume or not path.exists():
        return []
    return list(read_jsonl(path))


def existing_job_keys(rows: list[dict]) -> set[str]:
    return {row_job_key(row) for row in rows if row_job_key(row)}


def existing_judge_job_keys(rows: list[dict]) -> set[str]:
    return {row_judge_job_key(row) for row in rows if row_judge_job_key(row)}


def iter_job_slice(path: str | Path, start_index: int, limit: int) -> Iterator[tuple[int, dict]]:
    start_index = max(0, int(start_index))
    limit = max(0, int(limit))
    end_index = start_index + limit if limit else None
    for i, job in enumerate(read_jsonl(path)):
        if i < start_index:
            continue
        if end_index is not None and i >= end_index:
            break
        yield i, job
