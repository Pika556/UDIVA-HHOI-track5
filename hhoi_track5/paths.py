from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .io_utils import load_json


@dataclass(frozen=True)
class HHOIPaths:
    annotations_dir: str = ""
    transcripts_en_dir: str = ""
    transcripts_dir: str = ""
    metadata_dir: str = ""
    starting_kit_dir: str = ""
    exo_video_dir: str = ""
    ego_e1_video_dir: str = ""
    causal_dir: str = ""
    test_mcqs: str = ""
    test_template: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "HHOIPaths":
        data = load_json(path)
        fields = {name: str(data.get(name, "")) for name in cls.__dataclass_fields__}
        return cls(**fields)


def require_dir(path: str, name: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{name} does not exist: {p}")
    if not p.is_dir():
        raise NotADirectoryError(f"{name} is not a directory: {p}")
    return p

