# BigBoat HHOI Track 5 V2 Public Code Release

This is the reproducibility package for the BigBoat submission to **Track 5:
Multimodal Exocentric Causal Event Grounding** of the ECCV 2026 ChaLearn
UDIVA-HHOI Challenge.

| Item | Value |
| --- | --- |
| Submitted system | `full_safe_short8_forum_confirmed_ca` |
| CodaBench submission ID | `844004` |
| Test temporal accuracy | `0.2308` |
| Test MC accuracy | `0.5513` |
| Test final score | `3.5` |
| Public rank | `4` |

## Start here

Read [README_REPRODUCIBILITY.md](README_REPRODUCIBILITY.md) for the exact
environment and command. The submitted V2 execution is:

```bash
export DATA_ROOT=/absolute/path/to/HHOI
export PROJECT_DIR=$(pwd)

RUN_TAG=full_safe_short8_forum_confirmed_ca \
BASE_RUN_TAG=full_safe_short8_forum_confirmed_ca_base_vlm \
UPLOAD_OUT_ROOT=outputs_upload \
MODEL=Qwen/Qwen3.6-27B \
MAX_FRAMES=8 \
FPS=0.5 \
WINDOW_NAME=short_window \
DTYPE=bf16 \
USE_4BIT=0 \
MIN_TEXT_CONFIDENCE=0.92 \
TEXT_SAMPLES=1 \
TEXT_TEMPERATURE=0 \
TEXT_MAX_NEW_TOKENS=384 \
ENABLE_SESSION_GRAPH=1 \
START_INDEX=0 \
LIMIT=0 \
RESUME=1 \
bash scripts/run_test_full_safe.sh
```

## What is included

- `hhoi_track5/`: the Python implementation.
- `scripts/`: the three launch scripts used by the V2 pipeline.
- `environment/`: Conda/Docker instructions plus an exact server-environment capture script.

The official fact sheet is distributed separately to the challenge organizers.

No challenge data, saved predictions, model weights, Hugging Face cache,
credentials or personal server paths are included. This archive contains only
the code required to reproduce submission ID 844004.

