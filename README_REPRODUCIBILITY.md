# HHOI Track 5 V2 Full-Safe Reproducibility Package

This package contains only the scripts and Python modules required for the
submitted `full_safe_short8_forum_confirmed_ca` system (BigBoat, submission ID
844004).
The public test leaderboard reports `Temporal Accuracy = 0.2308`, `MC Accuracy
= 0.5513`, and `Final Score = 3.5`.

## Package contents

- `hhoi_track5/`: Track 5 Python source.
- `scripts/run_test_full_safe.sh`: exact top-level V2 inference pipeline.
- `scripts/run_test_vlm_only.sh`: timestamp-grounded visual base.
- `scripts/run_test_fusion.sh`: family, transcript, metadata and session fusion stage.
- `environment/`: Conda/Docker instructions and environment-capture script.

No HHOI data, predictions, videos, transcripts, metadata, model weights, or
authentication tokens are included.

## Hardware and software

The submitted run used one NVIDIA RTX Pro 6000 GPU with 96 GB VRAM and Python
3.11 in the `hhoi_vlm_bw` Conda environment. The core model was
`Qwen/Qwen3.6-27B` loaded in BF16, without 4-bit quantization and without any
fine-tuning. CUDA-capable PyTorch and an installed FFmpeg/OpenCV video backend
are required.

Create the environment using `environment/environment.yml`, then record the
exact environment actually used with:

```bash
bash environment/capture_environment.sh
```

This writes a portable Conda export, `pip freeze`, Python version and GPU
information into `environment/captured/`. Include that directory in the final
archive sent to organizers.

## Data layout

Mount or place the official test package below a `DATA_ROOT` directory. The
runner searches common competition locations automatically; the following
layout was used on our server:

```text
$DATA_ROOT/test/causal_MCQS.json
$DATA_ROOT/test/causal_template.json
$DATA_ROOT/test/audiovisual/exo/<video_id>.mp4
$DATA_ROOT/test/transcripts_en/<video_id>.srt       # when distributed
$DATA_ROOT/test/metadata/                            # when distributed
```

The code performs no network retrieval at inference except model loading from
an already populated Hugging Face cache or an explicitly permitted Hugging Face
download. Set `HF_HOME` to a local cache if required.

## Exact V2 reproduction command

From the package root:

```bash
chmod +x scripts/*.sh environment/*.sh

export DATA_ROOT=/absolute/path/to/HHOI
export PROJECT_DIR=$(pwd)
export HF_HOME=/absolute/path/to/huggingface-cache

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

The final nested JSON is written to:

```text
outputs_upload/full_safe_short8_forum_confirmed_ca/submission/
  full_safe_short8_forum_confirmed_ca_causal.json
```

For the organizer-confirmed Codabench format, zip exactly that one JSON file:

```bash
cd outputs_upload/full_safe_short8_forum_confirmed_ca/submission
zip -j full_safe_short8_forum_confirmed_ca.zip \
  full_safe_short8_forum_confirmed_ca_causal.json
```

The JSON uses the top-level key `causal` and `.mp4` video identifiers.

## Scope of the claimed result

The configuration above is the complete method used for the claimed
`0.2308 / 0.5513 / 3.5` result. No model training or fine-tuning is required.

## Before sending to organizers

1. Run `environment/capture_environment.sh` on the original server.
2. Replace the `TODO` team fields and repository/archive URL in
   `factsheet/main.tex`.
3. Compile the fact sheet PDF and add the PDF, `.tex`, `.bib`, figure and
   class files to the archive.
4. Confirm no HHOI data, predictions, model weights, credentials or caches are
   present in the final release ZIP.
