from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class TimedFrame:
    time: float
    image: Image.Image


def sample_timed_frames_cv2(
    video_path: str,
    start: float,
    end: float,
    fps: float,
    max_frames: int,
    *,
    anchor_times: list[float] | None = None,
) -> list[TimedFrame]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = max(0.0, float(end) - float(start))
    n = min(int(max_frames), max(1, int(duration * float(fps)) + 1))
    base_times = [float(start) + duration * i / max(1, n - 1) for i in range(n)]
    anchors = [
        float(t)
        for t in (anchor_times or [])
        if float(start) <= float(t) <= float(end)
    ]
    times = sorted({round(t, 3) for t in base_times + anchors})
    if len(times) > int(max_frames):
        keep = {round(t, 3) for t in anchors}
        remaining = [t for t in times if t not in keep]
        budget = max(0, int(max_frames) - len(keep))
        if budget and remaining:
            step = max(1, len(remaining) // budget)
            sampled = remaining[::step][:budget]
        else:
            sampled = []
        times = sorted(keep | set(sampled))
    frames: list[TimedFrame] = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * native_fps))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(TimedFrame(time=t, image=Image.fromarray(frame)))
    cap.release()
    return frames


def _interval_hit(t: float, interval: tuple[float, float] | None) -> bool:
    if not interval:
        return False
    return float(interval[0]) <= float(t) <= float(interval[1])


def _fit(image: Image.Image, tile_size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tile_size, tile_size), "white")
    x = (tile_size - image.width) // 2
    y = (tile_size - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_frame_sheet(
    frames: list[TimedFrame],
    *,
    effect_window: tuple[float, float] | None = None,
    candidate_window: tuple[float, float] | None = None,
    tile_size: int = 336,
    columns: int = 0,
    title: str = "",
    frame_ids: list[str] | None = None,
) -> Image.Image:
    if not frames:
        return Image.new("RGB", (tile_size, tile_size), "white")
    cols = columns or max(1, ceil(sqrt(len(frames))))
    rows = ceil(len(frames) / cols)
    title_h = 34 if title else 0
    sheet = Image.new("RGB", (cols * tile_size, rows * tile_size + title_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        title_font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()
    if title:
        draw.rectangle((0, 0, sheet.width, title_h), fill=(245, 245, 245))
        draw.text((10, 8), title, fill=(0, 0, 0), font=title_font)

    for i, frame in enumerate(frames):
        col = i % cols
        row = i // cols
        x0 = col * tile_size
        y0 = title_h + row * tile_size
        tile = _fit(frame.image, tile_size)
        sheet.paste(tile, (x0, y0))

        if _interval_hit(frame.time, effect_window):
            color = (220, 30, 30)
            label = "EFFECT"
        elif _interval_hit(frame.time, candidate_window):
            color = (20, 150, 60)
            label = "CAND"
        elif effect_window and frame.time < float(effect_window[0]):
            color = (20, 150, 60)
            label = "BEFORE"
        else:
            color = (120, 120, 120)
            label = "CTX"

        for inset in range(5):
            draw.rectangle(
                (x0 + inset, y0 + inset, x0 + tile_size - 1 - inset, y0 + tile_size - 1 - inset),
                outline=color,
            )
        frame_id = frame_ids[i] if frame_ids and i < len(frame_ids) else ""
        text = f"{frame_id}  t={frame.time:.2f}s {label}".strip()
        tw = draw.textlength(text, font=font)
        draw.rectangle((x0 + 6, y0 + 6, x0 + 14 + tw, y0 + 32), fill=(255, 255, 255))
        draw.text((x0 + 10, y0 + 10), text, fill=color, font=font)
    return sheet


def sample_frame_sheet_cv2(
    video_path: str,
    start: float,
    end: float,
    fps: float,
    max_frames: int,
    *,
    effect_window: tuple[float, float] | None = None,
    candidate_window: tuple[float, float] | None = None,
    tile_size: int = 336,
    title: str = "",
) -> Image.Image:
    anchors: list[float] = []
    for interval in [effect_window, candidate_window]:
        if interval:
            anchors.extend([float(interval[0]), (float(interval[0]) + float(interval[1])) / 2.0, float(interval[1])])
    frames = sample_timed_frames_cv2(video_path, start, end, fps, max_frames, anchor_times=anchors)
    return make_frame_sheet(
        frames,
        effect_window=effect_window,
        candidate_window=candidate_window,
        tile_size=tile_size,
        title=title,
    )
