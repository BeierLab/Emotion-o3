"""EOI observation retrieval on sampled frames and independent 16 kHz audio."""

import math
import os

import numpy as np
from PIL import Image

from . import primitives as grounded_eval

TEMPORAL_IOU_THRESHOLD = 0.7
SPATIAL_IOU_THRESHOLD = 0.6
MIN_AUDIO_CROP_SECONDS = 1.0


def _visual_crop(frames, evidence, fps=5.0, padding=0.1) -> Image.Image:
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError("Expected video frames [T,C,H,W]")
    at_time = (
        evidence.at_time
        if evidence.at_time is not None
        else (evidence.start + evidence.end) / 2
    )
    index = max(0, min(frames.shape[0] - 1, round(float(at_time) * fps)))
    frame = frames[index]
    if frame.shape[0] in (1, 3, 4):
        frame = np.transpose(frame, (1, 2, 0))
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame * (255 if frame.max() <= 1 else 1), 0, 255).astype(
            np.uint8
        )
    height, width = frame.shape[:2]
    x, y, w, h = (float(v) for v in evidence.bbox)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError("Invalid bbox")
    left = max(0, int((x - padding * w) * width / 100))
    top = max(0, int((y - padding * h) * height / 100))
    right = min(width, math.ceil((x + (1 + padding) * w) * width / 100))
    bottom = min(height, math.ceil((y + (1 + padding) * h) * height / 100))
    if right <= left or bottom <= top:
        raise ValueError("Empty visual crop")
    crop = Image.fromarray(frame[top:bottom, left:right, :3])
    if min(crop.size) < 28:
        scale = 28 / min(crop.size)
        crop = crop.resize(
            (math.ceil(crop.width * scale), math.ceil(crop.height * scale)),
            Image.Resampling.BICUBIC,
        )
    return crop


def _audio_crop(audio, evidence):
    waveform, rate = audio
    waveform = np.asarray(waveform, dtype=np.float32)
    rate = int(rate)
    if rate <= 0:
        raise ValueError("Invalid audio sample rate")
    min_samples = math.ceil(MIN_AUDIO_CROP_SECONDS * rate)
    if len(waveform) < min_samples:
        raise ValueError("Source audio is too short for a crop")
    start = max(0, int(evidence.start * rate))
    end = min(len(waveform), int(evidence.end * rate))
    if end <= start:
        raise ValueError("Empty audio crop")
    if end - start < min_samples:
        center = (start + end) // 2
        start = max(0, min(center - min_samples // 2, len(waveform) - min_samples))
        end = start + min_samples
    return waveform[start:end].copy(), rate


def _interval_iou(a, b):
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union > 0 else float(a.start == b.start)


def _bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    intersection = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0.0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _same_crop(a, b):
    if (a.bbox is None) != (b.bbox is None):
        return False
    if _interval_iou(a, b) < TEMPORAL_IOU_THRESHOLD:
        return False
    if a.bbox is None:
        return True
    if (
        a.at_time is not None
        and b.at_time is not None
        and abs(a.at_time - b.at_time) > 0.4
    ):
        return False
    return _bbox_iou(a.bbox, b.bbox) >= SPATIAL_IOU_THRESHOLD


def _group_evidence(evidence):
    groups = []
    for item in evidence:
        for group in groups:
            if all(_same_crop(item, member) for member in group):
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def _observations(think, frames, audio):
    parts = [
        {
            "type": "text",
            "text": (
                "Determine the emotion directly from these localized audio and visual observations. "
                "Output only one <answer>[emotion labels]</answer>.\n\nLocalized observations:\n"
            ),
        }
    ]
    images, audios = [], []
    image_limit = int(os.environ.get("MM_IMAGE_LIMIT", "16"))
    audio_limit = int(os.environ.get("MM_AUDIO_LIMIT", "17"))
    for group in _group_evidence(grounded_eval.parse_evidence(think)):
        evidence = group[0]
        visual = evidence.bbox is not None
        if (visual and len(images) >= image_limit) or (
            not visual and len(audios) >= audio_limit
        ):
            continue
        try:
            crop = (
                _visual_crop(frames, evidence)
                if visual
                else _audio_crop(audio, evidence)
            )
        except (ValueError, TypeError, IndexError):
            continue
        modality = "visual" if visual else "audio"
        descriptions = list(dict.fromkeys(item.text for item in group))
        parts.append(
            {
                "type": "text",
                "text": (
                    f"{modality} evidence: {', '.join(descriptions)} "
                    f"({evidence.start:.2f}s-{evidence.end:.2f}s)."
                ),
            }
        )
        if visual:
            parts.append({"type": "image"})
            images.append(crop)
        else:
            parts.append({"type": "audio"})
            audios.append(crop)
    return parts, images, audios
