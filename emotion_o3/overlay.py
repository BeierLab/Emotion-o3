from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .text_data import TextSFTDataCollator, TextSFTDataset  # noqa: E402

FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _timestamp(seconds: float) -> str:
    return f"{seconds:.2f}".rstrip("0").rstrip(".") + "s"


def overlay_timestamp(frame: torch.Tensor, timestamp: float) -> torch.Tensor:
    """Render a timestamp on one decoded frame while preserving TCHW video input."""
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"Expected CHW RGB frame, got {tuple(frame.shape)}")

    original_dtype = frame.dtype
    image = Image.fromarray(
        frame.detach().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
        mode="RGB",
    )
    width, height = image.size
    font_size = 40
    font = _load_font(font_size)
    label = _timestamp(timestamp)

    draw = ImageDraw.Draw(image)
    stroke = 2
    padding = 4
    bounds = draw.textbbox((0, 0), label, font=font, stroke_width=stroke)
    text_height = bounds[3] - bounds[1]
    left = padding
    top = max(padding, height - padding - text_height - bounds[1])
    draw.text(
        (left, top),
        label,
        font=font,
        fill=(255, 0, 0),
        stroke_width=stroke,
        stroke_fill=(0, 0, 0),
    )
    array = torch.from_numpy(np.array(image, copy=True))
    return array.permute(2, 0, 1).contiguous().to(dtype=original_dtype)


def overlay_sampled_videos(videos: Sequence[Any]) -> List[torch.Tensor]:
    overlaid_videos = []
    for item in videos:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("Expected each video as a (tensor, metadata) pair")
        video, metadata = item
        if video.ndim != 4:
            raise ValueError(f"Expected TCHW video, got {tuple(video.shape)}")
        indices = metadata.get("frames_indices")
        source_fps = float(metadata.get("fps", 0.0))
        if indices is None or source_fps <= 0:
            raise ValueError(f"Invalid video metadata: {metadata}")
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        if len(indices) != video.shape[0]:
            raise ValueError(
                f"Frame/metadata mismatch: {video.shape[0]} vs {len(indices)}"
            )
        frames = [
            overlay_timestamp(frame, float(frame_index) / source_fps)
            for frame, frame_index in zip(video, indices)
        ]
        overlaid_videos.append(torch.stack(frames))
    return overlaid_videos


class VideoOverlayTextSFTDataset(TextSFTDataset):
    """Keep each original media item as one continuous video."""


@dataclass
class VideoOverlayTextSFTCollator(TextSFTDataCollator):
    """Overlay true source-frame timestamps after Qwen's normal video sampling."""

    def _process_mm(self, messages: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
        from qwen_omni_utils import process_mm_info

        try:
            audios, images, videos = process_mm_info(
                messages,
                use_audio_in_video=self.use_audio_in_video,
                return_video_metadata=True,
            )
        except TypeError as exc:
            raise RuntimeError(
                "This experiment requires qwen_omni_utils with video metadata support"
            ) from exc

        overlaid_videos = overlay_sampled_videos(videos) if videos else None

        result: Dict[str, Any] = {}
        if audios:
            result["audio"] = audios
        if images:
            result["images"] = images
        if overlaid_videos:
            result["videos"] = overlaid_videos
        return result


__all__ = [
    "VideoOverlayTextSFTCollator",
    "VideoOverlayTextSFTDataset",
    "overlay_sampled_videos",
    "overlay_timestamp",
]
