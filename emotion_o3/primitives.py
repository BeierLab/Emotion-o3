from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
TIME = rf"({NUM})\s*s?\s*,\s*({NUM})\s*s?"
BBOX = rf"({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})"
VISUAL_PATTERN = re.compile(
    rf"\[([^\]]+)\]\(\[\s*{TIME}\s*\]\s*\(\s*{BBOX}\s*\)\s*at\s*({NUM})\s*s?\s*\)",
    re.IGNORECASE,
)
AUDIO_PATTERN = re.compile(rf"\[([^\]]+)\]\(\[\s*{TIME}\s*\]\s*\)", re.IGNORECASE)
ANSWER_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


USER_PROMPT_TEMPLATE = (
    "Analyze the emotional evidence in this video segment step by step."
)


@dataclass
class Evidence:
    text: str
    start: float
    end: float
    bbox: Optional[Tuple[float, float, float, float]] = None
    at_time: Optional[float] = None


def role(turn: Dict[str, Any]) -> str:
    value = turn.get("role", turn.get("from", ""))
    if value in ("human", "user"):
        return "user"
    if value in ("gpt", "assistant"):
        return "assistant"
    return value


def content(turn: Dict[str, Any]) -> str:
    value = turn.get("content", turn.get("value", ""))
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(value)


def first_value(item: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for key in keys:
        value = item.get(key)
        if value is None:
            continue
        if isinstance(value, list):
            if value:
                return value[0]
        else:
            return value
    return None


def get_user_prompt(item: Dict[str, Any]) -> str:
    if item.get("prompt"):
        return str(item["prompt"])
    turns = item.get("conversations", item.get("messages", []))
    for turn in turns:
        if role(turn) == "user":
            return (
                content(turn)
                .replace("<video>", "")
                .replace("<audio>", "")
                .replace("<image>", "")
                .strip()
            )
    return str(item.get("question", "")).strip()


def extract_answer(text: str) -> Optional[str]:
    match = ANSWER_PATTERN.search(text or "")
    return match.group(1).strip() if match else None


def parse_evidence(text: str) -> List[Evidence]:
    evidences: List[Evidence] = []
    visual_spans: List[Tuple[int, int]] = []
    for match in VISUAL_PATTERN.finditer(text or ""):
        start, end = float(match.group(2)), float(match.group(3))
        bbox = tuple(float(match.group(i)) for i in range(4, 8))
        evidences.append(
            Evidence(
                match.group(1).strip(),
                min(start, end),
                max(start, end),
                bbox,
                float(match.group(8)),
            )
        )
        visual_spans.append(match.span())

    for match in AUDIO_PATTERN.finditer(text or ""):
        if any(match.start() >= s and match.end() <= e for s, e in visual_spans):
            continue
        start, end = float(match.group(2)), float(match.group(3))
        evidences.append(
            Evidence(
                match.group(1).strip(),
                min(start, end),
                max(start, end),
                None,
                (start + end) / 2.0,
            )
        )
    return evidences


def evidence_from_dict(item: Dict[str, Any]) -> Evidence:
    text = str(item.get("text", item.get("label", "")))
    start = float(
        item.get(
            "time_start", item.get("start", item.get("time", item.get("mid_time", 0.0)))
        )
    )
    end = float(
        item.get(
            "time_end", item.get("end", item.get("time", item.get("mid_time", start)))
        )
    )
    mid = item.get("at_time", item.get("mid_time", item.get("time")))
    mid = float(mid) if mid is not None else (start + end) / 2
    bbox_value = item.get("bbox")
    bbox = None
    if isinstance(bbox_value, dict) and bbox_value:
        bbox = (
            float(bbox_value.get("x", bbox_value.get("left", 0.0))),
            float(bbox_value.get("y", bbox_value.get("top", 0.0))),
            float(
                bbox_value.get("width", bbox_value.get("w", bbox_value.get("x2", 0.0)))
            ),
            float(
                bbox_value.get("height", bbox_value.get("h", bbox_value.get("y2", 0.0)))
            ),
        )
    elif isinstance(bbox_value, (list, tuple)) and len(bbox_value) >= 4:
        bbox = tuple(float(x) for x in bbox_value[:4])
    return Evidence(text, min(start, end), max(start, end), bbox, mid)


class QwenEmbeddingMatcher:
    def __init__(
        self, model_name: str, device: str = "cpu", batch_size: int = 32
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.backend = "sentence_transformers"
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name, device=device)
        except ImportError:
            self.backend = "transformers"
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=False
            )
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=False)
            if device != "cpu":
                self.model = self.model.to(device)
            self.model.eval()

    def encode(self, texts: Sequence[str]):
        clean = [t if t else " " for t in texts]
        if self.backend == "sentence_transformers":
            return self.model.encode(
                clean,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        vectors = []
        for i in range(0, len(clean), self.batch_size):
            batch = clean[i : i + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                outputs = self.model(**inputs)
                attention_mask = inputs["attention_mask"]
                if bool((attention_mask[:, -1] == 1).all()):
                    emb = outputs.last_hidden_state[:, -1]
                else:
                    sequence_lengths = attention_mask.sum(dim=1) - 1
                    batch_indices = self.torch.arange(
                        outputs.last_hidden_state.size(0),
                        device=outputs.last_hidden_state.device,
                    )
                    emb = outputs.last_hidden_state[batch_indices, sequence_lengths]
                emb = self.torch.nn.functional.normalize(emb, p=2, dim=1)
            vectors.append(emb.cpu())
        return self.torch.cat(vectors, dim=0).numpy()

    def similarity_matrix(self, pred_texts: Sequence[str], gt_texts: Sequence[str]):
        import numpy as np

        if not pred_texts or not gt_texts:
            return np.zeros((len(pred_texts), len(gt_texts)), dtype=np.float32)
        pred = self.encode(pred_texts)
        gt = self.encode(gt_texts)
        return pred @ gt.T


def normalize_bbox(
    box: Tuple[float, float, float, float], fmt: str
) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if fmt == "xywh" or (fmt == "auto" and (x2 <= x1 or y2 <= y1)):
        x2 = x1 + max(0.0, x2)
        y2 = y1 + max(0.0, y2)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def bbox_to_unit_xyxy(
    box: Tuple[float, float, float, float],
    fmt: str,
    coordinate_space: str,
    media_size: Optional[Tuple[int, int]],
) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = normalize_bbox(box, fmt)
    space = coordinate_space
    if space == "auto":
        maximum = max(abs(value) for value in (x1, y1, x2, y2))
        space = (
            "normalized"
            if maximum <= 1.5
            else "percent"
            if maximum <= 100.5
            else "pixel"
        )
    if space == "normalized":
        return x1, y1, x2, y2
    if space == "percent":
        return x1 / 100.0, y1 / 100.0, x2 / 100.0, y2 / 100.0
    if media_size is None or media_size[0] <= 0 or media_size[1] <= 0:
        raise ValueError(
            "Pixel bbox evaluation requires a readable benchmark video size"
        )
    width, height = media_size
    return x1 / width, y1 / height, x2 / width, y2 / height


def bbox_iou(
    a: Evidence,
    b: Evidence,
    pred_format: str,
    gt_format: str,
    pred_space: str,
    gt_space: str,
    media_size: Optional[Tuple[int, int]],
) -> Optional[float]:
    if a.bbox is None or b.bbox is None:
        return None
    ax1, ay1, ax2, ay2 = bbox_to_unit_xyxy(a.bbox, pred_format, pred_space, media_size)
    bx1, by1, bx2, by2 = bbox_to_unit_xyxy(b.bbox, gt_format, gt_space, media_size)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def interval_iou(a: Evidence, b: Evidence, default_window: float = 0.25) -> float:
    a_start, a_end = a.start, a.end
    b_start, b_end = b.start, b.end
    if abs(a_end - a_start) < 1e-6:
        mid = a.at_time if a.at_time is not None else a_start
        a_start, a_end = mid - default_window, mid + default_window
    if abs(b_end - b_start) < 1e-6:
        mid = b.at_time if b.at_time is not None else b_start
        b_start, b_end = mid - default_window, mid + default_window
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def build_messages(
    item: Dict[str, Any],
    media_root: Optional[str],
    video_fps: Optional[float] = None,
    video_max_pixels: Optional[int] = None,
    video_max_frames: Optional[int] = None,
) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for key, typ in (("videos", "video"), ("audios", "audio"), ("images", "image")):
        value = first_value(item, (key, key[:-1], f"{key[:-1]}_path"))
        if value:
            path = str(value)
            if media_root and not os.path.isabs(path):
                path = os.path.join(media_root, path)
            media = {"type": typ, typ: path}
            if typ == "video":
                if video_fps and video_fps > 0:
                    media["fps"] = video_fps
                if video_max_pixels and video_max_pixels > 0:
                    media["max_pixels"] = video_max_pixels
                if video_max_frames and video_max_frames > 0:
                    media["nframes"] = video_max_frames
            parts.append(media)
    prompt_text = get_user_prompt(item) or USER_PROMPT_TEMPLATE
    parts.append({"type": "text", "text": prompt_text})
    return [{"role": "user", "content": parts}]
