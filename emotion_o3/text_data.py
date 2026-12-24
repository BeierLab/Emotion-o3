import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


def load_json_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        records = (
            [json.loads(line) for line in handle if line.strip()]
            if str(path).endswith(".jsonl")
            else json.load(handle)
        )
    if not isinstance(records, list):
        raise ValueError(
            f"Expected a JSON list in {path}, got {type(records).__name__}"
        )
    return records


def _first_path(item: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = item.get(key)
        if isinstance(value, list) and value:
            return str(value[0])
        if isinstance(value, str) and value:
            return value
    return None


def _resolve_path(path: Optional[str], root: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return path if os.path.isabs(path) or not root else os.path.join(root, path)


def _role(turn: Dict[str, Any]) -> str:
    role = turn.get("role", turn.get("from", ""))
    return {"human": "user", "gpt": "assistant"}.get(role, role)


def _content(turn: Dict[str, Any]) -> str:
    return str(turn.get("content", turn.get("value", "")))


class TextSFTDataset(Dataset):
    """Build chat records eagerly while leaving all media decoding lazy."""

    def __init__(
        self,
        data_path: str,
        media_root: Optional[str] = None,
        skip_without_evidence: bool = True,
        use_audio_in_video: bool = True,
        video_fps: float = 5.0,
        video_max_frames: int = 48,
        video_max_pixels: int = 128 * 128,
    ) -> None:
        self.media_root = media_root
        self.skip_without_evidence = skip_without_evidence
        self.use_audio_in_video = use_audio_in_video
        self.video_fps = video_fps
        self.video_max_frames = video_max_frames
        self.video_max_pixels = video_max_pixels
        self.records = self._build_records(load_json_records(data_path))
        if not self.records:
            raise ValueError(f"No usable text-SFT samples found in {data_path}")

    def _build_records(self, source: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        skipped = 0
        for item in source:
            turns = item.get("conversations", item.get("messages", []))
            response = next(
                (
                    _content(turn)
                    for turn in reversed(turns)
                    if _role(turn) == "assistant"
                ),
                "",
            )
            if not response:
                skipped += 1
                continue
            if self.skip_without_evidence and not (
                "<vis_evi>" in response or "<aud_evi>" in response
            ):
                skipped += 1
                continue
            if "<time>" in response or "<bbox>" in response:
                raise ValueError(
                    f"Special grounding slot found in pure-text sample {item.get('id')}"
                )

            video_path = _resolve_path(
                _first_path(item, ("videos", "video", "video_path")), self.media_root
            )
            audio_path = _resolve_path(
                _first_path(item, ("audios", "audio", "audio_path")), self.media_root
            )
            image_path = _resolve_path(
                _first_path(item, ("images", "image", "image_path")), self.media_root
            )

            user_turn = next(
                (_content(turn) for turn in turns if _role(turn) == "user"),
                "Analyze the emotional evidence in this video segment step by step.",
            )
            user_turn = user_turn.replace("<video>", "").replace("<audio>", "").strip()
            user_content: List[Dict[str, Any]] = []
            if video_path:
                user_content.append(
                    {
                        "type": "video",
                        "video": video_path,
                        "fps": self.video_fps,
                        "max_frames": self.video_max_frames,
                        "min_pixels": 16 * 16,
                        "max_pixels": self.video_max_pixels,
                    }
                )
            if audio_path and not (video_path and self.use_audio_in_video):
                user_content.append({"type": "audio", "audio": audio_path})
            if image_path:
                user_content.append({"type": "image", "image": image_path})
            user_content.append({"type": "text", "text": user_turn})

            system_prompt = str(item.get("system", "")).strip()
            prompt_messages: List[Dict[str, Any]] = []
            if system_prompt:
                prompt_messages.append(
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": system_prompt}],
                    }
                )
            prompt_messages.append({"role": "user", "content": user_content})
            records.append(
                {
                    "messages": prompt_messages
                    + [{"role": "assistant", "content": response}],
                    "prompt_messages": prompt_messages,
                    "response": response,
                    "sample_id": item.get(
                        "id",
                        item.get(
                            "sample_id",
                            os.path.splitext(os.path.basename(video_path or ""))[0],
                        ),
                    ),
                }
            )
        print(f"[TextSFTDataset] loaded={len(records)} skipped={skipped}")
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]


@dataclass
class TextSFTDataCollator:
    processor: Any
    max_length: int = 20480
    use_audio_in_video: bool = True

    def __post_init__(self) -> None:
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

    def _apply_template(
        self, messages: List[Dict[str, Any]], add_generation_prompt: bool = False
    ) -> str:
        rendered = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return (
            "".join(str(item) for item in rendered)
            if isinstance(rendered, list)
            else str(rendered)
        )

    def _process_mm(self, messages: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
        try:
            from qwen_omni_utils import process_mm_info
        except ImportError:
            return {}
        try:
            audios, images, videos = process_mm_info(
                messages, use_audio_in_video=self.use_audio_in_video
            )
        except TypeError:
            audios, images, videos = process_mm_info(messages)
        result: Dict[str, Any] = {}
        if audios:
            result["audio"] = audios
        if images:
            result["images"] = images
        if videos:
            result["videos"] = videos
        return result

    @staticmethod
    def _find_last_subsequence(
        sequence: List[int], subsequence: List[int]
    ) -> Optional[int]:
        for start in range(len(sequence) - len(subsequence), -1, -1):
            if sequence[start : start + len(subsequence)] == subsequence:
                return start
        return None

    def _find_response_start(
        self, input_ids: List[int], instance: Dict[str, Any]
    ) -> Optional[int]:
        generation_prompt = self._apply_template(
            instance["prompt_messages"], add_generation_prompt=True
        )
        marker_start = generation_prompt.rfind("<|im_start|>")
        assistant_header = (
            generation_prompt[marker_start:] if marker_start >= 0 else generation_prompt
        )
        header_ids = self.tokenizer(
            assistant_header, add_special_tokens=False
        ).input_ids
        header_start = self._find_last_subsequence(input_ids, header_ids)
        if header_start is not None:
            return header_start + len(header_ids)

        response_ids = self.tokenizer(
            instance["response"], add_special_tokens=False
        ).input_ids
        for probe_len in range(min(64, len(response_ids)), 3, -1):
            response_start = self._find_last_subsequence(
                input_ids, response_ids[:probe_len]
            )
            if response_start is not None:
                return response_start
        return None

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        messages = [instance["messages"] for instance in instances]
        kwargs = self._process_mm(messages)
        kwargs.update(
            {
                "text": [self._apply_template(item) for item in messages],
                "return_tensors": "pt",
                "padding": True,
                "truncation": True,
                "max_length": self.max_length,
            }
        )
        if "audio" in kwargs or "videos" in kwargs:
            kwargs["use_audio_in_video"] = self.use_audio_in_video
        batch = self.processor(**kwargs)
        input_ids = batch["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        for row, instance in enumerate(instances):
            answer_start = self._find_response_start(input_ids[row].tolist(), instance)
            if answer_start is None:
                raise ValueError(
                    f"Could not locate assistant response for sample {instance.get('sample_id')}"
                )
            valid_end = int(batch["attention_mask"][row].sum().item())
            labels[row, answer_start:valid_end] = input_ids[row, answer_start:valid_end]
            if not bool((labels[row] != IGNORE_INDEX).any()):
                raise ValueError(
                    f"Empty assistant loss mask for {instance.get('sample_id')}"
                )

        batch["labels"] = labels
        return batch
