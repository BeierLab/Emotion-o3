from __future__ import annotations

import json
import logging
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import (
    AutoProcessor,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from .overlay import VideoOverlayTextSFTCollator, VideoOverlayTextSFTDataset

logger = logging.getLogger(__name__)


class TextOmniModel(nn.Module):
    """Expose only the Qwen-Omni thinker forward while retaining a full checkpoint."""

    accepts_loss_kwargs = False

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = getattr(base_model, "config", None)

    def forward(self, **kwargs: Any) -> Any:
        return self.base_model.thinker(**kwargs)

    def get_input_embeddings(self) -> nn.Module:
        return self.base_model.thinker.get_input_embeddings()

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: Optional[dict] = None
    ) -> None:
        thinker = self.base_model.thinker
        if gradient_checkpointing_kwargs is None:
            thinker.gradient_checkpointing_enable()
        else:
            thinker.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )

    def enable_input_require_grads(self) -> None:
        thinker = self.base_model.thinker
        if hasattr(thinker, "enable_input_require_grads"):
            thinker.enable_input_require_grads()


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="Qwen/Qwen2.5-Omni-3B")
    trust_remote_code: bool = field(default=False)
    attn_implementation: Optional[str] = field(default="flash_attention_2")
    disable_talker: bool = field(default=True)


@dataclass
class DataArguments:
    data_path: str = field(default="data/meg/train.jsonl")
    media_root: Optional[str] = field(default=None)
    model_max_length: int = field(default=20480)
    skip_without_evidence: bool = field(default=True)
    use_audio_in_video: bool = field(default=False)
    video_fps: float = field(default=5.0)
    video_max_frames: int = field(default=48)
    video_max_pixels: int = field(default=128 * 128)


def load_model(
    model_args: ModelArguments, training_args: TrainingArguments
) -> nn.Module:
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

    dtype = torch.float32
    if training_args.bf16:
        dtype = torch.bfloat16
    elif training_args.fp16:
        dtype = torch.float16
    config = Qwen2_5OmniConfig.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
    )
    if model_args.disable_talker:
        config.enable_audio_output = False
    kwargs = {
        "config": config,
        "torch_dtype": dtype,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.attn_implementation:
        kwargs["attn_implementation"] = model_args.attn_implementation
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path, **kwargs
    )
    if model_args.disable_talker and hasattr(model, "disable_talker"):
        model.disable_talker()
    return model


def configure_full_text_sft(model: nn.Module) -> None:
    """Freeze perception/projector parameters and fully tune the thinker text LM."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    thinker = getattr(model, "thinker", None)
    if thinker is None:
        raise ValueError("Qwen-Omni thinker was not found")
    multimodal_core = getattr(thinker, "model", None)
    nested_text_decoder = getattr(multimodal_core, "model", None)
    if nested_text_decoder is not None:
        nested_text_decoder.requires_grad_(True)
    elif multimodal_core is not None and all(
        hasattr(multimodal_core, name) for name in ("embed_tokens", "layers", "norm")
    ):
        multimodal_core.embed_tokens.requires_grad_(True)
        multimodal_core.layers.requires_grad_(True)
        multimodal_core.norm.requires_grad_(True)
    else:
        raise ValueError("Could not locate the thinker text decoder")

    lm_head = getattr(thinker, "lm_head", None)
    if not isinstance(lm_head, nn.Module):
        raise ValueError("Could not locate thinker.lm_head")
    lm_head.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "Trainable text parameters: %d / %d (%.2f%%)",
        trainable,
        total,
        100.0 * trainable / total,
    )


def save_full_checkpoint(
    trainer: Trainer,
    wrapped_model: TextOmniModel,
    processor: Any,
    output_dir: str,
) -> None:
    if trainer.is_deepspeed_enabled:
        state_dict = trainer.accelerator.get_state_dict(trainer.deepspeed)
    else:
        state_dict = wrapped_model.state_dict()

    if trainer.is_world_process_zero():
        # Transformers 4.52 references DTensor in save_pretrained without
        # importing it when used with PyTorch 2.4. Define the missing module
        # global before exporting the gathered, ordinary tensor state dict.
        import transformers.modeling_utils as modeling_utils

        if not hasattr(modeling_utils, "DTensor"):
            from torch.distributed.tensor import DTensor

            modeling_utils.DTensor = DTensor
        normalized = {
            (key[7:] if key.startswith("module.") else key): value.detach().cpu()
            for key, value in state_dict.items()
        }
        base_state = {
            key[len("base_model.") :]: value
            for key, value in normalized.items()
            if key.startswith("base_model.")
        }
        if not base_state:
            raise RuntimeError("Gathered state dict has no base_model parameters")
        wrapped_model.base_model.save_pretrained(
            output_dir,
            state_dict=base_state,
            safe_serialization=trainer.args.save_safetensors,
            max_shard_size="5GB",
        )
        processor.save_pretrained(output_dir)
    trainer.accelerator.wait_for_everyone()


def train() -> None:
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    set_seed(training_args.seed)
    training_args.remove_unused_columns = False

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = load_model(model_args, training_args)
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False
    configure_full_text_sft(base_model)
    if training_args.gradient_checkpointing and hasattr(
        base_model.thinker, "enable_input_require_grads"
    ):
        base_model.thinker.enable_input_require_grads()

    dataset = VideoOverlayTextSFTDataset(
        data_path=data_args.data_path,
        media_root=data_args.media_root,
        skip_without_evidence=data_args.skip_without_evidence,
        use_audio_in_video=data_args.use_audio_in_video,
        video_fps=data_args.video_fps,
        video_max_frames=data_args.video_max_frames,
        video_max_pixels=data_args.video_max_pixels,
    )
    collator = VideoOverlayTextSFTCollator(
        processor=processor,
        max_length=data_args.model_max_length,
        use_audio_in_video=data_args.use_audio_in_video,
    )
    wrapped_model = TextOmniModel(base_model)
    trainer = Trainer(
        model=wrapped_model,
        args=training_args,
        processing_class=processor,
        data_collator=collator,
        train_dataset=dataset,
    )

    last_checkpoint = None
    if (
        os.path.isdir(training_args.output_dir)
        and not training_args.overwrite_output_dir
    ):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_state()
    save_full_checkpoint(trainer, wrapped_model, processor, training_args.output_dir)

    if trainer.is_world_process_zero():
        metadata = {
            "base_model": model_args.model_name_or_path,
            "data_path": data_args.data_path,
            "format": "continuous_video_overlay",
            "coordinate_representation": "time_seconds_and_xywh_percentage_text",
            "special_grounding_tokens": False,
            "grounding_regression_heads": False,
            "finetuning_type": "full_thinker_language_model",
            "vision_audio_and_projectors_frozen": True,
            "assistant_only_loss": True,
            "video_fps": data_args.video_fps,
            "video_max_frames": data_args.video_max_frames,
            "video_max_pixels": data_args.video_max_pixels,
            "timestamp_cue": "source time rendered on each sampled frame",
        }
        path = pathlib.Path(training_args.output_dir) / "sft_recipe.json"
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    train()
