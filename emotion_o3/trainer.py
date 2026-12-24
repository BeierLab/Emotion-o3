# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified for Emotion-o3: only the two-context GRPO path is included.
# Adapted from the Hugging Face GRPO trainer and OPPO by Zhiyuan Han et al.
# https://github.com/BeierLab/OPPO/tree/f25bac02bf1971b9a5e5a07d235ab3dada6506ab
# https://arxiv.org/abs/2606.25325
# Retains the sampler and clipped loss, modifies generation and reference
# handling for two contexts, and includes the Qwen rotary precision fix.
# See LICENSES/Apache-2.0.txt.
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sized

import torch
from accelerate.utils import set_seed
from torch.utils.data import Sampler
from transformers import (
    GenerationConfig,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
    Trainer,
    TrainingArguments,
)


@dataclass
class GRPOConfig(TrainingArguments):
    num_generations: int = 4
    num_iterations: int = 1
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 50
    max_completion_length: int = 320
    beta: float = 0.04
    epsilon: float = 0.2
    scale_rewards: bool = True


def _patch_qwen_omni_vision_rotary_dtype():
    """Fix the Qwen-Omni FA2 rotary dtype mismatch in transformers 4.52.0."""
    from flash_attn.layers.rotary import apply_rotary_emb
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniVisionFlashAttention2,
    )

    def _apply_rotary_pos_emb_flashatt(self, tensor, freqs):
        tensor_fp32 = tensor.float()
        cos = freqs.cos().type_as(tensor_fp32)
        sin = freqs.sin().type_as(tensor_fp32)
        return apply_rotary_emb(tensor_fp32, cos, sin).type_as(tensor)

    Qwen2_5OmniVisionFlashAttention2._apply_rotary_pos_emb_flashatt = (
        _apply_rotary_pos_emb_flashatt
    )


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility.
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        indexes = [
            indexes[i : i + self.batch_size]
            for i in range(0, len(indexes), self.batch_size)
        ]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


class VLMGRPOTrainer(Trainer):
    """Shared sampling, reference scoring and clipped loss for both contexts."""

    def __init__(
        self,
        model,
        args,
        train_dataset,
        callbacks,
        place_reference,
        full_omni_checkpoint=False,
    ):
        if args.num_iterations != 1 or not args.scale_rewards:
            raise ValueError(
                "This trainer implements single-update, group-standardized GRPO."
            )
        _patch_qwen_omni_vision_rotary_dtype()

        def load_thinker():
            opts = dict(
                torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
            )
            if full_omni_checkpoint:
                from transformers import (
                    Qwen2_5OmniConfig,
                    Qwen2_5OmniForConditionalGeneration,
                )

                config = Qwen2_5OmniConfig.from_pretrained(model)
                config.enable_audio_output = False
                return Qwen2_5OmniForConditionalGeneration.from_pretrained(
                    model, config=config, **opts
                ).thinker
            return Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model, **opts
            )

        policy = load_thinker()
        for name, param in policy.named_parameters():
            if any(
                x in name
                for x in ("visual", "audio_tower", "audio_projection", "talker")
            ):
                param.requires_grad_(False)
        if args.gradient_checkpointing:
            policy.config.use_cache = False
            policy.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs
            )
        reference = load_thinker().requires_grad_(False)
        processor = Qwen2_5OmniProcessor.from_pretrained(model)
        tokenizer = processor.tokenizer
        processor.pad_token_id = tokenizer.pad_token_id
        processor.eos_token_id = tokenizer.eos_token_id
        self.num_iterations = args.num_iterations
        self.num_generations = args.num_generations
        self.beta = args.beta
        self.epsilon_low = self.epsilon_high = args.epsilon
        self.generation_config = GenerationConfig(
            max_new_tokens=args.max_completion_length,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            renormalize_logits=True,
        )
        # Avoid generating media placeholders that have no corresponding input tensors.
        bad_tokens = []

        for token_attr in ["image_token", "video_token", "audio_token"]:
            token = getattr(tokenizer, token_attr, None)
            if token is not None:
                tid = tokenizer.convert_tokens_to_ids(token)
                if tid is not None and tid != tokenizer.pad_token_id:
                    bad_tokens.append([int(tid)])

        config = policy.config
        for cfg_attr in [
            "vision_start_token_id",
            "vision_end_token_id",
            "vision_token_id",
            "audio_start_token_id",
            "audio_end_token_id",
            "audio_token_id",
            "image_token_id",
            "audio_token_index",
            "image_token_index",
            "video_token_index",
        ]:
            if hasattr(config, cfg_attr):
                tid = getattr(config, cfg_attr)
                if tid is not None:
                    bad_tokens.append([int(tid)])

        if bad_tokens:
            self.generation_config.bad_words_ids = bad_tokens
        policy.warnings_issued["estimate_tokens"] = True
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        super().__init__(
            model=policy,
            args=args,
            data_collator=list,
            train_dataset=train_dataset,
            processing_class=processor,
            callbacks=callbacks,
        )
        set_seed(args.seed, device_specific=True)
        self.ref_model = place_reference(reference, self.accelerator)
        self.model_accepts_loss_kwargs = False

    def _get_per_token_logps(
        self, model, input_ids, attention_mask, **custom_multimodal_inputs
    ):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **custom_multimodal_inputs,
        ).logits  # (B, L, V)
        logits = logits[
            :, :-1, :
        ]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
        input_ids = input_ids[
            :, 1:
        ]  # (B, L-1), exclude the first input ID since we don't have logits for it
        # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(
                log_probs, dim=1, index=input_ids_row.unsqueeze(1)
            ).squeeze(1)
            per_token_logps.append(token_log_prob)
        return torch.stack(per_token_logps)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        multimodal_inputs = inputs["multimodal_inputs"]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        per_token_logps = self._get_per_token_logps(
            model, input_ids, attention_mask, **multimodal_inputs
        )
        per_token_logps = per_token_logps[:, prompt_ids.size(1) - 1 :]

        advantages = inputs["advantages"]
        mode = "eval" if self.control.should_evaluate else "train"
        old_per_token_logps = (
            inputs["old_per_token_logps"]
            if self.num_iterations > 1
            else per_token_logps.detach()
        )

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if self.beta > 0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
            mean_kl_for_threshold = (
                self.accelerator.gather_for_metrics(mean_kl.detach()).mean().item()
            )
            self._metrics[mode]["kl"].append(mean_kl_for_threshold)

            if self.state.global_step > (self.state.max_steps / 2):
                beta = self.beta * 0.25
            else:
                beta = self.beta * (
                    1 - 0.75 * self.state.global_step / (self.state.max_steps / 2)
                )

            per_token_loss = per_token_loss + beta * per_token_kl
            self._metrics[mode]["beta"].append(
                self.accelerator.gather_for_metrics(
                    torch.tensor(beta, device=per_token_logps.device)
                )
                .mean()
                .item()
            )

        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()

        is_clipped = (per_token_loss2 < per_token_loss1).float()
        clip_ratio = (is_clipped * completion_mask).sum() / completion_mask.sum()
        self._metrics[mode]["clip_ratio"].append(
            self.accelerator.gather_for_metrics(clip_ratio).mean().item()
        )
        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "eval" if self.control.should_evaluate else "train"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

    def _get_train_sampler(self, train_dataset: Optional[Sized] = None) -> Sampler:
        """Returns a sampler that ensures proper data sampling for GRPO training."""
        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )

        return RepeatRandomSampler(
            data_source=train_dataset
            if train_dataset is not None
            else self.train_dataset,
            mini_repeat_count=self.num_generations,
            batch_size=effective_batch_size // self.num_generations,
            repeat_count=self.num_iterations,
            seed=self.args.seed,
        )
