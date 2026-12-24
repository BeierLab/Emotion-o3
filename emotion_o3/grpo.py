"""Two independent multimodal contexts, optimized with a shared GRPO advantage."""

from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import os
import time
from pathlib import Path

import torch
from accelerate.utils import gather_object
from qwen_omni_utils import process_mm_info
from torch.utils.data import Dataset
from transformers import StoppingCriteriaList, TrainerCallback
from trl.models import unwrap_model_for_generation

from . import observations, primitives
from .generation import StopAtCompleteMarker, make_inputs
from .overlay import overlay_sampled_videos
from .reward import score
from .trainer import GRPOConfig, VLMGRPOTrainer
from .wheels import EmotionWheelMatcher

ANSWER_PREFIX = "<think></think>\n<answer>["


def trim_generated(ids, tokenizer, marker):
    eos = tokenizer.eos_token_id
    values = ids[0].tolist()
    if eos in values:
        values = values[: values.index(eos) + 1]
    for end in range(max(1, len(values) - 24), len(values) + 1):
        if marker in tokenizer.decode(values[:end], skip_special_tokens=True):
            values = values[:end]
            break
    assert values, "Rollout returned no generated token"
    return torch.tensor([values], dtype=torch.long, device=ids.device)


class Records(Dataset):
    def __init__(self, path):
        self.rows = [
            json.loads(line) for line in Path(path).read_text().splitlines() if line
        ]
        assert len({r["id"] for r in self.rows}) == len(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return dict(row, prompt=[{"role": "user", "content": row["problem"]}])


class StepTimer(TrainerCallback):
    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        faulthandler.cancel_dump_traceback_later()
        if state.is_world_process_zero:
            print(
                f"OPTIMIZER_STEP {state.global_step} seconds={time.monotonic() - self.started:.2f}",
                flush=True,
            )


class CropTrainer(VLMGRPOTrainer):
    def __init__(self, *args, stage1_limit=320, stage2_limit=64, **kwargs):
        import deepspeed

        def place_frozen_reference(model, accelerator):
            if os.environ.get("CROP_REFERENCE_CPU_OFFLOAD") == "1":
                from accelerate import cpu_offload

                model.requires_grad_(False)
                reference = cpu_offload(
                    model.to("cpu"), execution_device=accelerator.device
                )
                print(
                    f"REFERENCE_CPU_OFFLOAD execution_device={accelerator.device}",
                    flush=True,
                )
                return reference.eval()
            with deepspeed.zero.GatheredParameters(list(model.parameters())):
                reference = copy.deepcopy(model)
            reference.requires_grad_(False)
            return reference.to(accelerator.device).eval()

        super().__init__(*args, place_reference=place_frozen_reference, **kwargs)
        self.stage1_limit, self.stage2_limit = stage1_limit, stage2_limit
        assert self.num_iterations == 1 and self.args.scale_rewards
        assert self.accelerator.num_processes in {2, 4}
        self.matcher = EmotionWheelMatcher(os.getenv("EMOTION_WHEEL_ROOT"))
        self.rollout_file = (
            Path(self.args.output_dir)
            / f"rollouts_rank{self.accelerator.process_index}.jsonl"
        )

    def _prepare_inputs(self, inputs):
        if isinstance(inputs, dict) and inputs.get("crop_prepared"):
            return inputs
        return self._generate_and_score_completions(inputs)

    def generate_stage(self, model, batch, marker, limit):
        prompt_length = batch["input_ids"].shape[1]
        stop = StopAtCompleteMarker(
            self.processing_class.tokenizer, prompt_length, marker
        )
        with torch.no_grad():
            result = model.generate(
                **batch,
                generation_config=self.generation_config,
                max_new_tokens=limit,
                use_cache=True,
                synced_gpus=True,
                stopping_criteria=StoppingCriteriaList([stop]),
            )
        completion = trim_generated(
            result[:, prompt_length:], self.processing_class.tokenizer, marker
        )
        print(
            f"GENERATED rank={self.accelerator.process_index} marker={marker} tokens={completion.numel()}",
            flush=True,
        )
        mask = torch.ones_like(completion)
        multimodal = {
            k: v for k, v in batch.items() if k not in {"input_ids", "attention_mask"}
        }
        segment = dict(
            crop_prepared=True,
            prompt_ids=batch["input_ids"],
            prompt_mask=batch["attention_mask"],
            completion_ids=completion,
            completion_mask=mask,
            multimodal_inputs=multimodal,
            old_per_token_logps=None,
        )
        ids = torch.cat([segment["prompt_ids"], completion], dim=1)
        attention = torch.cat([segment["prompt_mask"], mask], dim=1)
        with torch.no_grad():
            segment["ref_per_token_logps"] = self._get_per_token_logps(
                self.ref_model, ids, attention, **multimodal
            )[:, prompt_length - 1 :].detach()
        print(
            f"REFERENCE_SCORED rank={self.accelerator.process_index} marker={marker}",
            flush=True,
        )
        return segment, self.processing_class.tokenizer.decode(
            completion[0], skip_special_tokens=True
        )

    def _generate_and_score_completions(self, inputs):
        from transformers import Trainer

        rows, segments, outcomes, scores = [], [], [], []
        cached_id, cached_media = None, None
        was_training = self.model.training
        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as model:
            model.eval()
            for item in inputs:
                if cached_id != item["id"]:
                    messages = primitives.build_messages(
                        item,
                        os.environ.get("MEDIA_ROOT"),
                        video_fps=5,
                        video_max_pixels=16384,
                        video_max_frames=48,
                    )
                    for message in messages:
                        for part in message["content"]:
                            if part["type"] == "video":
                                part.pop("nframes", None)
                                part.update(
                                    fps=5,
                                    max_frames=48,
                                    max_pixels=16384,
                                    min_pixels=3136,
                                )
                    audios, _, sampled = process_mm_info(
                        messages, use_audio_in_video=False, return_video_metadata=True
                    )
                    videos = overlay_sampled_videos(sampled)
                    assert len(videos) == len(audios) == 1
                    metadata = sampled[0][1]
                    timestamps = [
                        float(i) / float(metadata["fps"])
                        for i in metadata["frames_indices"]
                    ]
                    assert len(timestamps) == len(videos[0])
                    cached_id, cached_media = (
                        item["id"],
                        (messages, videos, (audios[0], 16000), timestamps),
                    )
                messages, videos, audio, timestamps = cached_media
                first = Trainer._prepare_inputs(
                    self,
                    make_inputs(
                        self.processing_class, messages, videos=videos, audios=[audio]
                    ),
                )
                stage1, think = self.generate_stage(
                    model, first, "</think>", self.stage1_limit
                )
                parts, images, clips = observations._observations(
                    think, videos[0], audio
                )
                usable = bool(images or clips)
                second = Trainer._prepare_inputs(
                    self,
                    make_inputs(
                        self.processing_class,
                        [{"role": "user", "content": parts}],
                        images=images,
                        audios=clips,
                        suffix=ANSWER_PREFIX,
                    ),
                )
                stage2, continuation = self.generate_stage(
                    model, second, "</answer>", self.stage2_limit
                )
                answer = ANSWER_PREFIX + continuation
                total, f1, fmt = score(
                    think, answer, item["openset"], self.matcher, 0.1
                )
                if not usable:
                    total = f1 = fmt = 0.0
                rows.append(item["id"])
                scores.append(total)
                segments.extend((stage1, stage2))
                outcomes.append(
                    dict(
                        id=item["id"],
                        step=self.state.global_step,
                        think=think,
                        answer=answer,
                        reward=total,
                        answer_f1=f1,
                        format_score=fmt,
                        visual_crops=len(images),
                        audio_crops=len(clips),
                        observation_mode="crop",
                    )
                )
                del first, second
            if was_training:
                model.train()
        all_ids = gather_object(rows)
        rewards = self.accelerator.gather(
            torch.tensor(scores, device=self.accelerator.device)
        )
        assert len(all_ids) == len(rewards) and len(all_ids) % self.num_generations == 0
        for offset in range(0, len(all_ids), self.num_generations):
            assert len(set(all_ids[offset : offset + self.num_generations])) == 1, (
                all_ids
            )
        groups = rewards.view(-1, self.num_generations)
        std, mean = torch.std_mean(groups, dim=1, unbiased=False, keepdim=True)
        # Constant-reward groups provide no relative preference.
        safe_std = torch.where(std > 0, std, torch.ones_like(std))
        advantages = ((groups - mean) / safe_std).flatten()
        local = advantages[
            self.accelerator.process_index * len(rows) : (
                self.accelerator.process_index + 1
            )
            * len(rows)
        ]
        for index, segment in enumerate(segments):
            segment["advantages"] = local[index // 2 : index // 2 + 1]
        # Preserve the original token-mean reduction across both contexts.
        total_tokens = sum(s["completion_mask"].sum().item() for s in segments)
        for segment in segments:
            segment["crop_loss_weight"] = (
                segment["completion_mask"].sum().item() / total_tokens
            )
        for key in (
            "reward",
            "answer_f1",
            "format_score",
            "visual_crops",
            "audio_crops",
        ):
            values = torch.tensor(
                [o[key] for o in outcomes],
                device=self.accelerator.device,
                dtype=torch.float32,
            )
            self._metrics["train"][f"crop/{key}"].append(
                self.accelerator.gather(values).mean().item()
            )
        self._metrics["train"]["crop/group_reward_std"].append(
            std.mean().item()
        )
        with self.rollout_file.open("a") as handle:
            for outcome in outcomes:
                handle.write(json.dumps(outcome, ensure_ascii=False) + "\n")
        print(
            f"ROLLOUT_BATCH rank={self.accelerator.process_index} ids={rows} rewards={scores} tokens={total_tokens}",
            flush=True,
        )
        return dict(crop_prepared=True, segments=segments)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        assert not return_outputs
        loss = None
        for segment in inputs["segments"]:
            term = super().compute_loss(
                model, segment, num_items_in_batch=num_items_in_batch
            )
            term = term * segment["crop_loss_weight"]
            loss = term if loss is None else loss + term
        return loss


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deepspeed", required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume")
    parser.add_argument("--save-only-model", action="store_true")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--full-omni-checkpoint", action="store_true")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Resource smoke test only; do not export weights",
    )
    opts = parser.parse_args()
    data = Records(opts.data)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size in {2, 4}
    micro_batch = 4 // world_size
    args = GRPOConfig(
        output_dir=opts.output,
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=4,
        num_generations=4,
        num_iterations=1,
        learning_rate=2e-6,
        lr_scheduler_type="linear",
        warmup_ratio=0.0,
        weight_decay=0.0,
        beta=0.04,
        epsilon=0.2,
        scale_rewards=True,
        temperature=0.9,
        top_p=1.0,
        max_completion_length=320,
        num_train_epochs=1,
        max_steps=opts.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=opts.deepspeed,
        logging_steps=1,
        save_steps=opts.save_steps,
        save_total_limit=2,
        save_only_model=opts.save_only_model,
        report_to=["tensorboard"],
        dataloader_num_workers=0,
        seed=42,
        data_seed=42,
        max_grad_norm=1.0,
        run_name=f"eoi-crop-dp{world_size}",
    )
    args.remove_unused_columns = False
    if opts.no_save:
        args.save_strategy = "no"
    Path(opts.output).mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (Path(opts.output) / "recipe.json").write_text(
            json.dumps(
                dict(
                    source="emotion_o3.trainer.VLMGRPOTrainer",
                    data_count=len(data),
                    model_source=opts.model,
                    full_omni_checkpoint=opts.full_omni_checkpoint,
                    reference_cpu_offload=os.environ.get("CROP_REFERENCE_CPU_OFFLOAD")
                    == "1",
                    no_checkpoint_save=opts.no_save,
                    independent_videos_per_update=4,
                    rollouts_per_update=16,
                    stage1_max_new_tokens=320,
                    stage2_max_new_tokens=64,
                    stage2_context="crops, cue text, empty think; no original media or reasoning",
                    observation_mode="crop",
                    save_only_model=opts.save_only_model,
                    save_steps=opts.save_steps,
                    reward="usable observation required; wheel F1 plus format bonus 0.1",
                    scale_rewards=True,
                    learning_rate=2e-6,
                    scheduler="linear",
                    kl="original trainer beta schedule 0.04 to 0.01",
                    loss="original trainer token mean, both stages",
                    optimizer_cpu_offload=(
                        json.loads(Path(opts.deepspeed).read_text())
                        .get("zero_optimization", {})
                        .get("offload_optimizer", {})
                        .get("device")
                        == "cpu"
                    ),
                    parameter_cpu_offload=False,
                    deepspeed_stage=2,
                    reference_placement="frozen GPU replica; avoids conditional ZeRO-3 hooks",
                ),
                indent=2,
            )
        )
    trainer = CropTrainer(
        model=opts.model,
        args=args,
        full_omni_checkpoint=opts.full_omni_checkpoint,
        train_dataset=data,
        callbacks=[StepTimer()],
    )
    trainer.train(resume_from_checkpoint=opts.resume)
    if opts.no_save:
        if trainer.is_world_process_zero():
            (Path(opts.output) / "smoke_result.json").write_text(
                json.dumps(
                    dict(
                        global_step=trainer.state.global_step,
                        max_steps=trainer.state.max_steps,
                        log_history=trainer.state.log_history,
                        weights_saved=False,
                    ),
                    indent=2,
                )
            )
        return
    trainer.save_model(opts.output)
    trainer.processing_class.save_pretrained(opts.output)


if __name__ == "__main__":
    main()
