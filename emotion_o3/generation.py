from __future__ import annotations

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList


class StopAtCompleteMarker(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, marker):
        self.tokenizer, self.prompt_length, self.marker = (
            tokenizer,
            prompt_length,
            marker,
        )

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[0, self.prompt_length :]
        return self.marker in self.tokenizer.decode(
            generated[-24:], skip_special_tokens=False
        )


def make_inputs(
    processor, messages, *, videos=None, images=None, audios=None, suffix=""
):
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if isinstance(text, list):
        assert len(text) == 1
        text = text[0]
    kwargs = dict(text=text + suffix, return_tensors="pt")
    if videos:
        kwargs["videos"] = videos
    if images:
        kwargs["images"] = images
    if audios:
        kwargs["audio"] = [np.asarray(clip[0], dtype=np.float32) for clip in audios]
    if audios or videos:
        kwargs["use_audio_in_video"] = False
    batch = dict(processor(**kwargs))
    if "input_features" in batch and "feature_attention_mask" in batch:
        length = batch["input_features"].shape[-1]
        mask = batch["feature_attention_mask"]
        batch["feature_attention_mask"] = (
            mask[..., :length]
            if mask.shape[-1] >= length
            else torch.nn.functional.pad(mask, (0, length - mask.shape[-1]))
        )
    return batch


def generate(model, processor, batch, limit, marker):
    batch = {
        key: value.to(model.device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    length = batch["input_ids"].shape[-1]
    stop = StopAtCompleteMarker(processor.tokenizer, length, marker)
    with torch.inference_mode():
        result = model.generate(
            **batch,
            do_sample=False,
            use_cache=True,
            max_new_tokens=limit,
            stopping_criteria=StoppingCriteriaList([stop]),
        )
    return processor.tokenizer.decode(result[0, length:], skip_special_tokens=True)
