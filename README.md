# Emotion-o3: Thinking with Emotion Primitives for Multimodal Emotion Reasoning

<p align="center">
  <a href="https://beierlab.github.io/Emotion-o3/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?style=plastic&amp;logo=githubpages&amp;logoColor=white" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/Models-HuggingFace-ffd21e?style=plastic&amp;logo=huggingface" alt="Models on Hugging Face (coming soon)" title="Models coming soon">
  <a href="https://beierlab.github.io/Emotion-o3/assets/Emotion-o3.pdf"><img src="https://img.shields.io/badge/Paper-PDF-e53935?style=plastic&amp;logo=arxiv&amp;logoColor=white" alt="Paper PDF"></a>
</p>

Official implementation of **Emotion-o3** for multimodal emotion reasoning. Emotion-o3 uses **Exploration–Observation–Inference (EOI-CoT)** to locate emotion cues, revisit the corresponding video crops and audio segments, and jointly interpret them to predict emotions.

[![Emotion primitives, EOI-CoT and benchmark results](assets/overview.png)](https://beierlab.github.io/Emotion-o3/#example "Watch the demo")

## Installation

Use Linux, Python 3.10 or 3.11, CUDA 12.1, a BF16-capable NVIDIA GPU, FFmpeg and DejaVu Sans Bold.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Data

[MEG-Bench](https://beierlab.github.io/Emotion-o3/#benchmark) provides expert-verified emotion primitives with temporal intervals and visual bounding boxes.

| File | Samples | Source | Use |
| --- | ---: | --- | --- |
| [`train.jsonl`](data/meg/train.jsonl) | 2,986 | MER-Caption+ | MEG-Bench training (SFT) |
| [`test.jsonl`](data/meg/test.jsonl) | 309 | OV-MERD+ | MEG-Bench evaluation |

Place the original media under `$MEDIA_ROOT/{mercaption,ovmerdplus}/{video,audio}/`.

```bash
export MEDIA_ROOT=/path/to/media
python -m emotion_o3.validate --media-root "$MEDIA_ROOT"
```

## Supervised Fine-Tuning

```bash
MODEL=Qwen/Qwen2.5-Omni-3B CUDA_VISIBLE_DEVICES=0 bash scripts/sft.sh
python -m emotion_o3.export_thinker outputs/sft outputs/thinker
```

## Reinforcement Learning

```bash
MODEL=outputs/thinker CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/grpo.sh
```

## MEG-Bench Inference

```bash
CUDA_VISIBLE_DEVICES=0 python -m emotion_o3.infer \
  --model outputs/grpo --processor outputs/sft \
  --media-root "$MEDIA_ROOT" --manifest data/meg/test.jsonl \
  --out outputs/predictions.jsonl
```

## MEG-Bench Evaluation

```bash
python -m emotion_o3.evaluate outputs/predictions.jsonl --device cuda --out outputs/meg.json
```

## License

Original code is released under the [MIT License](LICENSE). Third-party code, models and datasets retain their respective licenses.
