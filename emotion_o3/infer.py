"""Greedy two-context EOI-CoT inference on local video / audio manifests."""

import argparse
import json
from pathlib import Path

from .evaluate import load
from .observations import _observations
from .primitives import build_messages


def predict(row, media_root, model, processor, subtitle=None):
    from qwen_omni_utils import process_mm_info

    from .generation import generate, make_inputs
    from .overlay import overlay_sampled_videos

    messages = build_messages(
        {"video": row["video"], "audio_path": row["audio_path"]}, str(media_root)
    )
    messages[0]["content"][0].update(
        fps=5, max_frames=48, max_pixels=16384, min_pixels=3136
    )
    audios, _, sampled = process_mm_info(
        messages, use_audio_in_video=False, return_video_metadata=True
    )
    videos = overlay_sampled_videos(sampled)
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError("Expected one video and one separate audio track")
    audio = (audios[0], 16000)
    first = make_inputs(processor, messages, videos=videos, audios=[audio])
    think = generate(model, processor, first, 320, "</think>")
    del first
    head, stop, _ = think.partition("</think>")
    if not stop:
        return dict(
            prediction=think.split("<answer>")[0] + "\n<answer>[]</answer>",
            error="incomplete_exploration",
        )
    think = head + stop
    parts, images, clips = _observations(think, videos[0], audio)
    result = dict(
        prediction=think + "\n<answer>[]</answer>", images=len(images), clips=len(clips)
    )
    if not images and not clips:
        return dict(result, error="empty_observations")
    if subtitle:
        parts.insert(
            0,
            dict(
                type="text",
                text="Subtitle: " + json.dumps(subtitle, ensure_ascii=False) + "\n\n",
            ),
        )
    second = make_inputs(
        processor,
        [{"role": "user", "content": parts}],
        images=images,
        audios=clips,
        suffix="<think></think>\n<answer>[",
    )
    answer = generate(model, processor, second, 64, "</answer>")
    labels, stop, _ = answer.partition("</answer>")
    if not stop:
        return dict(result, error="incomplete_answer")
    return dict(result, prediction=think + "\n<answer>[" + labels + stop)


def main():
    import torch
    from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Thinker-only GRPO weights")
    p.add_argument("--processor", required=True, help="Full Omni SFT processor")
    p.add_argument("--media-root", type=Path, required=True)
    p.add_argument("--manifest", default="data/meg/test.jsonl")
    p.add_argument("--out", type=Path, default=Path("outputs/predictions.jsonl"))
    p.add_argument(
        "--subtitles",
        type=Path,
        help="Optional JSON map of ID to transcript, second stage only",
    )
    p.add_argument("--attention", default="sdpa", choices=["sdpa", "flash_attention_2"])
    args = p.parse_args()
    manifest = load(args.manifest)
    subtitles = (
        json.loads(args.subtitles.read_text(encoding="utf8")) if args.subtitles else {}
    )
    for row in manifest.values():
        for key in ("video", "audio_path"):
            path = (args.media_root / row[key]).resolve()
            if not path.is_relative_to(args.media_root.resolve()) or not path.is_file():
                raise FileNotFoundError(path)
    done = load(args.out) if args.out.exists() and args.out.stat().st_size else {}
    if not done.keys() <= manifest.keys():
        p.error("Foreign IDs in output. Use a different path.")
    config = dict(
        model=args.model,
        processor=args.processor,
        manifest=str(args.manifest),
        subtitles=str(args.subtitles),
        attention=args.attention,
    )
    if any(rec.get("config") != config for rec in done.values()):
        p.error("Output belongs to another configuration.")
    if len(done) == len(manifest):
        return
    processor = AutoProcessor.from_pretrained(args.processor)
    model = (
        Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attention
        )
        .to("cuda")
        .eval()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf8") as fp:
        for idx, (sid, row) in enumerate(manifest.items(), 1):
            if sid in done:
                continue
            result = predict(row, args.media_root, model, processor, subtitles.get(sid))
            print(
                json.dumps(dict(id=sid, config=config, **result), ensure_ascii=False),
                file=fp,
                flush=True,
            )
            print(idx, len(manifest), sid, result.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main()
