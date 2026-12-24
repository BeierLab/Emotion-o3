"""Copy only SFT thinker tensors without loading or initializing a model."""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("target", type=Path)
args = parser.parse_args()
source, target = args.source, args.target
config = json.loads((source / "config.json").read_text())
thinker = config["thinker_config"]
thinker["architectures"] = ["Qwen2_5OmniThinkerForConditionalGeneration"]
weights = {}
for shard in sorted(source.glob("*.safetensors")):
    with safe_open(str(shard), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("thinker."):
                name = key[len("thinker.") :]
                assert name not in weights
                weights[name] = handle.get_tensor(key)
assert "model.embed_tokens.weight" in weights and "lm_head.weight" in weights
assert (
    weights["lm_head.weight"].shape[0]
    == thinker.get("text_config", thinker)["vocab_size"]
)
target.mkdir(parents=True, exist_ok=False)
save_file(weights, str(target / "model.safetensors"), metadata={"format": "pt"})
for path in source.iterdir():
    if path.is_file() and path.name in {
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.json",
        "chat_template.jinja",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "feature_extractor_config.json",
    }:
        shutil.copy2(path, target / path.name)
(target / "config.json").write_text(json.dumps(thinker, indent=2))
print("EXPORTED", len(weights), "thinker tensors", flush=True)
