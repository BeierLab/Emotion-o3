"""Check the release split, paths and evidence counts without loading a model."""

import argparse
from collections import Counter
from pathlib import Path

from .evaluate import load
from .primitives import parse_evidence
from .wheels import EmotionWheelMatcher

EXPECTED = {"train": (2986, 6958, 5209), "test": (309, 858, 396), "grpo": (27792, 0, 0)}


def check(root, media=None):
    seen = set()
    for split, expected in EXPECTED.items():
        rows = load(root / (split + ".jsonl"))
        if seen.intersection(rows):
            raise ValueError(f"Overlap in {split}")
        seen.update(rows)
        counts = Counter()
        for sid, row in rows.items():
            for key in ("video", "audio_path"):
                path = Path(row[key])
                if path.stem != sid or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Bad media reference: {path}")
                if media and not (media / path).is_file():
                    raise FileNotFoundError(media / path)
            if split == "train":
                response = row["conversations"][-1]["value"]
                if len(parse_evidence(response)) != len(row["evidence"]):
                    raise ValueError(f"Evidence count mismatch: {sid}")
            elif not isinstance(row["openset"], list) or not row["openset"]:
                raise ValueError(f"Missing open labels: {sid}")
            for e in row.get("evidence", []):
                counts[e["modality"]] += 1
                if e["start"] > e["end"] or (e["modality"] == "visual") != (
                    e["bbox"] is not None
                ):
                    raise ValueError(f"Inconsistent primitive: {sid}")
        observed = len(rows), counts["visual"], counts["audio"]
        print(split, observed)
        if observed != expected:
            raise ValueError(f"Expected {expected}, got {observed}")
    EmotionWheelMatcher()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/meg"))
    p.add_argument("--media-root", type=Path)
    args = p.parse_args()
    check(args.root, args.media_root)
