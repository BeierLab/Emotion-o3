"""Aggregate the nine MER-UniBench tasks after official polarity conversion."""

import argparse
import json
from itertools import chain
from math import isfinite
from pathlib import Path

from .evaluate import load, mean
from .wheels import METRIC_NAMES, EmotionWheelMatcher, string_to_list

SENTIMENT = ("mosi", "mosei", "sims", "simsv2")
BASIC = ("mer23", "mer24", "meld", "iemocap")
FINE = ("ovmerdplus",)


def waf(rows):
    pairs = []
    for row in rows:
        gt = float(row["sentiment"])
        if not isfinite(gt):
            raise ValueError("Invalid reference polarity")
        if gt == 0:
            continue
        polarity = row["polarity"]
        if polarity not in ("positive", "negative", "neutral"):
            raise ValueError(f"Unknown converted polarity: {polarity}")
        pairs.append((gt > 0, polarity == "positive"))
    if not pairs:
        raise ValueError("No non-neutral reference")
    total = 0.0
    for c in (True, False):
        support = sum(x == c for x, _ in pairs)
        predicted = sum(y == c for _, y in pairs)
        tp = sum(x == y == c for x, y in pairs)
        if support:
            total += support * 2 * tp / (support + predicted)
    return total / len(pairs)


def hit(rows, wheels):
    scores = []
    for metric in METRIC_NAMES:
        hits = []
        for row in rows:
            target = set(wheels.map_labels(string_to_list(row["openset"]), metric))
            if not target:
                continue
            pred = set(wheels.map_labels(string_to_list(row["labels"]), metric))
            hits.append(target <= pred)
        if not hits:
            raise ValueError(f"No mapped reference for {metric}")
        scores.append(mean(hits))
    return mean(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--wheels", default=None)
    args = p.parse_args()
    wheels = EmotionWheelMatcher(args.wheels)
    scores = {}
    counts = {}
    for name in chain(SENTIMENT, BASIC, FINE):
        rows = load(args.folder / (name + ".jsonl"))
        counts[name] = len(rows)
        if name in SENTIMENT:
            value = waf(rows.values())
        elif name in BASIC:
            value = hit(rows.values(), wheels)
        else:
            value = wheels.calculate_affectgpt_score(
                {k: r["openset"] for k, r in rows.items()},
                {k: r["labels"] for k, r in rows.items()},
            )["f1"]
        if not isfinite(value):
            raise ValueError(f"No valid score for {name}")
        scores[name] = value
    print(
        json.dumps(
            dict(scores=scores, mean=mean(list(scores.values())), counts=counts),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
