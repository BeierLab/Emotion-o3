from __future__ import annotations

import json
import re
from typing import Any

from . import primitives as grounded_eval
from .wheels import EmotionWheelMatcher

THINK_RE = re.compile(r"\A\s*<think>.*?</think>\s*\Z", re.I | re.S)
ANSWER_RE = re.compile(
    r"\A<think></think>\s*<answer>\[[^<>]*\]</answer>\s*\Z", re.I | re.S
)


def _labels(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [value]
    if isinstance(value, dict):
        value = value.get("ground_truth", value.get("openset", []))
    return [str(label) for label in value] if isinstance(value, list) else []


def score(
    think: str, answer: str, gt: Any, matcher: EmotionWheelMatcher, format_weight: float
):
    # The trainer also zeros both components when no observation is usable.
    if not grounded_eval.parse_evidence(think):
        return 0.0, 0.0, 0.0

    # A malformed wrapper can still contain a recoverable emotion list.
    answer_text = grounded_eval.extract_answer(answer)
    if answer_text is None:
        labels = re.search(r"\[[^<>\[\]]*\]", answer)
        answer_text = labels.group() if labels else re.sub(r"<[^>]+>", "", answer).strip()
    predicted = [
        item.strip() for item in answer_text.strip("[]").split(",") if item.strip()
    ]
    valid = bool(THINK_RE.fullmatch(think) and ANSWER_RE.fullmatch(answer) and predicted)
    scores = []
    for wheel in range(1, 6):
        metric = f"case3_wheel{wheel}_level1"
        target = set(matcher.map_labels(_labels(gt), metric))
        if not target:
            continue
        guess = set(matcher.map_labels(predicted, metric))
        precision = len(target & guess) / len(guess) if guess else 0.0
        recall = len(target & guess) / len(target)
        scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    answer_f1 = sum(scores) / len(scores) if scores else 0.0
    return answer_f1 + format_weight * valid, answer_f1, float(valid)
