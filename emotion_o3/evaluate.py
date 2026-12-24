"""MEG-Bench: score one JSONL response per clip. Report fractions, not percentages."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import primitives as ev
from .matching import semantic_hungarian
from .wheels import METRIC_NAMES, EmotionWheelMatcher, string_to_list


def load(path):
    result = {}
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row.get("id") or row.get("sample_id") or row.get("name")
            if not sid or sid in result:
                raise ValueError(f"Missing or duplicate ID: {sid} in {path}")
            result[sid] = row
    if not result:
        raise ValueError(f"Empty file: {path}")
    return result


def mean(values):
    return sum(values) / len(values) if values else None


def answer_recall(wheels, answer, labels):
    values = []
    for metric in METRIC_NAMES:
        gt = set(wheels.map_labels(string_to_list(labels), metric))
        if gt:
            pred = set(wheels.map_labels(string_to_list(answer), metric))
            values.append(len(gt & pred) / len(gt))
    return mean(values) or 0.0


def parse(row):
    text = row.get("prediction", row.get("raw_response"))
    if not isinstance(text, str):
        raise ValueError(
            "Expected a prediction string; use an empty string for failed predictions."
        )
    end = re.search(r"</answer>", text, re.I)
    if end:
        text = text[: end.end()]
    if "predicted_evidence" in row:
        raw = []
        for rec in row["predicted_evidence"]:
            e = ev.evidence_from_dict(rec)
            e.modality = rec.get("modality", "visual" if e.bbox else "audio")
            raw.append(e)
    else:
        raw = ev.parse_evidence(text)
        # Retain explicit modality even when a visual tag only contains a time.
        unboxed = [
            m.group(1)
            for m in re.finditer(r"<vis_evi>(.*?)</vis_evi>", text, re.I | re.S)
        ]
        for e in raw:
            if not e.bbox:
                for i, block in enumerate(unboxed):
                    if e in ev.parse_evidence(block):
                        e.modality = "visual"
                        unboxed.pop(i)
                        break
    valid = [
        e
        for e in raw
        if e.bbox is not None
        or (
            getattr(e, "modality", "audio") == "audio"
            and not re.search(r"\b(body\s+language|posture)\b", e.text, re.I)
        )
    ]
    return ev.extract_answer(text), valid, len(raw) - len(valid)


class CachedVectors:
    def __init__(self, encoder, texts):
        unique = sorted(set(texts))
        self.vectors = dict(zip(unique, encoder.encode(unique))) if unique else {}

    def similarity_matrix(self, left, right):
        if not left or not right:
            return np.empty((len(left), len(right)))
        return (
            np.stack([self.vectors[t] for t in left])
            @ np.stack([self.vectors[t] for t in right]).T
        )


def localize(sid, pred, target, matcher, recall, excluded=0):
    pairs, _ = semantic_hungarian(pred, target, matcher, unmatched_cost=0.4)
    ts, ss, details = [], [], []
    for i, j, sim in pairs:
        p, g = pred[i], target[j]
        t = ev.interval_iou(p, g, 0.25)
        ts.append(t)
        s = None
        if g.bbox is not None and t > 0:
            s = ev.bbox_iou(p, g, "xywh", "xywh", "percent", "percent", None)
            ss.append(s)
        details.append(dict(pred_index=i, gt_index=j, similarity=sim, tiou=t, siou=s))
    return dict(
        id=sid,
        recall=recall,
        predicted=len(pred),
        matched=len(pairs),
        excluded=excluded,
        temporal_ious=ts,
        spatial_ious=ss,
        pairs=details,
    )


def summarize(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Need nonempty unique samples")
    correct = [r for r in rows if r["recall"] > 0.6]
    ts = [x for r in correct for x in r["temporal_ious"]]
    ss = [x for r in correct for x in r["spatial_ious"]]
    count = sum(
        (mean(r["temporal_ious"]) or 0) > 0.5 and (mean(r["spatial_ious"]) or 0) > 0.1
        for r in correct
    )
    p, m = (sum(r[k] for r in rows) for k in ("predicted", "matched"))
    scores = dict(
        samples=len(rows),
        correct_samples=len(correct),
        acc=len(correct) / len(rows),
        recall=mean([r["recall"] for r in rows]),
        tiou=mean(ts),
        siou=mean(ss),
        temporal_pairs=len(ts),
        spatial_pairs=len(ss),
        faithful=count / len(rows),
        faithful_count=count,
        predicted=p,
        matched=m,
        unsupported=(p - m) / p if p else None,
        invalid_excluded=sum(r["excluded"] for r in rows),
    )
    for prefix, values in (("tr", ts), ("sr", ss)):
        for k in [1, 3, 5]:
            scores[f"{prefix}0{k}"] = mean([v >= k / 10 for v in values])
    return scores


def evaluate(targets, predictions, wheels, encoder):
    if targets.keys() != predictions.keys():
        raise ValueError(
            f"Missing IDs: {len(targets.keys() - predictions.keys())}; extra IDs: {len(predictions.keys() - targets.keys())}"
        )
    parsed = {sid: parse(row) for sid, row in predictions.items()}
    gt = {
        sid: [ev.evidence_from_dict(e) for e in row["evidence"]]
        for sid, row in targets.items()
    }
    matcher = CachedVectors(
        encoder, [e.text for sid in gt for e in gt[sid] + parsed[sid][1]]
    )
    rows = []
    for sid, target in gt.items():
        answer, pred, excluded = parsed[sid]
        recall = answer_recall(wheels, answer, targets[sid]["openset"])
        rows.append(localize(sid, pred, target, matcher, recall, excluded))
    return dict(metrics=summarize(rows), per_sample=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions")
    p.add_argument("--test", default="data/meg/test.jsonl")
    p.add_argument("--wheels", default=None)
    p.add_argument("--encoder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("outputs/meg.json"))
    args = p.parse_args()
    test, pred = load(args.test), load(args.predictions)
    if len(test) != 309 or test.keys() != pred.keys():
        p.error("Provide all 309 test IDs exactly once, including failures.")
    wheels = EmotionWheelMatcher(args.wheels)
    report = evaluate(
        test, pred, wheels, ev.QwenEmbeddingMatcher(args.encoder, args.device)
    )
    report["emotion_wheels"] = wheels.calculate_affectgpt_score(
        {sid: row["openset"] for sid, row in test.items()},
        {sid: parse(row)[0] for sid, row in pred.items()},
    )
    report["metrics"]["ew_f1"] = report["emotion_wheels"]["f1"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
