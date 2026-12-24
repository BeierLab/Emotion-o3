import unittest

import numpy as np

from emotion_o3.evaluate import evaluate, parse, summarize
from emotion_o3.matching import match_similarity
from emotion_o3.observations import _observations
from emotion_o3.reward import score

VIS = "<vis_evi>[smile]([0s, 1s] (20, 20, 40, 40) at 0.4s)</vis_evi>"
AUD = "<aud_evi>[laugh]([0s, 0.5s])</aud_evi>"
THINK = "<think>" + VIS + AUD + "</think>"


class IdentityWheels:
    def map_labels(self, labels, metric):
        return labels


class ToyEncoder:
    def encode(self, texts):
        return np.eye(len(texts))


class Protocol(unittest.TestCase):
    def test_global_optimum_and_dummy(self):
        pairs, cost = match_similarity([[0.9, 0.8], [0.85, 0.1], [0.2, 0.2]])
        self.assertEqual(cost, 0.4)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1), (1, 0)])
        self.assertEqual(match_similarity([[1]], allowed=[[False]])[0], [])

    def test_roles_and_crop(self):
        parts, images, clips = _observations(
            THINK, np.zeros((5, 3, 100, 100), dtype=np.uint8), (np.zeros(32000), 16000)
        )
        self.assertEqual(images[0].size, (48, 48))
        self.assertEqual(len(clips[0][0]), 16000)
        self.assertNotIn("<think>", str(parts))
        self.assertEqual(_observations("<think></think>", None, None)[1:], ([], []))

    def test_reward(self):
        answer = "<think></think>\n<answer>[joy]</answer>"
        self.assertAlmostEqual(
            score(THINK, answer, ["joy"], IdentityWheels(), 0.1)[0], 1.1
        )
        self.assertEqual(
            score("<think></think>", answer, ["joy"], IdentityWheels(), 0.1)[0], 0.0
        )

    def test_missing_box(self):
        self.assertEqual(
            parse({"prediction": "<vis_evi>[smile]([0s,1s])</vis_evi>"})[2], 1
        )

    def test_end_to_end(self):
        ref = {
            "evidence": [dict(text="smile", start=0, end=1, bbox=[20, 20, 40, 40])],
            "openset": ["joy"],
        }
        targets = {"a": ref, "b": ref}
        pred = {
            "a": {"prediction": THINK + "<answer>[joy]</answer>"},
            "b": {"prediction": ""},
        }
        m = evaluate(targets, pred, IdentityWheels(), ToyEncoder())["metrics"]
        self.assertEqual(
            (m["acc"], m["tiou"], m["siou"], m["faithful"], m["unsupported"]),
            (0.5, 1, 1, 0.5, 0.5),
        )

    def test_boundaries(self):
        rows = [
            dict(
                id=i,
                recall=r,
                temporal_ious=[t],
                spatial_ious=s,
                predicted=1,
                matched=1,
                excluded=0,
            )
            for i, (r, t, s) in enumerate(
                [(0.6, 1, [1]), (1, 0.5, [1]), (1, 1, [0.1]), (1, 1, [])]
            )
        ]
        m = summarize(rows)
        self.assertEqual(
            (m["correct_samples"], m["faithful_count"], m["spatial_pairs"], m["tr05"]),
            (3, 0, 2, 1),
        )
