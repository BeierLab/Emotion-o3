import unittest

from emotion_o3.mer import hit, waf


class Wheels:
    def map_labels(self, labels, metric):
        return labels


class TestMer(unittest.TestCase):
    def test_neutral(self):
        rows = [
            dict(sentiment=0, polarity="positive"),
            dict(sentiment=-1, polarity="neutral"),
            dict(sentiment=1, polarity="positive"),
        ]
        self.assertEqual(waf(rows), 1.0)

    def test_weighted(self):
        rows = [dict(sentiment=1, polarity="positive")] * 2 + [
            dict(sentiment=-1, polarity="positive")
        ]
        self.assertAlmostEqual(waf(rows), 2 / 3 * 4 / 5)

    def test_hit(self):
        rows = [
            dict(openset=["joy"], labels=["joy", "surprise"]),
            dict(openset=["anger"], labels=[]),
        ]
        self.assertEqual(hit(rows, Wheels()), 0.5)
