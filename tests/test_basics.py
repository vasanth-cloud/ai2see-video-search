"""Fast checks that need no model weights or footage:  python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.search import clean, frame_scores
from vsearch.video import crop_boxes, sample_frames


class Basics(unittest.TestCase):
    def test_clean(self):
        for text, want in {
            "Show a dog running after the car has left.": "a dog running",
            "After the bus leaves, find a person walking": "a person walking",
            "Find the person standing before a door": "the person standing before a door",
            "Show me the moment when a man falls": "a man falls",
            "before": "before",
            "": "",
        }.items():
            self.assertEqual(clean(text), want)

    def test_tiles_cover_frame(self):
        for w, h in [(1920, 1080), (1080, 1920), (640, 480), (500, 500)]:
            seen = np.zeros((h, w), bool)
            for x0, y0, x1, y1 in crop_boxes(w, h, 3)[1:]:
                self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
                seen[y0:y1, x0:x1] = True
            self.assertTrue(seen.all())

    def test_timestamps_match_content(self):
        """Frame n is painted with brightness 5n, so the pixels prove which frame we got."""
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "x.mp4")
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
            for n in range(50):
                out.write(np.full((64, 64, 3), 5 * n, np.uint8))
            out.release()
            got = [(t, f.mean() / 5) for t, f in sample_frames(path, 2)]
        self.assertEqual(len(got), 10)
        for t, n in got:
            self.assertAlmostEqual(t * 10, n, delta=0.8)

    def test_tile_can_win(self):
        emb = np.zeros((2, 3, 2), np.float32)
        emb[1, 2] = [1, 0]
        score, tile = frame_scores(emb, np.array([1, 0], np.float32))
        self.assertEqual((int(score.argmax()), int(tile[1])), (1, 2))

    def test_padding_never_wins(self):
        emb = np.array([[[-1, 0], [-1, 0], [0, 0]]], np.float32)  # last tile is padding
        score, tile = frame_scores(emb, np.array([1, 0], np.float32))
        self.assertEqual((float(score[0]), int(tile[0])), (-1.0, 1))


if __name__ == "__main__":
    unittest.main()
