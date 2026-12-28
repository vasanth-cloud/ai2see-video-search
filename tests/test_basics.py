"""Fast checks that need no model weights or footage:  python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.search import clean, frame_scores
from vsearch.order import order_bonus, split_order
from vsearch.verify import Verifier, confidence, named_objects, subject, wider
from vsearch.index import MOVING, TILE, WHOLE
from vsearch.video import Background, crop_boxes, motion_boxes, sample_frames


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

    def test_scoring_handles_uneven_crops(self):
        """Frames have different numbers of crops; the best crop must stay with its frame."""
        ix = SimpleNamespace(
            emb=np.array([[0, 1], [-1, 0], [1, 0]], np.float32),
            crops=np.array([[0, 0, WHOLE, 0, 0, 9, 9], [0, 1, TILE, 0, 0, 3, 3],
                            [1, 0, WHOLE, 0, 0, 9, 9], [1, 1, TILE, 0, 0, 3, 3], [1, 2, MOVING, 5, 5, 8, 8],
                            [2, 0, WHOLE, 0, 0, 9, 9]]))
        score, best = frame_scores(ix, np.array([1, 0], np.float32), 0.5)
        self.assertEqual(score.tolist(), [-0.5, 0.5, 0.0])  # a crop scoring below zero is not hidden
        self.assertEqual(best.tolist(), [1, 4, 5])          # frame 2 has no close crop


class CloseUps(unittest.TestCase):
    """Checkpoint 2, query Q11: a person bending beside a taller person was lost.

    Together they form one moving region. A single crop around it is as large as the coarse
    tile that failed, so each person must also appear in a close crop.
    """

    W, H = 1920, 1080
    BENDING, TALL = (1100, 650, 1200, 860), (1190, 520, 1300, 880)  # x0, y0, x1, y1

    def setUp(self):
        background = np.full((self.H, self.W, 3), 128, np.uint8)
        self.scene = Background.__new__(Background)
        self.scene.small = self.scene._shrink(background)
        self.background = background
        self.frame = background.copy()
        for x0, y0, x1, y1 in (self.BENDING, self.TALL):
            self.frame[y0:y1, x0:x1] = 10

    def test_merged_people_get_close_crop(self):
        boxes = motion_boxes(self.scene.motion_mask(self.frame), self.W, self.H)
        x0, y0, x1, y1 = self.BENDING
        close = [b for b in boxes if b[2] - b[0] <= self.H // 3
                 and b[0] <= x0 and b[1] <= y0 and b[2] >= x1 and b[3] >= y1]
        self.assertTrue(close, f"no close crop holds the bending person: {boxes}")
        # The coarse tiles really do lack one, so this is what the change added.
        self.assertGreater(min(b[2] - b[0] for b in crop_boxes(self.W, self.H, 3)), self.H // 3)

    def test_still_scene_adds_nothing(self):
        self.assertEqual(motion_boxes(self.scene.motion_mask(self.background), self.W, self.H), [])

    def test_boxes_stay_inside_any_shape(self):
        for w, h in [(1920, 1072), (1080, 1920), (640, 480)]:
            mask = np.zeros((round(480 * h / w), 480), np.uint8)
            mask[:60, :50] = 1
            mask[-70:, -90:] = 1
            for x0, y0, x1, y1 in motion_boxes(mask, w, h):
                self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)


class Rejection(unittest.TestCase):
    """Checkpoint 3: absent things were accepted because the setting matched."""

    def test_question_is_split_into_checkable_parts(self):
        text = "a person carrying a red umbrella across the parking lot"
        self.assertEqual(named_objects(text), ["red umbrella"])        # not the person or the place
        self.assertEqual(subject(text), "a person carrying a red umbrella")  # setting removed
        self.assertEqual(named_objects("someone walking through a waiting room"), [])
        self.assertEqual(subject("a red hat"), "a red hat")

    def test_one_missing_object_outweighs_a_present_one(self):
        """Measured values: 'a bicycle leaning against the lockers' and a real magazine rack."""
        self.assertLess(confidence([0.018, 0.461], [0.002, 0.005], 3.4), 0.5)
        self.assertGreater(confidence([0.336, 0.336], [0.552, 0.232], 3.6), 0.5)

    def test_no_object_named_still_gives_an_answer(self):
        self.assertTrue(0 < confidence([], [0.0, 1.0], 3.0) < 1)

    def test_wider_view_stays_inside(self):
        for box in [(0, 0, 540, 540), (1380, 540, 1920, 1080), (0, 0, 1920, 1080)]:
            x0, y0, x1, y1 = wider(box, 1920, 1080)
            self.assertTrue(0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080)


class Order(unittest.TestCase):
    """Checkpoint 4: the time clause was dropped, so 'after' and 'before' gave the same answer."""

    def test_question_is_split_into_events(self):
        for text, want in {
            "Show the bus passing the lift, before the cyclist appears.":
                ("the bus passing the lift", [("before", "the cyclist appears")]),
            "After bending over a bag, show the customer upright again":
                ("the customer upright again", [("after", "bending over a bag")]),
            "After the bus leaves find a person walking": ("a person walking", [("after", "the bus leaves")]),
            "Find a dog running after the car has left but before the van arrives":
                ("a dog running", [("after", "the car has left"), ("before", "the van arrives")]),
            "Find a person standing before a door": ("a person standing before a door", []),
            "Find a red hat": ("a red hat", []),
        }.items():
            self.assertEqual(split_order(text), want)

    def test_same_scene_before_and_after(self):
        """A parked car looks the same all along. The bus passes in frame 2 of the first video."""
        bus, video = np.array([0, 0, 1, 0, 0, 0, 0], float), np.array([0, 0, 0, 0, 0, 1, 1])
        before = order_bonus("before", "the bus passes", bus, video)
        after = order_bonus("after", "the bus passes", bus, video)
        self.assertEqual(set(np.flatnonzero(before == before.max())), {0, 1})
        self.assertEqual(set(np.flatnonzero(after == after.max())), {3, 4})  # and never the second video


class EarlyStop(unittest.TestCase):
    """Stopping early must never change a decision, only save time."""

    def test_decisions_match_the_full_check(self):
        rng, frame, ran = np.random.default_rng(0), np.zeros((90, 160, 3), np.uint8), 0
        for _ in range(3000):
            probs, score = rng.beta(0.3, 0.8, 2), rng.random()
            names = ["bag"] if rng.random() < 0.8 else []
            z, cut = rng.uniform(1.5, 5), rng.choice([0.3, 0.5, 0.8])
            found = []
            for full in (True, False):
                v, views, calls = Verifier.__new__(Verifier), iter(probs), []
                v.subject_match = lambda *_: next(views)
                v.object_scores = lambda f, b, n: calls.append(1) or {x: score for x in n}
                found.append(v.check(frame, (0, 0, 45, 45), "a bag", names, z, cut, full)["confidence"] >= cut)
            ran += len(calls)
            self.assertEqual(*found)
        self.assertTrue(0 < ran < 3000)  # it stopped early sometimes, but not always


if __name__ == "__main__":
    unittest.main()
