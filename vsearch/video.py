"""Frame sampling and cropping."""
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def list_videos(folder):
    videos = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No video files found in {folder}")
    if len({p.stem for p in videos}) != len(videos):
        raise SystemExit("Two videos share the same ID (file name without extension)")
    return videos


def sample_frames(path, fps):
    """Yield (time_s, BGR frame) at about `fps` frames per second.

    Times are the container's presentation timestamps, not frame_number / fps, so they
    stay correct for variable-frame-rate files. Skipped frames are never colour-converted.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    nominal = cap.get(cv2.CAP_PROP_FPS) or 30.0
    next_t, n = 0.0, 0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if n and t <= 0:  # some containers do not expose timestamps
                t = n / nominal
            n += 1
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame
                next_t += 1.0 / fps
                if next_t <= t:  # timestamp gap
                    next_t = t + 1.0 / fps
    finally:
        cap.release()


def crop_boxes(width, height, rows):
    """Whole frame first, then overlapping square tiles half the short side wide.

    `rows` is the number of tile rows (0 = whole frame only). Columns are the fewest that
    cover the width. Everything is relative to the frame size, so any resolution works.
    """
    boxes = [(0, 0, width, height)]
    if rows:
        side = min(width, height) // 2
        if height > width:  # portrait: `rows` applies along the short side
            ys, xs = _starts(height, side, -(-height // side)), _starts(width, side, rows)
        else:
            ys, xs = _starts(height, side, rows), _starts(width, side, -(-width // side))
        boxes += [(x, y, x + side, y + side) for y in ys for x in xs]
    return boxes


def _starts(length, side, count):
    if count == 1:
        return [(length - side) // 2]
    return [round(i * (length - side) / (count - 1)) for i in range(count)]


class ChangeGate:
    """Decides which tiles need encoding. Fixed cameras repeat most tiles exactly.

    Each tile is compared with the version that was last ENCODED, not with the previous
    frame, so slow drift adds up and is eventually caught. The whole frame is always encoded.
    """

    def __init__(self, threshold):
        self.threshold = threshold  # largest grey-level change (0-255) treated as "same"; 0 = off
        self.last = {}

    def changed(self, k, crop):
        if self.threshold <= 0 or k == 0:
            return True
        # 48x48 averages away sensor noise but keeps an object 1/40 of the tile wide.
        thumb = cv2.cvtColor(cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        old = self.last.get(k)
        if old is not None and np.abs(thumb.astype(np.int16) - old).max() <= self.threshold:
            return False
        self.last[k] = thumb.astype(np.int16)
        return True


class Background:
    """The still part of a scene: the per-pixel median of frames spread over a time window."""

    WINDOW_S = 60.0   # recomputed this often, so slow changes such as parked cars are followed
    SAMPLES = 11
    WIDTH = 480       # motion is measured on a small copy

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.duration = max(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps, 0.0)
        self.window, self.small = None, None

    def update(self, t):
        """Move to the window containing time t."""
        window = int(t // self.WINDOW_S)
        if window == self.window:
            return
        self.window = window
        start = window * self.WINDOW_S
        length = min(self.WINDOW_S, max(self.duration - start, 1.0))
        frames = []
        for i in range(self.SAMPLES):
            self.cap.set(cv2.CAP_PROP_POS_MSEC, (start + length * (i + 0.5) / self.SAMPLES) * 1000)
            ok, frame = self.cap.read()
            if ok:
                frames.append(frame)
        if len(frames) < 3:
            self.small = None
            return
        # Row blocks keep the peak memory of the median low.
        stack = np.stack(frames)
        median = np.concatenate([np.partition(stack[:, y:y + 64], len(frames) // 2, axis=0)[len(frames) // 2]
                                 for y in range(0, stack.shape[1], 64)])
        self.small = self._shrink(median)

    def _shrink(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.WIDTH, round(self.WIDTH * h / w)), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (3, 3), 0).astype(np.int16)

    def motion_mask(self, frame, threshold=25):
        """True where the frame differs from the background, at reduced size."""
        if self.small is None:
            return None
        mask = (np.abs(self._shrink(frame) - self.small).max(2) > threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)


def motion_boxes(mask, width, height, limit=8):
    """Square crops centred on the largest moving regions, with room for context.

    People standing close together form one large region. That region is also covered by up
    to two closer windows, otherwise each person would be as small as in a coarse tile.
    """
    scale = width / mask.shape[1]
    short = min(width, height)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    boxes = []
    for i in parts:
        x, y, w, h, area = stats[i]
        if area < 40:
            break
        if max(w, h) * scale < short / 25:
            continue
        side = int(min(max(1.5 * max(w, h) * scale, short / 4), short / 2))
        found = [_square((x + w / 2) * scale, (y + h / 2) * scale, side, width, height)]
        close = short // 3
        if side > 1.2 * close:
            found += _densest(mask, (x, y, w, h), scale, close, width, height)
        for box in found:
            if len(boxes) < limit and all(overlap(box, b) < 0.6 for b in boxes):
                boxes.append(box)
    return boxes


def _square(cx, cy, side, width, height):
    x0 = int(min(max(cx - side / 2, 0), width - side))
    y0 = int(min(max(cy - side / 2, 0), height - side))
    return x0, y0, x0 + side, y0 + side


def _densest(mask, region, scale, side, width, height, count=2):
    """Up to `count` windows inside a region that contain the most motion."""
    x, y, w, h = region
    step, half = max(int(side / scale / 4), 1), side / scale / 2
    options = []
    for cy in np.arange(y + min(half, h / 2), y + max(h - half, h / 2) + 1, step):
        for cx in np.arange(x + min(half, w / 2), x + max(w - half, w / 2) + 1, step):
            box = _square(cx * scale, cy * scale, side, width, height)
            x0, y0, x1, y1 = (int(v / scale) for v in box)
            options.append((int(mask[y0:y1, x0:x1].sum()), box))
    chosen = []
    for _, box in sorted(options, key=lambda o: -o[0]):
        if all(overlap(box, c) < 0.35 for c in chosen):
            chosen.append(box)
        if len(chosen) == count:
            break
    return chosen


def overlap(a, b):
    """Intersection over union."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
