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
