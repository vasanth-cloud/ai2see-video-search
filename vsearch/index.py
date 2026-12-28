"""Build, save and load the index.

embeddings.npy  float16 [vectors, dim], unit length. Unchanged crops share one vector.
crops.npy       int32   [crops, 7]: frame, vector, kind, x0, y0, x1, y1
times.npy       float64 [frames], seconds from the start of that frame's video
video.npy       int32   [frames], position in meta["videos"]
frames/N.jpg    the sampled frames, so a match can be checked without the videos
meta.json       model, settings and indexing statistics
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .encoder import Encoder
from .video import Background, ChangeGate, crop_boxes, list_videos, motion_boxes, overlap, sample_frames

WHOLE, TILE, MOVING = range(3)  # kinds of crop
FILES = ("embeddings.npy", "crops.npy", "times.npy", "video.npy")


def build(videos_dir, out_dir, model, fps, rows, closeups=True, gate=12, device="auto", precision="float32", batch=16):
    paths = list_videos(videos_dir)
    t0 = time.perf_counter()
    enc = Encoder(model, "image", device, precision)
    load_s = time.perf_counter() - t0

    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for old in (out / "frames").glob("*.jpg"):  # left over from an earlier, longer index
        old.unlink()

    t0 = time.perf_counter()
    embs, pending, crops, times, vids, videos = [], [], [], [], [], []
    encoded = [0, 0, 0]

    def add(kind, image, box):
        """Queue one crop for encoding and return its vector number."""
        x0, y0, x1, y1 = box
        pending.append(enc.prepare(image[y0:y1, x0:x1]))
        encoded[kind] += 1
        if len(pending) == batch:
            flush()
        return sum(encoded) - 1

    def flush():
        if pending:
            embs.append(enc.images(pending))
            pending.clear()

    for path in paths:
        n0, size = len(times), None
        same, vector = ChangeGate(gate), {}
        background = Background(path) if closeups else None
        moving = []
        for t, frame in sample_frames(path, fps):
            h, w = frame.shape[:2]
            size, f = (w, h), len(times)
            for k, box in enumerate(crop_boxes(w, h, rows)):
                if same.changed(k, frame[box[1]:box[3], box[0]:box[2]]):
                    vector[k] = add(TILE if k else WHOLE, frame, box)
                crops.append((f, vector[k], TILE if k else WHOLE, *box))
            if background:
                background.update(t)
                mask = background.motion_mask(frame)
                if mask is not None:
                    now = []
                    for box in motion_boxes(mask, w, h):
                        now.append(_moving_crop(box, frame, moving, gate, add))
                        crops.append((f, now[-1][2], MOVING, *now[-1][0]))
                    moving = now
            save_frame(out, f, frame)
            times.append(t)
            vids.append(len(videos))
        if size is None:
            raise RuntimeError(f"No frames could be decoded from {path}")
        videos.append({"id": path.stem, "width": size[0], "height": size[1], "frames": len(times) - n0})
        print(f"  {path.stem}: {len(times) - n0} frames", flush=True)
    flush()
    seconds = time.perf_counter() - t0

    emb = np.concatenate(embs).astype(np.float16)
    for name, data in zip(FILES, (emb, np.array(crops, np.int32), np.array(times), np.array(vids, np.int32))):
        np.save(out / name, data)
    meta = {
        "model": model, "weights": enc.repo, "revision": enc.revision, "device": enc.device, "precision": enc.precision,
        "sample_fps": fps, "tile_rows": rows, "closeups": closeups, "change_gate": gate, "videos": videos,
        "frames_processed": len(times), "crops_total": len(crops), "crops_encoded": sum(encoded),
        "encoded_by_kind": dict(zip(("whole", "tile", "moving"), encoded)),
        "embedding_dim": int(emb.shape[1]),
        "vectors_mb": round(sum((out / n).stat().st_size for n in FILES) / 1e6, 3),
        "frames_mb": round(sum(p.stat().st_size for p in (out / "frames").glob("*.jpg")) / 1e6, 1),
        "model_load_s": round(load_s, 2), "indexing_s": round(seconds, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def save_frame(folder, number, frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (Path(folder) / "frames" / f"{number}.jpg").write_bytes(data.tobytes())


def _moving_crop(box, frame, previous, gate, add):
    """Reuse the vector from the previous frame when someone is standing still.

    Returns (box, gate state, vector). Reusing the old box avoids jitter counting as motion.
    """
    for old_box, state, vector in previous:
        if overlap(box, old_box) > 0.75:
            x0, y0, x1, y1 = old_box
            if not state.changed(1, frame[y0:y1, x0:x1]):
                return old_box, state, vector
            break
    state = ChangeGate(gate)
    state.changed(1, frame[box[1]:box[3], box[0]:box[2]])
    return box, state, add(MOVING, frame, box)


class Index:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.emb, self.crops, self.times, self.video = (np.load(folder / n) for n in FILES)
        self.emb = self.emb.astype(np.float32)
        self.ids = [v["id"] for v in self.meta["videos"]]
        self.close_vectors = np.unique(self.crops[self.crops[:, 2] != WHOLE, 1])
        if not len(self.close_vectors):  # built with whole frames only
            self.close_vectors = np.unique(self.crops[:, 1])
        self.folder = folder

    def frame(self, number):
        # Not cv2.imread: on Windows it cannot open paths with non-English characters.
        data = np.fromfile(self.folder / "frames" / f"{number}.jpg", np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
