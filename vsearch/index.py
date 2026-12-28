"""Build, save and load the index.

embeddings.npy  float16 [frames, crops, dim], unit length
times.npy       float64 [frames], seconds from the start of that frame's video
video.npy       int32   [frames], position in meta["videos"]
meta.json       model, crop layout and indexing statistics
"""
import json
import time
from pathlib import Path

import numpy as np

from .encoder import Encoder
from .video import ChangeGate, crop_boxes, list_videos, sample_frames


def build(videos_dir, out_dir, model, fps, rows, gate=12, device="auto", int8=False, batch=16):
    paths = list_videos(videos_dir)
    t0 = time.perf_counter()
    enc = Encoder(model, "image", device, int8)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    embs, times, vids, videos, pending = [], [], [], [], []
    source = []  # per frame: which encoded crop each grid cell uses
    encoded = 0

    def flush(everything=False):
        while len(pending) >= batch or (everything and pending):
            embs.append(enc.images(pending[:batch]))
            del pending[:batch]

    for path in paths:
        n0, size = len(times), None
        changes, current = ChangeGate(gate), {}
        for t, frame in sample_frames(path, fps):
            h, w = frame.shape[:2]
            size = (w, h)
            for k, (x0, y0, x1, y1) in enumerate(crop_boxes(w, h, rows)):
                crop = frame[y0:y1, x0:x1]
                if changes.changed(k, crop):
                    pending.append(enc.prepare(crop))
                    current[k] = encoded
                    encoded += 1
            source.append([current[k] for k in range(len(current))])
            times.append(t)
            vids.append(len(videos))
            flush()
        if size is None:
            raise RuntimeError(f"No frames could be decoded from {path}")
        videos.append({"id": path.stem, "width": size[0], "height": size[1], "frames": len(times) - n0})
        print(f"  {path.stem}: {len(times) - n0} frames")
    flush(True)
    seconds = time.perf_counter() - t0

    # Crop counts depend on aspect ratio; pad with zeros so every frame has the same width.
    flat = np.concatenate(embs)
    grid = np.zeros((len(times), max(map(len, source)), flat.shape[1]), np.float16)
    for i, cells in enumerate(source):
        grid[i, :len(cells)] = flat[cells]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", grid)
    np.save(out / "times.npy", np.array(times))
    np.save(out / "video.npy", np.array(vids, np.int32))
    size_mb = sum((out / f).stat().st_size for f in ("embeddings.npy", "times.npy", "video.npy")) / 1e6
    meta = {
        "model": model, "weights": enc.repo, "revision": enc.revision, "device": enc.device, "int8": enc.int8,
        "sample_fps": fps, "tile_rows": rows, "change_gate": gate, "videos": videos,
        "frames_processed": len(times), "crops_total": sum(map(len, source)), "crops_encoded": encoded, "embedding_dim": int(flat.shape[1]),
        "index_size_mb": round(size_mb, 3), "model_load_s": round(load_s, 2), "indexing_s": round(seconds, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class Index:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.emb = np.load(folder / "embeddings.npy").astype(np.float32)
        self.times = np.load(folder / "times.npy")
        self.video = np.load(folder / "video.npy")
        self.ids = [v["id"] for v in self.meta["videos"]]
