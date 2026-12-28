"""Search a video archive with natural language.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_MODEL = "siglip-b16"


def cmd_index(a):
    from vsearch.index import build

    print(json.dumps(build(a.videos, a.out, a.model, a.fps, a.tile_rows, a.gate, a.device, a.int8), indent=2))


def cmd_search(a):
    from vsearch.encoder import Encoder
    from vsearch.index import Index
    from vsearch.search import clean, frame_scores

    with open(a.queries, encoding="utf-8-sig") as f:
        queries = json.load(f)
    index = Index(a.index)
    t0 = time.perf_counter()
    enc = Encoder(index.meta["model"], "text", a.device)
    enc.texts(["warm up"])
    load_s = time.perf_counter() - t0

    answers, ms = [], []
    for q in queries:
        t0 = time.perf_counter()
        scores, _ = frame_scores(index.emb, enc.texts([clean(q["text"])])[0], a.tile_weight)
        i = int(scores.argmax())
        ms.append((time.perf_counter() - t0) * 1000)
        answers.append({"id": q["id"], "status": "FOUND", "video_id": index.ids[index.video[i]],
                        "time_s": round(float(index.times[i]), 3), "score": round(float(scores[i]), 4)})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)
    if ms:
        print(f"{len(ms)} queries | text model load {load_s:.1f} s | warm latency median "
              f"{sorted(ms)[len(ms) // 2]:.0f} ms, max {max(ms):.0f} ms | wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    i = sub.add_parser("index", help="embed every video once and save the index")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--model", default=DEFAULT_MODEL)
    i.add_argument("--fps", type=float, default=1.0, help="frames sampled per second")
    i.add_argument("--tile-rows", type=int, default=3, help="rows of zoomed-in tiles; 0 = whole frame only")
    i.add_argument("--gate", type=int, default=12,
                   help="re-encode a tile only if some area changed by more than this many grey levels; 0 = always")
    i.add_argument("--int8", action=argparse.BooleanOptionalAction, default=True,
                   help="quantize the image encoder (CPU only)")
    i.add_argument("--device", default="auto")
    i.set_defaults(run=cmd_index)

    s = sub.add_parser("search", help="answer queries from a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--tile-weight", type=float, default=0.75, help="0 = whole frame only, 1 = best tile only")
    s.add_argument("--device", default="auto")
    s.set_defaults(run=cmd_search)

    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
