# Natural-language video search

Ask a question in plain English and get back the video and the second where it happens. Each video is indexed once; searches reuse the saved index.

## Setup

Python 3.11 was used.

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    source .venv/bin/activate         # Linux / macOS
    pip install -r requirements.txt

The first run downloads the SigLIP weights (about 0.8 GB) from Hugging Face. After that it works offline (`HF_HUB_OFFLINE=1`). A CUDA GPU is used if the installed PyTorch supports it; `requirements.txt` installs the CPU build.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

Indexing takes about 3.3 minutes per minute of 1080p video on a 4-core laptop CPU. Add `--precision mixed` to the index command to make it about 1.6x faster with slightly lower accuracy, or `--no-closeups` to skip the close-ups.

The video ID is the file name without its extension. Put the supplied MP4s in `videos/`; they are not in this repository.

Other commands:

    python scripts/contact_sheet.py --index index --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
    python scripts/evaluate.py index --detail
    python scripts/compare_rankings.py --before index_cp1 --after index --videos videos --queries Q10 Q11 --out results/ranked_frames
    python -m unittest discover tests

To reproduce Checkpoint 1, run `git checkout checkpoint-1` and use the same two commands.

## How it works

1. **Sample** one frame per second, keeping the timestamp stored in the MP4.
2. **Crop** each frame into the whole view plus 12 overlapping square tiles, so small people and bicycles stay visible after resizing to 224 px.
3. **Add close-ups** of whatever moves. Each frame is compared with the still background, and moving regions get their own crop.
4. **Encode** with SigLIP. A crop that has not changed since it was last encoded is skipped.
5. **Search** by encoding the question and comparing it with every frame. Command words ("Find", "Show me") and before/after clauses are removed first.

## What the score means

`score = 0.25 x similarity(question, whole frame) + 0.75 x similarity(question, best crop)`

Similarity is the cosine between SigLIP embeddings. Use it to **rank frames for the same question**. It is not a probability: correct answers here score only 0.07 to 0.16. This checkpoint always returns `FOUND`, even if nothing matches.

## Files

| Path | Purpose |
|---|---|
| `main.py` | The two commands |
| `vsearch/` | Sampling, encoding, index and scoring |
| `scripts/` | Contact sheet and evaluation |
| `dev/labels.json` | Hand-labelled queries, used only by `evaluate.py` |
| `answers.json`, `contact_sheet.jpg` | Current results for all queries |
| `results/` | Checkpoint 2 before/after results |
| `NOTES.md` | Measurements, experiments and limitations |
| `AGENT_LOG.md`, `CHANGELOG.md` | How the work was checked and what changed |

Footage: MEVA dataset, CC BY 4.0. See `CREDIT.txt`.
