# Design decisions

Kept separate from the README so the README stays a usage guide. These are the
non-obvious calls made while building this system, and why.

## Image representation strategy (why CLIP alone isn't enough)

CLIP gives a shared embedding space for *similarity*, not scene understanding —
it can tell you an image is close to the phrase "a red car on a street" but the
local LLM used for generation is text-only and cannot look at pixels. So every
ingested image gets, in addition to its CLIP embedding:
- a short generated caption (BLIP, `Salesforce/blip-image-captioning-base`, ~990MB,
  runs on CPU or the 4GB GPU)
- OCR text via Tesseract, when the image contains legible text

Both are stored as the chunk's `text` field (see `app/ingestion/captioning.py`).
This makes images inspectable in the generation context even though the LLM
never sees pixels, and searchable by plain-text queries beyond pure visual
similarity (e.g. a scanned page or a screenshot with a chart title).

## Rank fusion instead of a weighted score

The first version added `0.65 * CLIP + 0.25 * word overlap + 0.10 * same-modality bonus`. Two problems:

- On the COCO subset it was slightly worse than plain CLIP (MRR 0.843 against 0.849).
- CLIP scores text against text far higher than text against pictures, and the bonus also favoured text. In a mixed collection, a typed question would hardly ever return a picture, which was the point of the project.

Search now runs three lists (CLIP on text, CLIP on pictures, BM25 on words) and merges them by rank, `sum of 1 / (60 + rank)`. Ranks can be compared across lists; scores cannot. The old formula is kept in the code so the benchmark can compare them.

## PDFs: pictures and scans

A page with a text layer gives its text, plus each picture over 100 px. A page without one is rendered at 200 dpi and read by OCR. A picture repeated on several pages, such as a logo, is stored once.

## Drift detection method

Per-embedding-dimension two-sample Kolmogorov-Smirnov test, reduced to a single
`drift_fraction` (share of dimensions where the KS test rejects "same
distribution" at p<0.05), plus a cheaper reference/current centroid
cosine-shift as a secondary signal. KS was chosen over PSI or mean/variance
checks because CLIP embedding dimensions are continuous and roughly unimodal —
exactly what KS is built for — and it doesn't assume the shift shows up in the
mean (PSI/mean-variance can miss a shape-only shift). See
`app/monitoring/drift.py`. This module *detects* drift; it does not remediate
it — no automatic re-embedding or index rebuild is triggered.

## Benchmark dataset

MS-COCO val2017 captions + a downloaded image subset (default 200 images), via
`evaluation/datasets/download_coco_subset.py`. Chosen because: it's a standard
text<->image retrieval benchmark, captions are CC BY 4.0, images are
Flickr-sourced under mixed CC licenses (COCO's stated terms of use), and it's
downloadable without authentication straight from `cocodataset.org` by URL —
no Kaggle account, no gated dataset. Only the images actually used are
downloaded (via each image's `coco_url`), not the full ~1GB zip.

## Why IndexFlatIP instead of an approximate FAISS index

At the scale this project targets (thousands, not millions, of chunks), exact
cosine search (`IndexFlatIP` over L2-normalized vectors) is fast enough that
there is no recall-vs-speed tradeoff worth tuning. An IVF/HNSW index would add
training-set requirements and parameter tuning for no measurable benefit here.

## Why Ollama instead of a raw llama.cpp binding

Ollama wraps llama.cpp with model management (`ollama pull`), a stable local
HTTP API, and quantized GGUF models out of the box — all free/local, no API
key. `app/generation/llm_client.py` talks to it over HTTP so swapping to a
direct llama.cpp binding later doesn't touch any other module.
