# MultimodalRAG

**Try it:** https://ask-a-document.vercel.app

Ask a document a question and get the answer from its text, its charts or its scanned pages, with the source shown.

It runs in two ways:

- **On your computer:** a FastAPI server with OpenCLIP, FAISS, DuckDB and a local LLM through Ollama. No paid API.
- **In a browser:** `frontend/` works with no server. It reads PDFs, reads text in pictures and searches inside the browser. A small Vercel function writes the answer if `GROQ_API_KEY` is set.

```
PDF, image or text
      |
pages with text --------> text chunks
pictures in the PDF ----> image + text read by OCR
scanned pages ----------> image + text read by OCR
      |
three searches: CLIP on text, CLIP on pictures, BM25 on all words
      |
rank fusion -> evidence -> grounded answer with checked citations
```

## 1. Why

A plain text search misses anything in a chart or a scan. The sample report in `frontend/sample` shows it: the repair cost is only on a scanned page, and the busiest month is only in a chart.

## 2. Architecture

| Layer | Component | Location |
|---|---|---|
| Ingestion | PDF/TXT/MD/image parsing, chunking, captioning/OCR | `app/ingestion/` |
| Embeddings | OpenCLIP (ViT-B-32, laion2b) — shared text/image space | `app/embeddings/` |
| Vector search | FAISS (`IndexFlatIP`, one index per modality) | `app/retrieval/faiss_index.py` |
| Metadata store | DuckDB — every FAISS row traces to one chunk row | `app/database/` |
| Retrieval | query -> embedding -> FAISS -> DuckDB join | `app/retrieval/retriever.py` |
| Keyword search | BM25 over page text, OCR text and captions | `app/retrieval/keyword.py` |
| Fusion | reciprocal rank fusion of the three lists, duplicates removed | `app/ranking/reranker.py` |
| Generation | Prompted, grounded local LLM via Ollama | `app/generation/` |
| API | FastAPI (`/ingest /search /query /images /monitoring /health /stats`) | `app/api/` |
| Web page | plain HTML and JavaScript; uses the server if there is one, else runs in the browser | `frontend/` |
| Monitoring | Retrieval, generation and drift numbers as JSON | `app/monitoring/` |
| Evaluation | COCO-subset retrieval benchmark + ablation study | `evaluation/` |

See [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) for the *why* behind
the image representation strategy, the ranking method, the drift-detection
method, and the benchmark dataset choice.

## 3. Hardware

Developed against: NVIDIA RTX 3050 Laptop GPU (4GB VRAM), 16GB RAM, Windows,
Docker Desktop. All default models (OpenCLIP ViT-B-32, BLIP-base captioning,
Llama 3.2 3B / Qwen2.5 for generation) fit this budget. See
[Benchmark results](#13-benchmark--performance-results) for measured latency on
this hardware.

## 4. Installation (local)

Requires Python 3.11+, [Ollama](https://ollama.com), and (optionally) Tesseract
OCR on PATH.

```bash
python -m venv .venv
.venv/Scripts/activate        # .venv\Scripts\Activate.ps1 on PowerShell
pip install -r requirements.txt

ollama pull llama3.2:3b       # primary local generation model
ollama pull qwen2.5:latest    # fallback (used if the primary isn't pulled)
ollama serve                  # if not already running as a service
```

Copy `.env.example` to `.env` to override any default (model names, ports,
chunk size, etc.).

## 5. Local execution

```bash
python -m app.ingest --path data/raw          # ingest a file or directory
python -m app.api                              # web page and API on :8000
```

Open `http://localhost:8000` for the page, or `http://localhost:8000/docs` for the API docs.

## 6. Docker execution

```bash
docker compose up --build
```

Starts `ollama` (the model runtime) and `api` (the page and API on :8000). The Docker image uses CPU-only PyTorch by
default for portability — see `docker/Dockerfile` and the comment in
`requirements-docker.txt` for enabling GPU passthrough via the NVIDIA
Container Toolkit. After first start, pull a model into the running Ollama
container: `docker exec -it <ollama-container> ollama pull llama3.2:3b`.

## 7. Dataset preparation (for evaluation)

```bash
python -m evaluation.datasets.download_coco_subset --n-images 200
```

Downloads a reproducible subset of MS-COCO val2017 (images + captions) by
direct per-image URL — see [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)
for licensing/provenance. Not committed to git (`.gitignore`d); rerun to
reproduce.

## 8. Ingestion

```bash
python -m app.ingest --path data/raw/some_document.pdf
python -m app.ingest --path data/raw/                # ingests every supported file recursively
```

Supported formats: `.pdf .txt .md .jpg .jpeg .png`. PDFs keep page numbers. Pictures
inside a PDF and pages with no text layer are extracted and indexed too; images get a CLIP embedding plus a generated caption and OCR
text (both optional, `ENABLE_CAPTIONING` / `ENABLE_OCR` in `.env`).

## 9. Index creation / rebuild

Ingestion updates the FAISS indexes incrementally. To rebuild both indexes
from scratch (re-embedding everything already recorded in DuckDB — the
reproducibility guarantee: FAISS holds no information that isn't also in
DuckDB):

```bash
python -m app.index
```

## 10. API usage

```
POST /ingest   multipart file upload -> ingest one file
POST /search   {"query_text": "...", "top_k": 10, "rerank_top_k": 5} -> ranked evidence
POST /query    {"query": "..."} -> grounded answer + evidence
GET  /health   liveness + Ollama reachability + embedding device
GET  /stats    document/chunk/vector counts
```

Full request/response schemas: `http://localhost:8000/docs`.

## 11. Web page

`http://localhost:8000` once the server runs. Ask a question, or add a file.

To publish the browser-only version, create a Vercel project with `frontend` as its root directory. Set `GROQ_API_KEY` there for written answers; without it the page shows the matching evidence only. Files stay on the visitor's device. The question and the matching text are sent for an answer.

## 12. Evaluation

```bash
python -m app.evaluate                 # retrieval benchmark (plain CLIP, old reranker, rank fusion)
python -m app.evaluate --ablation      # + Experiment C (full pipeline w/ generation)
```

Computes NDCG@5, MRR, Recall@5, Recall@10, Precision@5, and retrieval latency
for real text->image and image->text queries against the COCO subset. Results
are written to `evaluation/results/*.json` — see below for the latest run.

## 13. Benchmark & performance results

**These numbers are from before rank fusion.** "Reranked" is the original weighted sum, which scored slightly worse than plain CLIP and has been replaced. Fusion has not been benchmarked yet: run `python -m evaluation.ablation` on a machine with the models. The set is also easy (one picture out of 200), so Recall@10 of 1.0 says little about harder collections.

### Benchmark Metrics (COCO 200-image dataset, CUDA RTX 3050 GPU)

#### 1. Retrieval Performance

| Task | Configuration | MRR | Recall@5 | Recall@10 | NDCG@10 | Latency (ms) |
|---|---|---|---|---|---|---|
| **Text $\rightarrow$ Image** | Baseline (CLIP + FAISS) | **0.849** | **0.985** | **1.000** | **0.887** | **27.3 ms** |
| **Text $\rightarrow$ Image** | Reranked (CLIP + Lexical + Modality) | 0.843 | 0.980 | **1.000** | 0.882 | 29.1 ms |
| **Image $\rightarrow$ Text** | Reranked | **0.855** | 0.970 | 0.990 | 0.889 | 73.1 ms |

#### 2. Ablation Study & Grounded Generation

| Experiment | Configuration | Metrics |
|---|---|---|
| **Exp A** | CLIP + FAISS Baseline | MRR: 0.849, Recall@10: 1.000, NDCG@10: 0.887, Latency: 27.3 ms |
| **Exp B** | CLIP + FAISS + Reranker | MRR: 0.843, Recall@10: 1.000, NDCG@10: 0.882, Latency: 29.1 ms |
| **Exp C** | Full Pipeline (Retrieval + Grounded LLM) | The LLM returned an answer 100% of the time and included a citation 80% of the time. Whether the answers were right was not measured, Avg Latency: 14.7s |

## 14. Hardware requirements (summary)

- Minimum: CPU-only, 8GB RAM — everything runs, generation is slower.
- Recommended (as developed): 4GB+ VRAM GPU, 16GB RAM.
- Disk: ~10GB for models + dependencies, plus whatever you ingest.

## 15. Monitoring

`GET /monitoring` returns query counts and latency (average, p50, p95), generation successes
and failures, and embedding drift, read from DuckDB and the FAISS index.

## 16. Drift detection

Per-dimension KS test between a reference and current sample of text
embeddings, reduced to `drift_fraction` (share of dimensions that drifted) plus
a centroid cosine-shift signal. Alerts when `drift_fraction >= 10%`. See
`app/monitoring/drift.py` and [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md#drift-detection-method)
for the method rationale. This detects drift; it does not auto-remediate it.

## 17. Limitations

- CLIP retrieval is similarity-based, not detailed visual reasoning — the
  system compensates with generated captions/OCR, not true scene understanding.
- Rank fusion always lets the best picture and the best text through, even when one of them is irrelevant.
- Citations are checked to exist, not to support the sentence they follow.
- OCR makes mistakes, mostly on charts and handwriting. The page shows the picture so it can be checked.
- The browser version uses a different CLIP model (OpenAI ViT-B/32, 8-bit) and no captions, so its picture search differs from the server's.
- Generation quality (faithfulness/relevance) is only lightly evaluated
  (citation-presence rate in Experiment C) — no human eval or LLM-judge pass.
- Drift detection has no automated remediation.
- Exact FAISS search (`IndexFlatIP`) doesn't scale to millions of vectors —
  fine at this project's scale, would need an ANN index beyond that.
- MLflow/Prometheus/Grafana were intentionally left out (monitoring is
  DuckDB-native) per the "no unnecessary services" guidance in the
  project brief; wiring MLflow onto the evaluation harness is straightforward
  future work if experiment tracking across many runs becomes necessary.

## 18. Troubleshooting

- **`GenerationError: Cannot reach Ollama`** — run `ollama serve`, and confirm
  `ollama list` shows `llama3.2:3b` (or set `LLM_MODEL`/`LLM_FALLBACK_MODEL` in
  `.env` to a model you have pulled).
- **CUDA not detected** — the system still works on CPU (slower); check with
  `python -m scripts.check_environment`.
- **OCR text always empty** — confirm `tesseract` is on PATH (`tesseract
  --version`); OCR is skipped silently if it's missing (`ENABLE_OCR=false` to
  disable it explicitly).
- **Docker `api` can't reach Ollama** — the compose file points `OLLAMA_HOST`
  at the `ollama` service; pull a model into that container (see section 6).

## 19. Future work

- Learned reranker (on top of rank fusion, once enough
  query/relevance data exists to train one).
- Approximate FAISS index (IVF/HNSW) if the corpus grows past ~100k chunks.
- LLM-judge or human-annotated relevance/faithfulness evaluation.
- MLflow experiment tracking across benchmark runs.
- Automated drift remediation (scheduled re-embedding / index rebuild).

## 20. Repository layout

```
app/            FastAPI backend, ingestion, embeddings, retrieval, ranking,
                generation, monitoring, database, config, CLI entry points
frontend/       web page (also deployable on its own)
evaluation/     dataset download, metrics, retrieval benchmark, ablation study
tests/          pytest suite (unit + integration + end-to-end)
docker/         Dockerfile
docs/           design-decision writeups
data/, storage/ ingested files / FAISS + DuckDB artifacts (gitignored)
```
