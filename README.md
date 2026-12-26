# Enterprise Search

Ask questions about your company's internal documents and get an answer where **every sentence is backed by a citation** to the document it came from. It searches ~500,000 synthetic enterprise documents (Slack, email, Confluence, Jira, Linear, GitHub, Drive, HubSpot, meeting transcripts), finds the right passages, and refuses to answer when it has no evidence instead of guessing.

It runs **100% free and local** — no API keys, no cloud account. A paid cloud stack (OpenAI / Cohere) is wired in and optional.

> New here? Open the visual overview: [`docs/overview.html`](docs/overview.html) (executive + technical, one page). Deep dive: [`docs/architecture.html`](docs/architecture.html).

---

## Contents

1. [What it does](#1-what-it-does)
2. [How it works (the mental model)](#2-how-it-works-the-mental-model)
3. [Prerequisites](#3-prerequisites)
4. [Quick start (5 steps)](#4-quick-start-5-steps)
5. [The workflow, explained](#5-the-workflow-explained)
6. [Command reference](#6-command-reference)
7. [Configuration](#7-configuration)
8. [Evaluation](#8-evaluation)
9. [Deployment](#9-deployment)
10. [Troubleshooting](#10-troubleshooting)
11. [Project structure](#11-project-structure)
12. [Attribution](#12-attribution)

---

## 1. What it does

You ask a question in plain English. The system:

1. **Searches** the document index two ways at once — by *meaning* (semantic) and by *exact keywords* (for IDs, codenames, metric names).
2. **Reranks** the candidates so the most relevant passages rise to the top.
3. **Checks confidence** — if nothing relevant was found, it says *"not enough evidence"* instead of making something up.
4. **Answers** using a language model that must cite the exact documents it used. Any made-up citation is rejected.

You get back the answer, the citations (document + title + excerpt), and a timing breakdown.

**Default model stack — all free and local:**

| Stage | What runs (free, local) | Paid alternative (optional) |
|---|---|---|
| Semantic embeddings | `BAAI/bge-base-en-v1.5` (768-dim) via fastembed | OpenAI `text-embedding-3-large` |
| Keyword search | built-in BM25 | — |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder via fastembed | Cohere Rerank 4.0 Pro |
| Answer generation | `llama3.1:8b` via Ollama | OpenAI `gpt-4.1-mini` |
| Vector database | Qdrant (embedded on-disk, or server) | Qdrant Cloud |

---

## 2. How it works (the mental model)

There are two phases. **Indexing** happens once (offline); **asking** happens every query (online).

```text
INDEXING (one time)                        ASKING (every question)
─────────────────────                      ────────────────────────
source documents                           your question
      │                                           │
   split into chunks                        embed (meaning + keywords)
      │                                           │
   embed each chunk                          search Qdrant (both ways)
   (meaning + keywords)                            │
      │                                        fuse + rerank
   store in Qdrant  ───────────────────▶     confidence gate (refuse if weak)
                                                   │
                                             LLM writes cited answer
                                                   │
                                             validate citations → return
```

Remember the query path as **Ask → Find → Rank → Gate → Ground → Cite**.

---

## 3. Prerequisites

You need three things. Only the first is required to run the offline parts; all three are needed to get a full answer.

### a) Python 3.10 or newer  *(required)*

Check your version:
```bash
python3 --version
```
If it's older than 3.10 (macOS often ships 3.9), use a 3.10+ interpreter. For example, with Anaconda:
```bash
/path/to/python3.10 -m venv .venv      # e.g. ~/anaconda3/bin/python3.10
```
Or install Python 3.11+ from [python.org](https://www.python.org/downloads/) or Homebrew (`brew install python@3.11`).

### b) Ollama  *(required to generate answers)*

Ollama runs the language model locally. Without it you can still index and run retrieval-only evaluation, but `ask` won't produce a written answer.

1. Install from [ollama.com](https://ollama.com) (or `brew install ollama` on macOS).
2. Pull the model (one time, ~4.7 GB download):
   ```bash
   ollama pull llama3.1:8b
   ```
3. Make sure it's running — the app talks to `http://localhost:11434`.

### c) A vector database — Qdrant  *(required to search)*

Two choices:

- **Easiest (no Docker):** none to install. Set `QDRANT_PATH` and Qdrant runs *embedded* on disk, inside the app. Good for one user at a time / demos.
- **Server (concurrent use, larger data):** run Qdrant via Docker:
  ```bash
  docker compose up -d qdrant
  ```

### Also good to know

- **No API keys are required.** The embedding and rerank models download automatically from Hugging Face on first use (~70–280 MB total, one time) and then run on CPU.
- **Hardware:** works on a laptop CPU. Answer generation with `llama3.1:8b` on CPU takes roughly 10–90 seconds per question (retrieval itself is ~2–3 s). A machine with more RAM / a GPU is faster.
- **Disk:** the code is ~1 MB; models cache a few hundred MB; the full corpus (if you index it all) is ~3.6 GB and is *not* stored in git.

---

## 4. Quick start (5 steps)

This gets you a real cited answer using the no-Docker embedded database. Assumes Ollama is installed with `llama3.1:8b` pulled (see prerequisites).

```bash
# 1. Go into the project and create a Python 3.10+ virtual environment
cd enterprise-search
python3 -m venv .venv            # use a 3.10+ python; see prerequisites if yours is older
source .venv/bin/activate

# 2. Install the project
pip install -e '.[dev]'

# 3. Use the embedded (no-server) vector database for this session
export QDRANT_PATH="$PWD/.cache/qdrant_bench"

# 4. Build a small, meaningful index (gold answer docs + distractors).
#    First run downloads the embedding model (~90 MB). Takes a few minutes.
enterprise-search index-benchmark --question-limit 20 --distractors 500

# 5. Ask a question — the answer streams in live
enterprise-search ask "How long is contractor access valid by default before it expires?"
```

Expected answer: *"Contractor access is valid for 30 days by default before it expires."* with a citation to the entitlements playbook.

**Even faster, one command:** `./scripts/demo.sh` runs steps 4–5 plus a quick evaluation.

**Want to skip the LLM wait?** Measure retrieval only (seconds, no generation):
```bash
enterprise-search benchmark --limit 20 --retrieval-only
```

---

## 5. The workflow, explained

Four stages. Each command tells you what it did.

### Stage 1 — Setup (once)
Create the virtual environment and install (`pip install -e '.[dev]'`). This also gives you the `enterprise-search` command. You can sanity-check the data with **no models and no services**:
```bash
enterprise-search inspect-corpus --limit 1000    # loads + chunks 1,000 docs, prints stats
pytest                                            # 36 offline tests, no network
```

### Stage 2 — Index (build the searchable database)
Turn documents into searchable vectors. Pick one:

- **Benchmark index** (recommended to start) — indexes exactly the documents the benchmark questions need, plus distractors. Fast and meaningful:
  ```bash
  enterprise-search index-benchmark --question-limit 20 --distractors 500
  ```
- **General index** — index a slice or the whole corpus (needs `data/generated_data/`):
  ```bash
  enterprise-search fit-sparse --limit 1000          # build keyword statistics
  enterprise-search index --limit 1000 --recreate    # embed + store 1,000 docs
  ```

Indexing is **resumable and idempotent** — chunk IDs are deterministic and embeddings are cached, so re-running doesn't redo work. `--recreate` wipes just this collection first.

### Stage 3 — Ask (get answers)
```bash
enterprise-search ask "What are the multipart upload size limits?"
```
Tokens stream to your screen as the model writes, then the full JSON (answer + citations + latency) prints. For many questions, run the API server so models stay warm (below).

### Stage 4 — Evaluate (measure quality)
```bash
enterprise-search benchmark --limit 20 --retrieval-only   # recall/precision + latency, fast
enterprise-search benchmark --limit 20                    # full answers for factuality scoring, slow
```
Results go to `artifacts/` and the metrics print to screen. See [Evaluation](#8-evaluation).

---

## 6. Command reference

| Command | What it does | Needs |
|---|---|---|
| `inspect-corpus --limit N` | Load + chunk N docs, print stats | corpus files |
| `fit-sparse [--limit N] [--source X]` | Build BM25 keyword statistics | corpus files |
| `index [--limit N] [--source X] [--recreate]` | Embed + store docs in Qdrant | corpus, Qdrant |
| `index-benchmark --question-limit N --distractors M` | Index gold docs + distractors for evaluation | corpus, Qdrant |
| `ask "question" [--source X]` | Retrieve + generate a cited answer | Qdrant, Ollama |
| `benchmark --limit N [--retrieval-only]` | Score recall/precision + latency (and answers) | Qdrant (+ Ollama unless retrieval-only) |
| `serve [--host --port --reload]` | Start the FastAPI server | Qdrant, Ollama |

Run any command with `--help` for all options.

### Using the API instead of the CLI
Starting the server keeps the models loaded (faster for repeated questions):
```bash
enterprise-search serve
# in another terminal:
curl -s localhost:8080/v1/ask -H 'content-type: application/json' \
  -d '{"question":"What are the multipart upload size limits?"}'
```
Endpoints: `GET /health` (process up), `GET /ready` (index + deps ready), `POST /v1/ask` (answer + citations).

---

## 7. Configuration

Copy the template and edit if needed — the defaults already work for the free local stack:
```bash
cp .env.example .env
```

Most-used settings (all optional; sensible defaults):

| Variable | Default | Meaning |
|---|---|---|
| `QDRANT_PATH` | *(unset)* | Set a folder path to run Qdrant embedded (no server). Overrides `QDRANT_URL`. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server address (Docker or Cloud). |
| `GENERATION_MODEL` | `llama3.1:8b` | Ollama model used to write answers. |
| `GENERATION_BASE_URL` | `http://localhost:11434/v1` | Where Ollama is. |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `BAAI/bge-base-en-v1.5` / `768` | Semantic embedding model. |
| `answer_context_chunks` | `5` | How many passages the LLM sees (fewer = more focused). |
| `relevance_floor` | `-8.0` | Below this rerank score, refuse to answer. |

No secrets live in the code; API keys (if you use the paid stack) come only from the environment / `.env`, which is git-ignored.

---

## 8. Evaluation

Evaluation is split by cost:

- **Retrieval metrics are fast** (seconds) — they only need which documents were retrieved. Use `--retrieval-only`.
- **Answer metrics are slow** — they need the CPU LLM, so run on a small sample.

```bash
export QDRANT_PATH="$PWD/.cache/qdrant_bench"
enterprise-search index-benchmark --question-limit 20 --distractors 500
enterprise-search benchmark --limit 20 --retrieval-only
```

**Measured (20 questions, gold + 500 distractors, local stack)** — committed in [`docs/results/`](docs/results/):

| Metric | Value |
|---|---|
| Context recall | 1.00 |
| Context precision | 0.13 |
| Latency P50 / P95 / P99 | 2.25 s / 3.20 s / 4.10 s |

How to read these: **recall 1.00** means retrieval + rerank surface the correct document for every question (optimistic vs. the full corpus because the distractor pool is small). **Precision 0.13** is expected — the system returns ~12 candidates for mostly single-answer questions. **Latency** is dominated by the CPU cross-encoder.

For answer correctness/completeness, run the benchmark's official judge (in the reference repo) on the generated `artifacts/answers.jsonl`.

---

## 9. Deployment

| Mode | How | When |
|---|---|---|
| **Local, no Docker** | `export QDRANT_PATH=...` + Ollama | Development, demos, single user |
| **Docker Compose** | `docker compose up --build` (Qdrant + Ollama + API) | Full local stack |
| **Cloud Run** | stateless API container + Qdrant Cloud | Production, scaling |

Cloud Run example (API only; Qdrant lives in Qdrant Cloud, keys in Secret Manager):
```bash
gcloud run deploy enterprise-search --source . --region us-central1 \
  --set-env-vars QDRANT_URL=https://YOUR-CLUSTER,QDRANT_COLLECTION=enterprise_search_v1 \
  --set-secrets OPENAI_API_KEY=openai-api-key:latest,COHERE_API_KEY=cohere-api-key:latest
```
Optional tracing: set `ARIZE_OTLP_ENDPOINT`, `ARIZE_API_KEY`, `ARIZE_SPACE_ID`. The app works fine without them.

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pip install` fails: *"requires a different Python"* | Your Python is < 3.10. Create the venv with a 3.10+ interpreter (see prerequisites). |
| `ask` prints nothing for a while | Normal — the CPU LLM is generating (10–90 s). Tokens stream to the screen as it writes. Use `--retrieval-only` benchmarking to avoid the wait. |
| First `ask`/`index` is slow | One-time model downloads (~70–280 MB). Subsequent runs are faster. |
| `ask`/`serve` hangs or errors on the database | Embedded Qdrant (`QDRANT_PATH`) allows **one process at a time**. Don't run `serve` and a CLI `ask` against the same path simultaneously; use the Qdrant server for concurrency. |
| Answer is off-topic or rambling | Usually too many weak chunks for a small model. Defaults already trim context (`answer_context_chunks=5`); lower it further or use the paid generation model for hard semantic questions. |
| "Insufficient evidence" on a question you expected answered | The gold document isn't in your index. Rebuild with a larger `--question-limit`, or index more of the corpus. |
| Connection refused to `:11434` | Ollama isn't running, or the model isn't pulled (`ollama pull llama3.1:8b`). |
| Connection refused to `:6333` | Qdrant server isn't up (`docker compose up -d qdrant`), or use embedded mode via `QDRANT_PATH`. |

---

## 11. Project structure

```text
enterprise-search/
├── enterprise_search/        # the application
│   ├── config.py             # settings from env / .env
│   ├── corpus.py             # read source documents
│   ├── chunking.py           # split docs into citable chunks
│   ├── sparse.py             # BM25 keyword vectors
│   ├── embeddings.py         # semantic vectors (fastembed / OpenAI)
│   ├── vector_store.py       # Qdrant read/write
│   ├── rerank.py             # cross-encoder reranking
│   ├── retrieval.py          # search + fusion + rerank
│   ├── generation.py         # cited-answer generation + validation
│   ├── pipeline.py           # end-to-end ask()
│   ├── indexing.py           # build the index
│   ├── evaluation.py         # metrics
│   ├── dependencies.py       # wires everything together
│   ├── api.py / cli.py       # FastAPI + Typer entry points
│   └── telemetry.py          # optional Arize tracing
├── tests/                    # 36 offline tests (no network)
├── docs/
│   ├── overview.html         # start here (visual overview)
│   ├── architecture.html     # technical deep dive
│   ├── decisions/            # why each choice was made
│   └── results/              # committed benchmark results
├── data/                     # questions + (gitignored) corpus copy
├── scripts/demo.sh           # one-command demo
├── Dockerfile  docker-compose.yml
├── pyproject.toml  .env.example
```

---

## 12. Attribution

Built on [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), a synthetic "Redwood Inference" company dataset (MIT). Its license is preserved in `DATASET_LICENSE`. The original dataset-generation and official answer-evaluation code lives in the sibling `EnterpriseRAG-Bench-main/` reference folder and is used only as input; it is not required to run this application.
