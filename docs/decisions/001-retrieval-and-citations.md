# Retrieval, chunking, and citation decisions

Status: initial implementation, pending benchmark measurements once API keys are available.

## Goal

Answer company questions from roughly 500,000 noisy documents while returning a traceable document citation for every factual claim. EnterpriseRAG-Bench's 500 questions and expected document UUIDs are the fixed test set.

## Chunking

The index stores chunks rather than whole documents because long transcripts and wikis exceed embedding limits and whole-document embeddings blur unrelated sections. Chunks preserve paragraph, message, and structured-field boundaries. Every embedding includes the document title and source.

| Source | Target tokens | Overlap | Reason |
|---|---:|---:|---|
| Slack | 420 | 60 | Short conversational turns; limit topic mixing. |
| Gmail, HubSpot | 520 | 70 | Keep email paragraphs and account fields together. |
| GitHub, Jira, Linear | 620 | 80 | Keep issue context and decisions together. |
| Fireflies | 650 | 90 | Preserve nearby transcript turns. |
| Confluence, Drive | 760 | 100 | Longer coherent prose and headings. |

The overlap is intentionally modest. Large overlap inflates storage, latency, and duplicate results. Retrieval also caps chunks per document before reranking.

## Embeddings

The default dense model is `BAAI/bge-small-en-v1.5` (384 dims) served locally through fastembed (ONNX, CPU). It is free, needs no API key, and is a strong retrieval model for its size. fastembed applies BGE's query and passage instructions automatically, which matters for short-query-to-passage retrieval. The embedding cache is keyed by model, dimensions, and exact text so interrupted indexing resumes without recomputing.

The paid alternative, OpenAI `text-embedding-3-large` (3,072 dims), remains in `embeddings.py` as `OpenAIEmbedder` and is commented out in config. It is expected to improve recall on the hardest semantic questions; the benchmark should quantify that gap before anyone pays for it.

A future experiment should compare `bge-small` (384), `bge-base` (768), and `text-embedding-3-large`. Smaller vectors cut Qdrant memory and latency, so the smallest model whose recall is acceptable wins.

## Sparse and hybrid retrieval

The sparse side uses local BM25 weights with deterministic CRC32 feature hashing. It needs no second hosted model and keeps exact identifiers such as ticket IDs, metric names, and codenames. Hash collisions combine document frequencies, a deliberate memory/operability trade-off.

Qdrant stores named `dense` and `sparse` vectors on each chunk. Dense and sparse searches each fetch 60 candidates. Weighted reciprocal-rank fusion combines the rankings without trying to calibrate incomparable cosine and BM25 scores. A local cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` via fastembed) reranks the top 40 fused candidates and returns 12. Cohere Rerank 4.0 Pro remains available as the paid alternative (`CohereReranker`).

## Generation

The default generator is a local LLM served by Ollama through its OpenAI-compatible endpoint, so the whole pipeline runs free with no API key. Generation requests a JSON object and the schema is enforced after the call (see below), which keeps the prompt portable across Ollama, vLLM, and the OpenAI API. The same `OpenAICompatibleGenerator` drives the paid OpenAI path by changing `base_url` and the key.

Initial Qdrant choices:

- cosine distance for OpenAI embeddings;
- HNSW `m=16`, `ef_construct=128`;
- vectors and HNSW index on disk to fit a large corpus;
- payload keyword indexes on `doc_id` and `source`;
- deterministic point IDs for idempotent upserts.

These values are hypotheses, not claimed optima. The benchmark should compare dense-only, sparse-only, hybrid, hybrid plus reranking, and dimension/HNSW variants.

## Citation enforcement

The model never writes free-form prose directly. It returns a strict object containing atomic claims and citation IDs. Post-generation validation rejects:

1. a claim without a citation;
2. a citation that was not in the supplied context;
3. claims in an insufficient-evidence response;
4. a supported response with no claims.

The renderer adds `document_uuid#chunk-N` to every claim and returns source path, title, and excerpt as structured citation data. This guarantees citation presence and provenance. It does not guarantee entailment, which is why factuality evaluation remains necessary.

## Evaluation plan

Record metrics overall and by question type:

- document-level context recall and precision against `expected_doc_ids`;
- official benchmark correctness/completeness evaluation for generated answers;
- citation factuality, judged against cited excerpts;
- end-to-end P50, P95, and P99 latency.

Run the following ablations with the same question set: dense only, sparse only, hybrid RRF, hybrid plus rerank, chunk-size variants, and embedding dimensions. Store every config and report under `artifacts/`; change defaults only when the measured trade-off warrants it.

## Relationship to the benchmark repository

`EnterpriseRAG-Bench-main/` is read-only reference input. The corpus and `questions.jsonl` are copied into this repository's `data/` directory so the application is self-contained. The benchmark's official LLM-judged answer evaluation still runs from that reference repository, pointed at the `answers.jsonl` this app produces.
