#!/usr/bin/env bash
# Turnkey local demo: build a small benchmark index (gold docs + distractors),
# ask one question, and run a short evaluation. Requires only a running Ollama
# with llama3.1:8b. Qdrant runs embedded on disk (no server/Docker needed).
set -euo pipefail
cd "$(dirname "$0")/.."

export QDRANT_PATH="${QDRANT_PATH:-$PWD/.cache/qdrant_demo}"
QUESTIONS="${QUESTIONS:-20}"
DISTRACTORS="${DISTRACTORS:-500}"

if [ -d .venv ]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi

echo ">> Building benchmark index (first $QUESTIONS questions + $DISTRACTORS distractors)"
enterprise-search index-benchmark --question-limit "$QUESTIONS" --distractors "$DISTRACTORS"

echo ">> One example question (full generation with citations)"
enterprise-search ask "What is the FP8/INT8 regression triage process?"

echo ">> Fast retrieval evaluation (recall/precision + latency, no LLM)"
enterprise-search benchmark --limit "$QUESTIONS" --retrieval-only

echo
echo ">> Done. Retrieval eval: artifacts/evaluation.json"
echo "   For slow full-generation scoring on a sample, run:"
echo "     enterprise-search benchmark --limit 5"
