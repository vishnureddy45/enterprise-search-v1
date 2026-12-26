from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class Settings(BaseSettings):
    """Runtime configuration. Secrets are loaded only from the environment."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    corpus_dir: Path = Field(
        default=DATA_DIR / "generated_data" / "sources",
        validation_alias="CORPUS_DIR",
    )
    questions_file: Path = Field(
        default=DATA_DIR / "questions.jsonl",
        validation_alias="QUESTIONS_FILE",
    )
    cache_dir: Path = REPO_ROOT / ".cache" / "enterprise_search"

    # --- Paid providers (disabled; uncomment and set keys to re-enable) --------
    # openai_api_key / cohere_api_key are still read from the environment so the
    # paid implementations in embeddings.py, rerank.py and generation.py can be
    # switched back on without code changes.
    # embedding_model = "text-embedding-3-large"  # OpenAI, 3072 dims
    # embedding_dimensions = 3072
    # rerank_model = "rerank-v4.0-pro"             # Cohere Rerank 4.0 Pro
    # generation_model = "gpt-4.1-mini"            # OpenAI
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "LLM_API_KEY"),
    )
    cohere_api_key: SecretStr | None = Field(
        default=None, validation_alias="COHERE_API_KEY"
    )

    # --- Free / open-source defaults ------------------------------------------
    # Local embeddings and reranking run on CPU via fastembed (ONNX); no key.
    embedding_model: str = Field(
        default="BAAI/bge-base-en-v1.5", validation_alias="EMBEDDING_MODEL"
    )
    embedding_dimensions: int = Field(
        default=768, validation_alias="EMBEDDING_DIMENSIONS"
    )
    rerank_model: str = Field(
        default="Xenova/ms-marco-MiniLM-L-6-v2", validation_alias="RERANK_MODEL"
    )
    # Generation uses a local LLM served by Ollama's OpenAI-compatible endpoint.
    # llama3.1:8b has an 8k context that holds the multi-chunk citation prompt.
    # Smaller models (e.g. qwen3:4b, 4k default context) need a Modelfile with a
    # larger `num_ctx`, since Ollama's OpenAI endpoint ignores per-request num_ctx.
    generation_model: str = Field(
        default="llama3.1:8b", validation_alias="GENERATION_MODEL"
    )
    generation_base_url: str = Field(
        default="http://localhost:11434/v1", validation_alias="GENERATION_BASE_URL"
    )
    generation_api_key: str = Field(
        default="ollama", validation_alias="GENERATION_API_KEY"
    )
    # Ollama's default context is small (often 4096). The citation prompt packs
    # several chunks, so request a larger window. Set 0 for hosted OpenAI, which
    # rejects this Ollama-specific option.
    generation_num_ctx: int = Field(
        default=8192, validation_alias="GENERATION_NUM_CTX"
    )
    generation_max_tokens: int = Field(
        default=1024, validation_alias="GENERATION_MAX_TOKENS"
    )
    # Echo generated tokens to stderr so the CLI shows live progress.
    generation_stream: bool = Field(
        default=True, validation_alias="GENERATION_STREAM"
    )

    qdrant_url: str = Field(
        default="http://localhost:6333", validation_alias="QDRANT_URL"
    )
    # Set QDRANT_PATH to run Qdrant embedded on disk (no server/Docker needed).
    # When set it takes precedence over QDRANT_URL. Single-process access only;
    # use the server (QDRANT_URL) for concurrent indexing and serving.
    qdrant_path: str | None = Field(default=None, validation_alias="QDRANT_PATH")
    qdrant_api_key: SecretStr | None = Field(
        default=None, validation_alias="QDRANT_API_KEY"
    )
    qdrant_collection: str = Field(
        default="enterprise_search_v1", validation_alias="QDRANT_COLLECTION"
    )

    dense_candidates: int = 60
    sparse_candidates: int = 60
    fused_candidates: int = 40
    rerank_top_n: int = 12
    answer_context_chunks: int = 5
    # Drop context chunks once the rerank score falls this far below the top
    # chunk, so irrelevant distractors do not pollute the prompt.
    context_score_gap: float = 3.0
    # Refuse to answer when the best rerank score is below this floor (nothing
    # relevant retrieved). Conservative so genuine but weak matches still answer.
    relevance_floor: float = -8.0
    max_chunks_per_document: int = 3
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    arize_otlp_endpoint: str | None = Field(
        default=None, validation_alias="ARIZE_OTLP_ENDPOINT"
    )
    arize_api_key: SecretStr | None = Field(
        default=None, validation_alias="ARIZE_API_KEY"
    )
    arize_space_id: str | None = Field(
        default=None, validation_alias="ARIZE_SPACE_ID"
    )

    @property
    def uuid_index_path(self) -> Path:
        return self.corpus_dir.parent / "uuid_index.json"

    @property
    def sparse_stats_path(self) -> Path:
        return self.cache_dir / "sparse_stats.json"

    @property
    def embedding_cache_path(self) -> Path:
        return self.cache_dir / "embeddings.sqlite3"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
