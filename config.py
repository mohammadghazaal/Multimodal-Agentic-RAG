"""
Central configuration for the RAG system.

Everything that varies between machines/environments (API keys, model
names, paths, retrieval hyperparameters) lives here and is overridable
via a .env file OR environment variables. Nothing else in the codebase
should read os.environ directly -- import `settings` from this module.
"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- API keys (free tiers) -------------------------------------------------
    llama_cloud_api_key: str = ""   # LlamaParse (llamaindex.ai) free tier
    groq_api_key: str = ""          # Groq free tier for generation

    # CORS origins for the FastAPI frontend. Override via env var
    # CORS_ORIGINS='["http://localhost:5173","https://my-domain.com"]'
    cors_origins: list[str] = ["http://localhost:5173"]

    # --- Local model serving ----------------------------------------------------
    # In docker-compose, OLLAMA_BASE_URL is overridden to http://ollama:11434
    # because services find each other by service name on the compose network.
    ollama_base_url: str = "http://localhost:11434"
    embed_model: str = "bge-m3"                    # or "nomic-embed-text"
    embed_dim: int = 1024                            # 1024 for bge-m3, 768 for nomic
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # local, CPU/GPU, ~80MB

    # --- Generation --------------------------------------------------------------
    groq_model: str = "llama-3.3-70b-versatile"
    router_model: str = "llama-3.1-8b-instant"  # cheap/fast model for routing classification
    generation_temperature: float = 0.1
    max_output_tokens: int = 1024

    # --- Storage -------------------------------------------------------------------
    data_dir: Path = Path("data")
    raw_pdf_dir: Path = Path("data/raw_pdfs")
    parsed_md_dir: Path = Path("data/parsed_md")
    chroma_persist_dir: Path = Path("data/chroma_db")
    bm25_index_path: Path = Path("data/chroma_db/bm25_corpus.pkl")
    chroma_collection_name: str = "rag_chunks"

    # --- Chunking ------------------------------------------------------------------
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    semantic_breakpoint_percentile: int = 95

    # --- Retrieval -------------------------------------------------------------------
    top_k_vector: int = 15
    top_k_bm25: int = 15
    top_k_fused: int = 10       # candidates kept after RRF, before reranking
    top_k_final: int = 3
    min_rerank_score: float = -15.0  # final chunks sent to the LLM after reranking
    rrf_k: int = 60             # standard RRF damping constant

    # --- Observability ------------------------------------------------------------
    log_level: str = "INFO"
    # `json` for prod / aggregation, `console` for pretty local dev
    log_format: str = "json"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.raw_pdf_dir, self.parsed_md_dir, self.chroma_persist_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
