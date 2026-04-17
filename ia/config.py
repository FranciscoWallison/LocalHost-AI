from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path("F:/projetos/Ia_local")


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_prefix="IA_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_timeout: int = 120

    # Modelos por domínio
    # Para usar Devstral-2 como modelo de código (modo híbrido GPU+CPU):
    #   IA_MODEL_CODE=devstral-2  no .env  (mais lento, mas melhor para tarefas complexas)
    model_code: str = "qwen2.5-coder:7b-instruct-q5_K_M"
    model_code_agent: str = "devstral-2"          # modelo para tarefas de agente complexas
    model_general: str = "llama3.1:8b-instruct-q5_K_M"
    model_security: str = "deepseek-r1:7b"
    model_arch: str = "deepseek-r1:7b"
    model_devops: str = "qwen2.5-coder:7b-instruct-q5_K_M"
    model_embed: str = "nomic-embed-text:v1.5"
    model_fast: str = "phi4-mini"

    # Paths
    base_dir: Path = BASE_DIR
    chroma_path: Path = BASE_DIR / "data" / "chroma_db"
    sessions_path: Path = BASE_DIR / "data" / "sessions"

    # RAG
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 150
    rag_top_k: int = 5

    # TurboQuant / Compressor
    turbo_profile: str = "balanced"       # turbo | balanced | quality
    compressor_max_chars: int = 15_000    # máximo de chars por bloco de código enviado ao LLM
    compressor_strip_comments: bool = False  # False = preserva comentários por padrão
    cache_ttl_seconds: int = 86_400       # TTL do QueryCache (24h)


config = Config()
