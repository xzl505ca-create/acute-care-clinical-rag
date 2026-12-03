from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Acute Care Clinical RAG Engine"
    APP_NAME: str = "Acute Care Clinical RAG Engine"
    VERSION: str = "1.0.0"
    TOP_K: int = 8
    EMBEDDING_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
    CHROMA_PERSIST_DIR: str = "./chroma_db"

    # LLM Provider Switch: "ollama", "groq", "openai", or "vllm"
    LLM_PROVIDER: str = "groq"

    # Local Ollama Settings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # Cloud Groq Settings
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    # OpenAI / RunPod vLLM Settings
    OPENAI_API_KEY: Optional[str] = None
    VLLM_BASE_URL: Optional[str] = None
    VLLM_MODEL: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()