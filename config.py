from functools import lru_cache
from pathlib import Path
from pydantic import Field
from typing import ClassVar
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=[".env", BASE_DIR / ".env"],
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    BASE_DIR: ClassVar[Path] = BASE_DIR
 
    GROQ_API_KEY: str = Field(...)
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_TEMPERATURE: float = 0.7
    GROQ_MAX_TOKENS: int = 1024

    EMBEDDING_MODEL: str = "sbert"
    EMBEDDING_DIMENSION: int = 384

    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    CHROMA_COLLECTION_NAME: str = "documents"
    CHROMA_PERSIST_DIR: Path = BASE_DIR / "chroma_db"

    DOCS_DIR: Path = BASE_DIR / "pre_processing" / "documents"
    LOGS_DIR: Path = BASE_DIR / "logs"
    METADATA_DIR: Path = BASE_DIR / "metadata"

    CORS_ORIGINS: list[str] = ["*"]
    RETRIEVAL_TOP_K: int = 5

    LOG_LEVEL: str = "INFO"

    def model_post_init(self, __context):
        """Creates needed dict after initialiazatio."""
        for directory in [self.DOCS_DIR, self.LOGS_DIR, self.METADATA_DIR, self.CHROMA_PERSIST_DIR]:
            directory.mkdir(parents=True, exist_ok=True)

@lru_cache()
def get_settings() -> Settings:
    return Settings() # type: ignore

settings = get_settings()