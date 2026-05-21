from functools import lru_cache
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "Production RAG API"
    DATA_DIR: str = "./data"
    UPLOAD_DIR: str = "./data/uploads"
    VECTOR_STORE_DIR: str = "./data/vectorstore"
    MEMORY_DB_PATH: str = "./data/memory.db"

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL: str = "llama3.2"
    # LLM_BASE_URL: str = "http://ollama:11434"
    LLM_BASE_URL: str = "http://127.0.0.1:11434"

    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 128
    TOP_K: int = 5

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()