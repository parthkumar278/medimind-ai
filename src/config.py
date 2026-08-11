import os
from pathlib import Path
from pydantic import BaseModel, Field

# Base Directory
BASE_DIR = Path(__file__).resolve().parent.parent

class AppConfig(BaseModel):
    # App Information
    APP_NAME: str = "MediMind AI"
    APP_VERSION: str = "2.0.0"
    DESCRIPTION: str = "Clinical-Grade Retrieval-Augmented Generation (RAG) System"
    
    # Path Configuration
    DATA_PATH: Path = BASE_DIR / "data"
    DB_FAISS_PATH: Path = BASE_DIR / "vectorstore" / "db_faiss"
    
    # Embedding Configuration
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Document Ingestion Settings
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    
    # Vector Search Parameters
    SEARCH_K: int = 4
    FETCH_K: int = 12
    SEARCH_TYPE: str = "similarity"  # 'similarity' or 'mmr'
    
    # LLM Settings
    DEFAULT_PROVIDER: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    DEFAULT_GROQ_MODEL: str = "llama-3.3-70b-versatile"
    DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
    DEFAULT_HF_MODEL: str = "mistralai/Mistral-7B-Instruct-v0.3"
    
    # API Keys
    GROQ_API_KEY: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    HF_TOKEN: str = Field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    OPENAI_API_KEY: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))

    class Config:
        arbitrary_types_allowed = True

settings = AppConfig()
