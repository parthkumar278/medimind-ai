import pytest
from pathlib import Path
from src.config import settings
from src.rag.retriever import VectorStoreManager

def test_vectorstore_persistence_exists():
    db_path = settings.DB_FAISS_PATH
    assert db_path.exists(), f"FAISS index folder does not exist at {db_path}"

def test_similarity_search_retrieval():
    manager = VectorStoreManager()
    docs = manager.search_with_scores("migraine headache treatment", k=2)
    assert len(docs) > 0, "No documents retrieved from FAISS"
    first_doc = docs[0]
    assert "content" in first_doc
    assert "source" in first_doc
    assert "page" in first_doc
    assert "distance_score" in first_doc
