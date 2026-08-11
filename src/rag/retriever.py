from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.config import settings

class VectorStoreManager:
    """
    Manages loading and querying the FAISS vector store.
    Supports similarity search, Maximal Marginal Relevance (MMR), and document metadata extraction.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        embedding_model_name: Optional[str] = None
    ):
        self.db_path = Path(db_path or settings.DB_FAISS_PATH)
        self.embedding_model_name = embedding_model_name or settings.EMBEDDING_MODEL_NAME
        self._vector_store: Optional[FAISS] = None

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Loads embedding model.
        """
        return HuggingFaceEmbeddings(model_name=self.embedding_model_name)

    def load_vector_store(self) -> FAISS:
        """
        Loads FAISS vector store from local filesystem.
        """
        if self._vector_store is not None:
            return self._vector_store

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Vector store not found at {self.db_path}. Run ingestion script create_memory_for_llm.py first."
            )

        embeddings = self.get_embeddings()
        self._vector_store = FAISS.load_local(
            str(self.db_path),
            embeddings,
            allow_dangerous_deserialization=True
        )
        return self._vector_store

    def get_retriever(
        self,
        search_type: str = "similarity",
        k: int = 4,
        fetch_k: int = 12
    ):
        """
        Returns configured LangChain retriever interface.
        """
        vector_db = self.load_vector_store()
        if search_type == "mmr":
            return vector_db.as_retriever(
                search_type="mmr",
                search_kwargs={"k": k, "fetch_k": fetch_k}
            )
        return vector_db.as_retriever(
            search_kwargs={"k": k}
        )

    def search_with_scores(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Performs similarity search with relevance scores and returns structured metadata.
        """
        vector_db = self.load_vector_store()
        results = vector_db.similarity_search_with_score(query, k=k)
        
        formatted_docs = []
        for doc, score in results:
            source_path = doc.metadata.get("source", "Unknown Document")
            filename = Path(source_path).name if source_path != "Unknown Document" else "Medical Index"
            page = doc.metadata.get("page", doc.metadata.get("page_number", "N/A"))
            
            # Lower score in FAISS L2 distance indicates higher similarity
            formatted_docs.append({
                "content": doc.page_content,
                "source": filename,
                "full_path": source_path,
                "page": page + 1 if isinstance(page, int) else page,
                "distance_score": round(float(score), 4)
            })
            
        return formatted_docs
