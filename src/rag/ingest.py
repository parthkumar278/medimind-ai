import os
from pathlib import Path
from typing import Optional, List
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.config import settings

class IngestionPipeline:
    """
    Ingestion pipeline that parses PDF medical literature, splits text recursively into semantic chunks with metadata preservation, and generates a persistent FAISS vector store.
    """
    
    def __init__(
        self,
        data_path: Optional[Path] = None,
        db_path: Optional[Path] = None,
        embedding_model_name: Optional[str] = None
    ):
        self.data_path = Path(data_path or settings.DATA_PATH)
        self.db_path = Path(db_path or settings.DB_FAISS_PATH)
        self.embedding_model_name = embedding_model_name or settings.EMBEDDING_MODEL_NAME

    def load_documents(self) -> List[Document]:
        """
        Loads all PDF documents from the target directory.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data directory does not exist: {self.data_path}")
            
        pdf_files = list(self.data_path.glob("**/*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in directory: {self.data_path}")

        print(f"Loading {len(pdf_files)} PDF file(s) from {self.data_path}...")
        loader = DirectoryLoader(
            str(self.data_path),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader
        )
        documents = loader.load()
        print(f"Successfully loaded {len(documents)} document page(s).")
        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits documents into overlapping character chunks.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"Generated {len(chunks)} text chunks.")
        return chunks

    def get_embedding_model(self) -> HuggingFaceEmbeddings:
        """
        Loads HuggingFace sentence transformer embedding model.
        """
        return HuggingFaceEmbeddings(model_name=self.embedding_model_name)

    def create_vector_store(self) -> FAISS:
        """
        Executes full ingestion pipeline and saves FAISS vector database.
        """
        documents = self.load_documents()
        chunks = self.split_documents(documents)
        embeddings = self.get_embedding_model()

        print(f"Building FAISS vector index at {self.db_path}...")
        vector_db = FAISS.from_documents(chunks, embeddings)
        
        # Ensure parent folder exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        vector_db.save_local(str(self.db_path))
        print(f"FAISS index successfully built and saved to {self.db_path}.")
        return vector_db

if __name__ == "__main__":
    pipeline = IngestionPipeline()
    pipeline.create_vector_store()
