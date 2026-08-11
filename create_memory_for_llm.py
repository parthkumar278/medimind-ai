"""
MediMind AI Vector Index Creation Entrypoint.
Parses medical PDF repository in data/, splits into semantic chunks, generates embeddings,
and updates FAISS vector database in vectorstore/db_faiss.
"""
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.rag.ingest import IngestionPipeline

def main():
    print("=" * 60)
    print("MediMind AI - Document Ingestion & FAISS Vector Indexing")
    print("=" * 60)
    pipeline = IngestionPipeline()
    pipeline.create_vector_store()
    print("Ingestion pipeline completed successfully.")

if __name__ == "__main__":
    main()