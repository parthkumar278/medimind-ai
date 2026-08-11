"""
CLI Entrypoint for MediMind AI Clinical RAG Pipeline.
"""
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.rag.chain import ClinicalRAGChain

def main():
    print("=" * 60)
    print("MediMind AI - Interactive CLI Terminal Interface")
    print("=" * 60)
    
    query = input("\nEnter medical query: ").strip()
    if not query:
        print("Query cannot be empty.")
        return

    print("\nExecuting query against clinical RAG engine...")
    rag = ClinicalRAGChain()
    result = rag.query(query)

    if result.get("triage_alert", {}).get("is_emergency"):
        print("\n" + result["triage_alert"]["emergency_instructions"] + "\n")

    print("\nANSWER:")
    print(result["answer"])

    print("\nVERIFIED CITATIONS:")
    for doc in result.get("source_documents", []):
        print(f" - [{doc['source']} | Page {doc['page']}] (Distance: {doc['distance_score']})")

if __name__ == "__main__":
    main()
