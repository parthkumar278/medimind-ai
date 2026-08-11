from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from src.config import settings
from src.rag.chain import ClinicalRAGChain
from src.rag.ingest import IngestionPipeline
from src.guardrails.safety import ClinicalGuardrails

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Clinical-Grade Retrieval-Augmented Generation (RAG) REST API Service"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str = Field(..., example="What are the symptoms and treatments for migraine headache?")
    provider: Optional[str] = Field(default="groq", example="groq")
    model_name: Optional[str] = Field(default=None, example="llama-3.3-70b-versatile")
    k: Optional[int] = Field(default=4, ge=1, le=10, example=4)

class SourceDocument(BaseModel):
    content: str
    source: str
    page: Any
    distance_score: Optional[float] = None

class QueryResponse(BaseModel):
    answer: str
    triage_alert: Dict[str, Any]
    source_documents: List[SourceDocument]
    latency_seconds: float
    provider: str
    model_name: str
    disclaimer: str

@app.get("/", tags=["General"])
def read_root():
    return {
        "status": "online",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "documentation": "/docs"
    }

@app.get("/health", tags=["General"])
def health_check():
    faiss_exists = settings.DB_FAISS_PATH.exists()
    return {
        "status": "healthy" if faiss_exists else "degraded",
        "vectorstore_status": "ready" if faiss_exists else "missing_index",
        "embedding_model": settings.EMBEDDING_MODEL_NAME
    }

@app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG Engine"])
def query_rag(request: QueryRequest):
    """
    Executes a medical query against the clinical RAG pipeline.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question prompt cannot be empty.")

    try:
        rag = ClinicalRAGChain(
            provider=request.provider,
            model_name=request.model_name,
            k=request.k
        )
        result = rag.query(request.question)
        result["disclaimer"] = ClinicalGuardrails.MEDICAL_DISCLAIMER
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG execution failed: {str(e)}")

@app.post("/api/v1/ingest", tags=["Ingestion Pipeline"])
def trigger_ingest(background_tasks: BackgroundTasks):
    """
    Triggers asynchronous vector index regeneration from raw PDF dataset.
    """
    def run_ingestion():
        pipeline = IngestionPipeline()
        pipeline.create_vector_store()

    background_tasks.add_task(run_ingestion)
    return {"message": "Ingestion job queued successfully."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
