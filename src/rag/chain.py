import time
from typing import Dict, Any, List, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from src.config import settings
from src.guardrails.safety import ClinicalGuardrails, TriageAlert
from src.models.factory import get_llm_model
from src.rag.retriever import VectorStoreManager
from src.rag.prompts import get_clinical_prompt

class ClinicalRAGChain:
    """
    Modern LCEL-powered Clinical RAG Pipeline.
    Integrates medical guardrails, document retrieval, multi-provider LLM execution,
    and source metadata tracking.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        k: int = settings.SEARCH_K,
        db_path: Optional[str] = None
    ):
        self.provider = provider or settings.DEFAULT_PROVIDER
        self.model_name = model_name
        self.temperature = temperature
        self.k = k
        self.vector_manager = VectorStoreManager(db_path=db_path)
        
        # Load LLM
        self.llm = get_llm_model(
            provider=self.provider,
            model_name=self.model_name,
            temperature=self.temperature
        )

    def _format_docs(self, docs: List[Any]) -> str:
        """
        Combines retrieved document text into single context block.
        """
        formatted = []
        for i, doc in enumerate(docs, 1):
            source_name = doc.metadata.get("source", "Medical Reference")
            page_num = doc.metadata.get("page", doc.metadata.get("page_number", "N/A"))
            formatted.append(
                f"[Document {i} | Source: {source_name} | Page: {page_num}]\n{doc.page_content}"
            )
        return "\n\n".join(formatted)

    def query(self, user_question: str) -> Dict[str, Any]:
        """
        Executes query against RAG pipeline with safety checks and source tracking.
        """
        start_time = time.time()
        
        # Step 1: Evaluate Clinical Emergency Red Flags
        triage_alert: TriageAlert = ClinicalGuardrails.evaluate_triage(user_question)
        
        # Step 2: Retrieve source documents with metadata & similarity scores
        structured_sources = self.vector_manager.search_with_scores(user_question, k=self.k)
        
        # Step 3: Setup LCEL RAG Chain
        retriever = self.vector_manager.get_retriever(k=self.k)
        prompt = get_clinical_prompt()
        
        rag_chain = (
            {
                "context": retriever | self._format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Step 4: Run Chain
        try:
            raw_answer = rag_chain.invoke(user_question)
            clean_answer = ClinicalGuardrails.sanitize_response(raw_answer)
        except Exception as e:
            clean_answer = f"Error generating medical response: {str(e)}"

        elapsed_seconds = round(time.time() - start_time, 2)

        return {
            "answer": clean_answer,
            "triage_alert": triage_alert.dict(),
            "source_documents": structured_sources,
            "latency_seconds": elapsed_seconds,
            "provider": self.provider,
            "model_name": self.model_name or getattr(self.llm, "model_name", getattr(self.llm, "repo_id", "Default"))
        }
