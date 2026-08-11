import os
from typing import Optional
from langchain_core.language_models import BaseLanguageModel
from src.config import settings

def get_llm_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.1,
    groq_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    hf_token: Optional[str] = None
) -> BaseLanguageModel:
    """
    Factory function for instantiating language models across supported providers.
    Supports Groq, OpenAI, HuggingFace, and fallback options.
    """
    provider = (provider or settings.DEFAULT_PROVIDER).lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        api_key = groq_api_key or os.getenv("GROQ_API_KEY") or settings.GROQ_API_KEY
        if not api_key:
            raise ValueError(
                "Groq API Key is missing. Please set GROQ_API_KEY in your environment or .env file."
            )
        target_model = model_name or settings.DEFAULT_GROQ_MODEL
        return ChatGroq(
            model_name=target_model,
            temperature=temperature,
            groq_api_key=api_key
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY") or settings.OPENAI_API_KEY
        if not api_key:
            raise ValueError(
                "OpenAI API Key is missing. Please set OPENAI_API_KEY in your environment or .env file."
            )
        target_model = model_name or settings.DEFAULT_OPENAI_MODEL
        return ChatOpenAI(
            model_name=target_model,
            temperature=temperature,
            api_key=api_key
        )

    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEndpoint
        token = hf_token or os.getenv("HF_TOKEN") or settings.HF_TOKEN
        target_repo = model_name or settings.DEFAULT_HF_MODEL
        return HuggingFaceEndpoint(
            repo_id=target_repo,
            temperature=temperature,
            model_kwargs={"token": token, "max_length": "1024"}
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. Supported options: 'groq', 'openai', 'huggingface'.")
