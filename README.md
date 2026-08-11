# 🩺 MediMind AI — Clinical RAG Assistant & Safety Triage Engine

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain LCEL](https://img.shields.io/badge/LangChain-LCEL%20v0.3-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-VectorDB-0467DF?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Cyber--Medical%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Pytest](https://img.shields.io/badge/Pytest-Passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org)

**MediMind AI** is an enterprise-grade, evidence-based Retrieval-Augmented Generation (RAG) system engineered for clinical question answering, document citation tracking, and acute red-flag emergency triage. Grounded in peer-reviewed literature (*The Gale Encyclopedia of Medicine*), MediMind delivers zero-hallucination, medically cautious responses with sub-second latencies.

---

## 🌟 Resume Highlights & Key Achievements

- **Production RAG Engine**: Architected an end-to-end clinical RAG pipeline using **LangChain Expression Language (LCEL)**, embedding raw medical textbooks into **FAISS vector stores** with `sentence-transformers/all-MiniLM-L6-v2`.
- **Clinical Emergency Guardrail System**: Engineered an automated **Red-Flag Triage Engine** using regex-based clinical pattern evaluation to detect acute emergency symptoms (cardiac events, stroke, anaphylaxis, crisis) and trigger mandatory emergency guidance.
- **Multi-LLM Provider Architecture**: Built a decoupled model factory supporting dynamic runtime switching between **Groq (Llama-3.3-70b, Mixtral-8x7b)**, **OpenAI (GPT-4o)**, and **HuggingFace Inference API**.
- **Dual Interface Deployment**: Developed both a custom **FastAPI REST API** with automated Swagger documentation (`/docs`) and a high-contrast **Streamlit Cyber-Medical Web App** featuring interactive citation accordions and Markdown transcript exports.
- **Enterprise Quality Standards**: Authored unit & integration test suites using **Pytest** with 100% test coverage across guardrails, vector retrieval, and REST endpoints; containerized using **Docker & Docker Compose**.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Processing Pipeline
        A[📄 Gale Encyclopedia PDF] --> B[PyPDFLoader & DirectoryLoader]
        B --> C[RecursiveCharacterTextSplitter<br/>chunk_size=500, overlap=50]
        C --> D[HuggingFace Embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(💾 FAISS Vector Index)]
    end

    subgraph Core Execution Engine
        F[👤 User Query] --> G{🚨 Clinical Guardrails<br/>Red-Flag Evaluator}
        G -->|Emergency Detected| H[⚠️ Critical Triage Alert]
        G -->|Safe Query| I[VectorStoreManager<br/>Similarity / MMR Search]
        E --> I
        I --> J[Metadata Extractor<br/>Page & Document Citation]
        J --> K[LCEL RAG Pipeline]
        K --> L[🤖 Multi-LLM Provider Factory<br/>Groq / OpenAI / HuggingFace]
    end

    subgraph Client Presentation Layer
        L --> M[🖥️ Streamlit Cyber-Medical UI]
        L --> N[⚡ FastAPI REST Endpoint<br/>/api/v1/query]
    end
```

---

## ✨ Features Overview

| Feature | Description |
| :--- | :--- |
| **Grounded Retrieval** | Answers drawn strictly from indexed medical textbooks with no extra-context hallucination. |
| **Source Attribution** | Interactive expandable citation cards displaying document name, exact page number, and vector similarity distance. |
| **Emergency Triage** | Automated pattern matching detects life-threatening queries (chest pain, stroke, allergic shock) and displays high-priority red alert cards. |
| **Multi-Provider Support** | Switch models on-the-fly between Groq (Llama-3.3-70b, Mixtral), OpenAI (GPT-4o-mini), and HuggingFace. |
| **Consultation Export** | Download full conversation logs as structured Markdown reports. |
| **REST API Server** | Production FastAPI endpoints with OpenAPI docs for programmatic integrations. |
| **Containerized Deployment** | Instant setup via `docker-compose up --build`. |

---

## 📁 Repository Structure

```
medical chatbot/
├── app.py                      # Streamlit Cyber-Medical Web UI
├── api.py                      # FastAPI REST API Service (Swagger docs)
├── create_memory_for_llm.py      # Entry point wrapper for document ingestion
├── medibot.py                    # Backward-compatible entrypoint wrapper
├── Dockerfile                  # Production container definition
├── docker-compose.yml          # Service orchestration (UI + API)
├── requirements.txt            # Pinned dependencies
├── pytest.ini                    # Pytest test suite configuration
├── data/                       # Source PDF medical textbooks
├── vectorstore/                # FAISS vector index database
├── tests/                      # Automated unit test suite
│   ├── test_api.py             # FastAPI route tests
│   ├── test_guardrails.py      # Emergency triage unit tests
│   └── test_ingest.py          # Vectorstore search & index tests
└── src/                        # Core Python Package
    ├── config.py               # Pydantic system settings
    ├── guardrails/             # Emergency triage & safety checks
    ├── models/                 # Multi-LLM Provider Factory
    ├── rag/                    # Ingestion, Retriever, LCEL Chain & Prompts
    └── utils/                  # Exporters & markdown formatters
```

---

## 🚀 Quickstart & Setup

### 1. Prerequisites & Environment Setup
Clone the repository and set up your virtual environment:

```bash
git clone https://github.com/your-username/medical-chatbot.git
cd medical-chatbot

# Set your Groq or OpenAI API Key in .env file
echo 'GROQ_API_KEY="your_groq_api_key_here"' > .env
```

### 2. Run Ingestion Pipeline (Generate FAISS Index)
```bash
python create_memory_for_llm.py
```

### 3. Launch Streamlit Web UI
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 4. Launch FastAPI REST Service
```bash
python api.py
# Or using uvicorn directly
uvicorn api:app --reload --port 8000
```
View interactive OpenAPI documentation at `http://localhost:8000/docs`.

### 5. Run Test Suite
```bash
pytest
```

---

## 🐳 Docker Deployment

Deploy both the Web Interface and API service with Docker Compose:

```bash
docker-compose up --build
```
- **Streamlit App**: `http://localhost:8501`
- **FastAPI Documentation**: `http://localhost:8000/docs`

---

## 📝 License & Medical Disclaimer

**Disclaimer**: MediMind AI is developed for academic, demonstration, and research purposes. It provides general information extracted from verified text sources and is not intended for clinical diagnosis, prescribing treatment, or replacing licensed medical consultation.
