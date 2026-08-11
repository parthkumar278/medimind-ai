import os
import time
import streamlit as st

# Page Configuration - Must be first Streamlit command
st.set_page_config(
    page_title="MediMind AI - Clinical RAG Suite",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.config import settings
from src.rag.chain import ClinicalRAGChain
from src.guardrails.safety import ClinicalGuardrails
from src.utils.helpers import export_chat_history, format_citation_markdown

# Modern Cyber-Medical Dark CSS Theme
CUSTOM_CSS = """
<style>
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #090d16 100%);
        color: #e6edf3;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Custom Header Styling */
    .main-header {
        background: rgba(22, 27, 34, 0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 139, 253, 0.25);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #58a6ff 0%, #3fb950 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .status-badge {
        display: inline-flex;
        align-items: center;
        background: rgba(63, 185, 80, 0.15);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.4);
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #3fb950;
        border-radius: 50%;
        margin-right: 6px;
        box-shadow: 0 0 8px #3fb950;
    }
    
    /* Emergency Alert Banner */
    .emergency-alert {
        background: rgba(248, 81, 73, 0.15);
        border: 1px solid rgba(248, 81, 73, 0.6);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 20px;
        color: #f85149;
    }

    /* Citation Cards */
    .citation-box {
        background: rgba(13, 17, 23, 0.6);
        border-left: 4px solid #58a6ff;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 8px;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }

    /* Metric Badges */
    .metric-chip {
        background: rgba(110, 118, 129, 0.15);
        color: #8b949e;
        border: 1px solid rgba(110, 118, 129, 0.3);
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.78rem;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid rgba(48, 54, 61, 0.8);
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar Configuration Controls
with st.sidebar:
    st.image("https://img.icons8.com/isometric-folders/100/stethoscope.png", width=64)
    st.title("MediMind Engine")
    st.caption("Clinical RAG Architecture Controls")
    
    st.markdown("---")
    
    # Model Provider Selection
    provider = st.selectbox(
        "LLM Provider",
        options=["groq", "openai", "huggingface"],
        index=0,
        help="Select the backend LLM provider."
    )
    
    if provider == "groq":
        model_name = st.selectbox(
            "Model Architecture",
            options=["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
            index=0
        )
        api_key_input = st.text_input("Groq API Key Override", type="password", help="Leave blank to use .env key")
        if api_key_input:
            os.environ["GROQ_API_KEY"] = api_key_input
    elif provider == "openai":
        model_name = st.selectbox(
            "Model Architecture",
            options=["gpt-4o-mini", "gpt-4o"],
            index=0
        )
        api_key_input = st.text_input("OpenAI API Key", type="password")
        if api_key_input:
            os.environ["OPENAI_API_KEY"] = api_key_input
    else:
        model_name = st.text_input("HuggingFace Repo ID", value="mistralai/Mistral-7B-Instruct-v0.3")

    k_docs = st.slider("Context Documents (Top-K)", min_value=1, max_value=8, value=4)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)

    st.markdown("---")
    
    # System Status Indicator
    faiss_status = settings.DB_FAISS_PATH.exists()
    if faiss_status:
        st.success("🟢 Vector DB: Ready (FAISS)")
    else:
        st.error("🔴 Vector DB: Missing Index")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        chat_export = export_chat_history(st.session_state.messages)
        st.download_button(
            label="📥 Download Consultation Log",
            data=chat_export,
            file_name="MediMind_Consultation_Log.md",
            mime="text/markdown",
            use_container_width=True
        )

# Main Application Layout
st.markdown(
    """
    <div class="main-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <h1 class="main-title">🩺 MediMind AI</h1>
            <div class="status-badge">
                <span class="pulse-dot"></span> Clinical RAG v2.0
            </div>
        </div>
        <p style="color: #8b949e; margin-top: 8px; margin-bottom: 0;">
            Evidence-Based Medical Information Assistant • Grounded in Gale Encyclopedia of Medicine
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Disclaimer Box
st.info(ClinicalGuardrails.MEDICAL_DISCLAIMER)

# Quick Symptom Sample Buttons
st.markdown("##### 💡 Sample Clinical Queries")
col1, col2, col3, col4 = st.columns(4)

sample_prompt = None
with col1:
    if st.button("🩺 Migraine Symptoms", use_container_width=True):
        sample_prompt = "What are the primary symptoms and triggers for a migraine headache?"
with col2:
    if st.button("🫀 Chest Pain Triage", use_container_width=True):
        sample_prompt = "I am having sudden crushing chest pain and shortness of breath."
with col3:
    if st.button("🩸 Hypertension Rules", use_container_width=True):
        sample_prompt = "What causes high blood pressure and how is it clinically managed?"
with col4:
    if st.button("💊 Asthma Guidelines", use_container_width=True):
        sample_prompt = "What is asthma and what general treatments are documented?"

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "triage_alert" in message and message["triage_alert"].get("is_emergency"):
            st.markdown(
                f'<div class="emergency-alert">{message["triage_alert"]["emergency_instructions"]}</div>',
                unsafe_allow_html=True
            )
        if "sources" in message and message["sources"]:
            with st.expander("📚 Verified Medical Citations", expanded=False):
                for src in message["sources"]:
                    st.markdown(format_citation_markdown(src))

# Chat Input Handler
user_input = st.chat_input("Ask a medical question (e.g., symptoms, treatments, general medical facts)...")
prompt_to_run = sample_prompt or user_input

if prompt_to_run:
    # Append user message
    st.chat_message("user").markdown(prompt_to_run)
    st.session_state.messages.append({"role": "user", "content": prompt_to_run})

    with st.chat_message("assistant"):
        with st.spinner("Analyzing verified medical literature..."):
            try:
                rag_engine = ClinicalRAGChain(
                    provider=provider,
                    model_name=model_name,
                    temperature=temperature,
                    k=k_docs
                )
                
                response_data = rag_engine.query(prompt_to_run)
                
                answer = response_data["answer"]
                sources = response_data.get("source_documents", [])
                triage = response_data.get("triage_alert", {})
                latency = response_data.get("latency_seconds", 0.0)

                # Render Emergency Alert if applicable
                if triage.get("is_emergency"):
                    st.markdown(
                        f'<div class="emergency-alert">{triage["emergency_instructions"]}</div>',
                        unsafe_allow_html=True
                    )

                # Render Answer
                st.markdown(answer)

                # Metrics chip
                st.markdown(
                    f'<span class="metric-chip">⚡ Latency: {latency}s</span> '
                    f'<span class="metric-chip">🧠 Model: {provider}/{model_name}</span> '
                    f'<span class="metric-chip">📄 Sources: {len(sources)} docs</span>',
                    unsafe_allow_html=True
                )

                # Render Expandable Citations
                if sources:
                    with st.expander("📚 Verified Medical Citations", expanded=True):
                        for src in sources:
                            st.markdown(format_citation_markdown(src))

                # Save assistant state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "triage_alert": triage
                })

            except Exception as e:
                st.error(f"❌ Error executing query: {str(e)}")
