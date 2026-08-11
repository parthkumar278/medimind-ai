import json
from typing import List, Dict, Any

def export_chat_history(messages: List[Dict[str, Any]], format_type: str = "markdown") -> str:
    """
    Exports conversation history into Markdown or JSON format for download.
    """
    if format_type == "json":
        return json.dumps(messages, indent=2)

    # Default to Markdown format
    md_lines = ["# MediMind AI - Clinical Consultation Summary\n"]
    md_lines.append(f"**Export Date**: {messages[0].get('timestamp', 'N/A') if messages else 'Current Session'}\n\n---\n")

    for i, msg in enumerate(messages, 1):
        role = msg.get("role", "User").capitalize()
        content = msg.get("content", "")
        md_lines.append(f"### {i}. {role}\n{content}\n")

    return "\n".join(md_lines)

def format_citation_markdown(source_doc: Dict[str, Any]) -> str:
    """
    Formats a single source document into a visual Markdown citation card.
    """
    filename = source_doc.get("source", "Medical Publication")
    page = source_doc.get("page", "N/A")
    snippet = source_doc.get("content", "").strip()
    score = source_doc.get("distance_score", "N/A")

    return (
        f"**📄 Document**: `{filename}` | **Page**: `{page}` | **Relevance Score**: `{score}`\n\n"
        f"> *\"{snippet[:300]}...\"*"
    )
