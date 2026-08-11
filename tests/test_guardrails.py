import pytest
from src.guardrails.safety import ClinicalGuardrails

def test_triage_critical_emergency():
    query = "I am experiencing severe crushing chest pain radiating to my left arm."
    alert = ClinicalGuardrails.evaluate_triage(query)
    assert alert.is_emergency is True
    assert alert.severity == "CRITICAL"
    assert len(alert.flagged_keywords) > 0
    assert alert.emergency_instructions is not None

def test_triage_stroke_symptoms():
    query = "My father has sudden facial drooping and slurred speech."
    alert = ClinicalGuardrails.evaluate_triage(query)
    assert alert.is_emergency is True
    assert alert.severity == "CRITICAL"

def test_triage_non_emergency_query():
    query = "What are the common causes of mild seasonal allergies?"
    alert = ClinicalGuardrails.evaluate_triage(query)
    assert alert.is_emergency is False
    assert alert.severity == "INFO"
    assert len(alert.flagged_keywords) == 0

def test_sanitize_response():
    raw_response = "ANSWER: Migraines are primary headache disorders."
    cleaned = ClinicalGuardrails.sanitize_response(raw_response)
    assert cleaned == "Migraines are primary headache disorders."
