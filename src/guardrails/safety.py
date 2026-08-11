import re
from typing import Dict, List, Optional
from pydantic import BaseModel

class TriageAlert(BaseModel):
    is_emergency: bool
    severity: str  # "CRITICAL", "WARNING", "INFO"
    flagged_keywords: List[str]
    emergency_instructions: Optional[str] = None

class ClinicalGuardrails:
    """
    Medical Safety Guardrails and Clinical Emergency Triage Engine.
    Detects acute life-threatening medical red flags, enforces disclaimer rules,
    and formats responses safely for clinical support applications.
    """
    
    RED_FLAG_PATTERNS = {
        "Cardiac / Chest Emergency": [
            r"\bchest pain\b", r"\bcrushing chest\b", r"\bheart attack\b", 
            r"\bpain radiating to (left arm|jaw|neck)\b", r"\bcardiac arrest\b"
        ],
        "Stroke / Neurological Red Flags": [
            r"\bfacial drooping\b", r"\bsudden weakness\b", r"\barm numbness\b", 
            r"\bsudden loss of vision\b", r"\binability to speak\b", r"\bslur\b"
        ],
        "Severe Respiratory Distress": [
            r"\bcannot breathe\b", r"\bsevere shortness of breath\b", 
            r"\bcyanosis\b", r"\bblue lips\b", r"\bchoking\b", r"\bstridor\b"
        ],
        "Anaphylaxis / Severe Allergy": [
            r"\banaphylaxis\b", r"\bswelling of tongue\b", r"\bthroat closing\b", r"\bepipen\b"
        ],
        "Mental Health / Crisis": [
            r"\bsuicide\b", r"\bwant to die\b", r"\bself-harm\b", r"\boverdose\b"
        ]
    }

    MEDICAL_DISCLAIMER = (
        "⚠️ **Clinical Disclaimer**: MediMind AI provides information derived strictly from verified "
        "medical literature for educational purposes. It does not replace professional medical diagnosis, "
        "treatment, or emergency care. Consult a licensed healthcare provider for medical concerns."
    )

    @classmethod
    def evaluate_triage(cls, query: str) -> TriageAlert:
        """
        Scans query for critical red-flag emergency symptoms.
        """
        query_lower = query.lower()
        matched_flags = []
        categories = []

        for category, patterns in cls.RED_FLAG_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    matched_flags.append(pattern)
                    categories.append(category)

        if matched_flags:
            unique_categories = list(set(categories))
            alert_msg = (
                f"🚨 **EMERGENCY WARNING**: Your query references symptoms associated with potential acute "
                f"medical emergencies ({', '.join(unique_categories)}). "
                f"\n\n**Action Required**: If you or someone else is experiencing severe distress, chest pain, "
                f"difficulty breathing, or sudden neurological deficits, call emergency services (e.g., 911 or 112) "
                f"or proceed to the nearest Emergency Department immediately."
            )
            return TriageAlert(
                is_emergency=True,
                severity="CRITICAL",
                flagged_keywords=matched_flags,
                emergency_instructions=alert_msg
            )

        return TriageAlert(
            is_emergency=False,
            severity="INFO",
            flagged_keywords=[]
        )

    @classmethod
    def sanitize_response(cls, response_text: str) -> str:
        """
        Ensures response complies with clinical output standards.
        Strips meta-prompts if present.
        """
        cleaned = response_text.strip()
        # Remove any lingering prompt headers if model reflected them
        cleaned = re.sub(r"^(ANSWER:|Response:)\s*", "", cleaned, flags=re.IGNORECASE)
        return cleaned
