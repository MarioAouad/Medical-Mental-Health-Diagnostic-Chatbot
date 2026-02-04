from typing import Dict, Any, List, Optional
import re

try:
    from transformers import pipeline
except Exception:
    pipeline = None

INTENTS = [
    "provide_symptoms",
    "ask_treatments",
    "ask_precautions",
    "ask_description",
    "ask_symptoms",
    "ask_triage",
    "greeting",
    "goodbye",
]

RULE_PATTERNS = {
    "greeting": [r"\b(hi|hello|hey)\b"],
    "goodbye": [r"\b(bye|goodbye|see you)\b"],
    "ask_treatments": [r"\b(treatment|treat|medicine|medication)\b"],
    "ask_precautions": [r"\b(precaution|prevent|prevention|avoid)\b"],
    "ask_description": [r"\b(what is|explain|about)\b"],
    "ask_symptoms": [r"\b(symptoms?|symptom)\b"],
    "ask_triage": [r"\b(urgent|er|emergency|triage|risk)\b"],
    "provide_symptoms": [r"\b(i have|i feel|symptom|pain|fever|cough|nausea|breath)\b"],
}


class IntentDetector:
    def __init__(self) -> None:
        self.zero_shot = None
        if pipeline is not None:
            try:
                self.zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
            except Exception:
                self.zero_shot = None

    def detect(self, text: str) -> str:
        # First, simple rules
        low = (text or "").lower()
        for intent, pats in RULE_PATTERNS.items():
            for p in pats:
                if re.search(p, low):
                    return intent
        # Fallback zero-shot
        if self.zero_shot is not None:
            try:
                res = self.zero_shot(low[:512], candidate_labels=INTENTS, multi_label=False)
                return res["labels"][0]
            except Exception:
                pass
        return "provide_symptoms"


class Session:
    def __init__(self) -> None:
        self.collected_symptoms: List[str] = []
        self.last_diagnosis: Dict[str, Any] = {}
        self.last_disease: Optional[str] = None
        self.last_risk_score: float = 0.0
        self.last_suggestions: List[Dict[str, Any]] = []



