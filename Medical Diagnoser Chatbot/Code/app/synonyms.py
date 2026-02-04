from typing import Dict, List

SYMPTOM_SYNONYMS: Dict[str, List[str]] = {
    "breathlessness": ["shortness of breath", "sob", "difficulty breathing", "short of breath"],
    "chest_pain": ["chest pain", "chest tightness", "tightness in chest"],
    "high_fever": ["high fever", "very high fever", "feverish", "fever"],
    "cough": ["cough", "coughing"],
    "sore_throat": ["sore throat", "throat pain"],
    "runny_nose": ["runny nose", "nasal discharge"],
    "headache": ["headache", "migraine"],
}

def expand_symptom_synonyms(text: str) -> Dict[str, bool]:
    hits: Dict[str, bool] = {}
    low = (text or "").lower()
    for canonical, phrases in SYMPTOM_SYNONYMS.items():
        for p in phrases:
            if p in low:
                hits[canonical] = True
                break
    return hits


