import re
from typing import Dict, List, Tuple, Set
import pandas as pd

from .text_preprocess import preprocess_text
from .synonyms import expand_symptom_synonyms


def build_symptom_vocab(symptom_severity: pd.DataFrame) -> Set[str]:
    if symptom_severity.empty:
        return set()
    return set(symptom_severity["symptom"].astype(str).tolist())


def extract_keywords(text: str, vocab: Set[str]) -> List[str]:
    """
    Extract symptom keywords from text by matching against vocabulary.
    Handles common typos and variations.
    
    Args:
        text: Input text to extract symptoms from
        vocab: Set of valid symptom names (snake_case format)
    
    Returns:
        Sorted list of matched symptom names
    """
    if not text or not vocab:
        return []
    
    # Common typo corrections
    typo_map = {
        "hight": "high",
        "cought": "cough",
        "coughed": "cough",
        "breathless": "breathlessness",
        "breathlessnes": "breathlessness",
        "appetite": "loss_of_appetite",  # Common mention
        "shortness of breath": "breathlessness",
        "shortness_of_breath": "breathlessness",
    }
    
    # Normalize text and fix common typos
    text_lower = (text or "").lower()
    for typo, correct in typo_map.items():
        text_lower = text_lower.replace(typo, correct)
    
    toks = preprocess_text(text_lower)
    joined = set()
    
    # Match unigrams from vocab (single word symptoms)
    for t in toks:
        if t in vocab:
            joined.add(t)
    
    # Match multi-word symptoms (snake_case) by checking if they appear in text
    # Normalize text: lowercase and replace spaces with underscores
    text_normalized = text_lower.replace(" ", "_").replace("-", "_")
    
    # Check each vocab item (especially those with underscores)
    for symptom in vocab:
        if "_" in symptom:
            # Check if symptom appears in normalized text
            if symptom in text_normalized:
                joined.add(symptom)
            # Also check if individual words match (e.g., "high fever" -> "high_fever")
            symptom_parts = symptom.split("_")
            if len(symptom_parts) >= 2:
                # Check if all parts appear in text (with some flexibility)
                if all(part in text_normalized for part in symptom_parts):
                    joined.add(symptom)
        else:
            # Single word symptom - check in tokens and also directly in normalized text
            if symptom in toks:
                joined.add(symptom)
            # Also check if symptom appears as a whole word in normalized text or original text
            # This catches cases like "breathlessness" that might not be tokenized correctly
            # Check in normalized text (with underscores) and original lowercase text
            if (symptom in text_normalized or 
                f"_{symptom}_" in text_normalized or 
                text_normalized.startswith(f"{symptom}_") or 
                text_normalized.endswith(f"_{symptom}") or
                symptom in text_lower):
                joined.add(symptom)
    
    return sorted(joined)


def extract_medications(text: str) -> List[str]:
    meds = [
        r"\badderall\b", r"\britalin\b", r"\bvyvanse\b", r"\bsertraline\b", r"\bfluoxetine\b", r"\bescitalopram\b",
        r"\blexapro\b", r"\bwellbutrin\b", r"\bbupropion\b", r"\bbenzodiazepine(s)?\b", r"\bclonazepam\b",
        r"\binsulin\b", r"\bmetformin\b", r"\bstatin(s)?\b",
    ]
    low = (text or "").lower()
    found = set()
    for m in meds:
        for _ in re.finditer(m, low):
            found.add(m.strip(r"\b").replace("(s)?", ""))
    return sorted(found)


def extract_entities(text: str, symptom_vocab: Set[str]) -> Dict[str, List[str]]:
    # Base keywords
    symptoms = set(extract_keywords(text, symptom_vocab))
    # Synonym expansion to canonical vocab when possible; only keep those existing in vocab
    syn_hits = expand_symptom_synonyms(text)
    for canon in syn_hits:
        if canon in symptom_vocab:
            symptoms.add(canon)
    return {"symptoms": sorted(symptoms), "medications": extract_medications(text)}


