"""
Baseline models for benchmarking comparison.

These are simple rule-based and keyword-based models that serve as
baselines to compare against the ML-based chatbot.
"""

from typing import List, Dict, Any, Optional
import re


class BaselineMentalVsPhysicalClassifier:
    """
    Simple keyword-based classifier for mental vs physical classification.
    Uses keyword matching as a baseline comparison.
    """
    
    def __init__(self):
        """Initialize keyword lists for classification."""
        # Mental health keywords
        self.mental_keywords = [
            "anxiety", "anxious", "panic", "worry", "worried", "stress", "stressed",
            "depressed", "depression", "sad", "sadness", "hopeless", "worthless",
            "focus", "concentrate", "concentration", "attention", "restless",
            "restlessness", "fidget", "fidgeting", "hyperactive", "hyperactivity",
            "distract", "distracted", "distraction", "impulsive", "impulsivity",
            "ocd", "obsessive", "compulsive", "ptsd", "trauma", "adhd", "aspergers",
            "autism", "mental", "emotional", "feeling", "feelings", "mood", "moods"
        ]
        
        # Physical health keywords
        self.physical_keywords = [
            "fever", "cough", "pain", "ache", "aches", "breath", "breathing",
            "chest", "headache", "nausea", "vomit", "vomiting", "rash", "swelling",
            "bleeding", "sore", "chills", "fatigue", "dizziness", "dizzy",
            "temperature", "sweat", "sweating", "chills", "cold", "flu",
            "infection", "infected", "wound", "injury", "broken", "fracture",
            "physical", "body", "muscle", "muscles", "joint", "joints"
        ]
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Predict mental vs physical classification using keyword matching.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of predictions ("MENTAL" or "PHYSICAL")
        """
        predictions = []
        for text in texts:
            text_lower = str(text).lower()
            
            # Count keyword matches
            mental_count = sum(1 for kw in self.mental_keywords if kw in text_lower)
            physical_count = sum(1 for kw in self.physical_keywords if kw in text_lower)
            
            # Simple rule: if more mental keywords, classify as MENTAL
            # If more physical keywords, classify as PHYSICAL
            # If equal or no keywords, default to PHYSICAL (more common)
            if mental_count > physical_count:
                predictions.append("MENTAL")
            else:
                predictions.append("PHYSICAL")
        
        return predictions
    
    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Predict probabilities for mental vs physical classification.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of dictionaries with probability scores
        """
        probabilities = []
        for text in texts:
            text_lower = str(text).lower()
            
            # Count keyword matches
            mental_count = sum(1 for kw in self.mental_keywords if kw in text_lower)
            physical_count = sum(1 for kw in self.physical_keywords if kw in text_lower)
            
            total = mental_count + physical_count
            if total == 0:
                # Default to PHYSICAL with low confidence
                probabilities.append({"MENTAL": 0.3, "PHYSICAL": 0.7})
            else:
                mental_prob = mental_count / total
                physical_prob = physical_count / total
                # Normalize to sum to 1.0
                total_prob = mental_prob + physical_prob
                if total_prob > 0:
                    probabilities.append({
                        "MENTAL": mental_prob / total_prob,
                        "PHYSICAL": physical_prob / total_prob
                    })
                else:
                    probabilities.append({"MENTAL": 0.3, "PHYSICAL": 0.7})
        
        return probabilities


class BaselineMentalSubtypeClassifier:
    """
    Simple keyword-based classifier for mental health subtype classification.
    Uses keyword matching as a baseline comparison.
    """
    
    def __init__(self):
        """Initialize keyword lists for each subtype."""
        self.subtype_keywords = {
            "ADHD": [
                "focus", "concentrate", "concentration", "attention", "restless",
                "restlessness", "fidget", "fidgeting", "hyperactive", "hyperactivity",
                "distract", "distracted", "distraction", "impulsive", "impulsivity",
                "adhd", "can't focus", "trouble focusing", "always moving", "can't sit"
            ],
            "DEPRESSION": [
                "sad", "depressed", "depression", "hopeless", "worthless",
                "no energy", "lack of energy", "fatigue", "tired", "sleep",
                "appetite", "suicidal", "feel sad", "always sad", "sad all the time"
            ],
            "OCD": [
                "ocd", "obsessive", "compulsive", "obsession", "compulsion",
                "repetitive", "ritual", "rituals", "checking", "cleaning"
            ],
            "PTSD": [
                "ptsd", "trauma", "traumatic", "flashback", "flashbacks",
                "nightmare", "nightmares", "trigger", "triggers", "anxiety"
            ],
            "ASPERGERS": [
                "aspergers", "autism", "autistic", "social", "communication",
                "sensory", "routine", "routines", "special interest"
            ]
        }
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Predict mental health subtype using keyword matching.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of predictions (subtype name or "UNKNOWN")
        """
        predictions = []
        for text in texts:
            text_lower = str(text).lower()
            
            # Count keyword matches for each subtype
            subtype_scores = {}
            for subtype, keywords in self.subtype_keywords.items():
                count = sum(1 for kw in keywords if kw in text_lower)
                if count > 0:
                    subtype_scores[subtype] = count
            
            # Return subtype with highest score, or UNKNOWN if no matches
            if subtype_scores:
                predicted = max(subtype_scores, key=subtype_scores.get)
                predictions.append(predicted)
            else:
                predictions.append("UNKNOWN")
        
        return predictions
    
    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Predict probabilities for mental health subtypes.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of dictionaries with probability scores
        """
        probabilities = []
        valid_subtypes = list(self.subtype_keywords.keys())
        
        for text in texts:
            text_lower = str(text).lower()
            
            # Count keyword matches for each subtype
            subtype_scores = {}
            total_score = 0
            for subtype, keywords in self.subtype_keywords.items():
                count = sum(1 for kw in keywords if kw in text_lower)
                subtype_scores[subtype] = count
                total_score += count
            
            # Normalize scores to probabilities
            if total_score > 0:
                prob_dict = {
                    subtype: score / total_score
                    for subtype, score in subtype_scores.items()
                }
                # Add UNKNOWN with small probability
                prob_dict["UNKNOWN"] = 0.1
                # Renormalize
                total = sum(prob_dict.values())
                if total > 0:
                    prob_dict = {k: v / total for k, v in prob_dict.items()}
            else:
                # No matches - return uniform distribution with UNKNOWN dominant
                prob_dict = {subtype: 0.1 for subtype in valid_subtypes}
                prob_dict["UNKNOWN"] = 0.5
                # Renormalize
                total = sum(prob_dict.values())
                if total > 0:
                    prob_dict = {k: v / total for k, v in prob_dict.items()}
            
            probabilities.append(prob_dict)
        
        return probabilities


class BaselineDiseaseMatcher:
    """
    Simple keyword-based disease matcher as a baseline.
    Matches diseases based on symptom keyword overlap.
    """
    
    def __init__(self, disease_symptoms: Dict[str, List[str]]):
        """
        Initialize with disease-symptom mappings.
        
        Args:
            disease_symptoms: Dictionary mapping disease names to symptom lists
        """
        self.disease_symptoms = disease_symptoms
        # Create symptom-to-disease index
        self.symptom_to_diseases = {}
        for disease, symptoms in disease_symptoms.items():
            for symptom in symptoms:
                symptom_lower = str(symptom).lower()
                if symptom_lower not in self.symptom_to_diseases:
                    self.symptom_to_diseases[symptom_lower] = []
                self.symptom_to_diseases[symptom_lower].append(disease)
    
    def match(self, symptoms: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Match symptoms to diseases using simple keyword overlap.
        
        Args:
            symptoms: List of symptom strings
            top_k: Number of top matches to return
            
        Returns:
            List of dictionaries with disease_name and match_score
        """
        symptom_lower = [str(s).lower().replace("_", " ") for s in symptoms]
        
        # Count matches for each disease
        disease_scores = {}
        for symptom in symptom_lower:
            # Direct match
            if symptom in self.symptom_to_diseases:
                for disease in self.symptom_to_diseases[symptom]:
                    disease_scores[disease] = disease_scores.get(disease, 0) + 1
            
            # Partial match (symptom contains keyword or vice versa)
            for known_symptom, diseases in self.symptom_to_diseases.items():
                if symptom in known_symptom or known_symptom in symptom:
                    for disease in diseases:
                        disease_scores[disease] = disease_scores.get(disease, 0) + 0.5
        
        # Sort by score and return top-k
        sorted_diseases = sorted(
            disease_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        results = [
            {"disease_name": disease, "match_score": float(score)}
            for disease, score in sorted_diseases
        ]
        
        return results

