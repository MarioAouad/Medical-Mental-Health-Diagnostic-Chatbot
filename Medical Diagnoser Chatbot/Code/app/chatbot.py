from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import re

from .data_loader import load_all
from .text_preprocess import preprocess_text, simple_sentence_split
from .sentiment_emotion import SentimentEmotion
from .ner_keywords import build_symptom_vocab, extract_entities
from .classifier import build_mental_vs_physical_dataset, train_classifier, build_mental_subtype_dataset, train_subtype_classifier
from .disease_matcher import score_diseases_from_symptoms, attach_precautions_and_treatments
from .risk_model import risk_score, triage_advice
from .conversation import IntentDetector, Session
from .prompts import get_more_symptoms_prompt, get_multiple_conditions_prompt, get_missing_data_response


class MedicalChatbot:
    def __init__(self) -> None:
        self.tables = load_all()
        self.sent_tool = SentimentEmotion()
        # Build vocab
        self.symptom_vocab = build_symptom_vocab(self.tables["symptom_severity"])
        # Train classifiers
        mvpd = build_mental_vs_physical_dataset(
            self.tables["mental_posts"], self.tables["master"], self.tables.get("disease_symptoms_agg", pd.DataFrame())
        )
        self.mvpd_clf, self.mvpd_report = train_classifier(mvpd) if not mvpd.empty else (None, {})
        msd = build_mental_subtype_dataset(self.tables["mental_posts"])
        self.ms_clf, self.ms_report = train_subtype_classifier(msd) if not msd.empty else (None, {})
        # Intents
        self.intent = IntentDetector()

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Perform comprehensive NLP analysis on user input.
        
        Analyzes:
        - Sentiment (positive/negative/neutral)
        - Emotions (fear, sadness, etc.)
        - Named entities (symptoms, medications)
        - Mental vs Physical classification
        - Mental health subtype (if mental)
        
        Args:
            text: User's input message
        
        Returns:
            Dictionary with analysis results:
            - sentiment: {"label": "NEGATIVE", "score": 0.8}
            - emotion: {"fear": 0.5, ...}
            - entities: {"symptoms": [...], "medications": [...]}
            - mental_or_physical: "PHYSICAL" or "MENTAL"
            - mental_subtype: "ADHD", "OCD", etc. (if mental)
        """
        sentiment = self.sent_tool.sentiment(text)
        emotion = self.sent_tool.emotion(text)
        ents = extract_entities(text, self.symptom_vocab)
        symptoms = ents.get("symptoms", [])
        
        # Separate mental health symptoms from physical symptoms
        text_lower = text.lower()
        mental_symptom_keywords = ["anxiety", "anxious", "panic", "worry", "worried", "stress", "stressed", "depressed", "depression", "sad", "focus", "concentrate", "restless", "fidget", "hyperactive", "distract", "impulsive", "ocd", "obsessive", "compulsive", "ptsd", "trauma", "adhd", "aspergers", "autism"]
        physical_symptom_keywords = ["fever", "cough", "pain", "breath", "chest", "headache", "nausea", "vomit", "rash", "swelling", "bleeding", "ache", "sore", "chills", "fatigue", "dizziness"]
        
        # Check for mental health indicators in text
        has_mental_indicators = any(kw in text_lower for kw in mental_symptom_keywords)
        # Check for physical indicators
        has_physical_indicators = any(kw in text_lower for kw in physical_symptom_keywords) or len(symptoms) > 0
        
        # Classification
        mvpd = None
        mvpd_prob = None
        if self.mvpd_clf is not None:
            try:
                proba = self.mvpd_clf.predict_proba([text])[0]
                classes = list(self.mvpd_clf.classes_)
                prob_map = {classes[i]: float(proba[i]) for i in range(len(classes))}
                mvpd = max(prob_map, key=prob_map.get)
                mvpd_prob = prob_map.get(mvpd, None)
                # Override: if physical indicators present and classifier says mental with low confidence, prefer physical
                # BUT: don't override if we have strong mental health keywords (depression, ADHD, etc.)
                # Check for strong mental health indicators first
                strong_mental_indicators = (
                    "sad" in text_lower or "depressed" in text_lower or "depression" in text_lower or
                    "anxiety" in text_lower or "anxious" in text_lower or
                    "can't focus" in text_lower or "trouble focusing" in text_lower or
                    "feel sad" in text_lower or "always sad" in text_lower or "sad all the time" in text_lower
                )
                if has_physical_indicators and mvpd == "MENTAL" and (mvpd_prob or 0) < 0.7:
                    if not strong_mental_indicators:
                        mvpd = "PHYSICAL"
                        mvpd_prob = 0.8
            except Exception:
                mvpd = self.mvpd_clf.predict([text])[0]
                # Check for strong mental health indicators before overriding
                strong_mental_indicators = (
                    "sad" in text_lower or "depressed" in text_lower or "depression" in text_lower or
                    "anxiety" in text_lower or "anxious" in text_lower or
                    "can't focus" in text_lower or "trouble focusing" in text_lower or
                    "feel sad" in text_lower or "always sad" in text_lower or "sad all the time" in text_lower
                )
                if has_physical_indicators and mvpd == "MENTAL" and not strong_mental_indicators:
                    mvpd = "PHYSICAL"
        else:
            # Fallback: use heuristics
            # Check for strong mental health indicators first
            strong_mental_indicators = (
                "sad" in text_lower or "depressed" in text_lower or "depression" in text_lower or
                "anxiety" in text_lower or "anxious" in text_lower or
                "can't focus" in text_lower or "trouble focusing" in text_lower or
                "feel sad" in text_lower or "always sad" in text_lower or "sad all the time" in text_lower
            )
            if strong_mental_indicators:
                mvpd = "MENTAL"
                mvpd_prob = 0.75
            else:
                mvpd = "PHYSICAL" if has_physical_indicators else "MENTAL"
                mvpd_prob = 0.7
        
        subtype = None
        subtype_prob = None
        
        # First, try keyword-based heuristics for mental health subtypes (especially ADHD)
        # This helps catch cases where classifier might miss obvious mental health symptoms
        text_lower = text.lower()
        
        # ADHD keywords - check for word boundaries to avoid false matches
        adhd_keywords = ["focus", "concentrate", "concentration", "attention", "restless", "restlessness", "fidget", "fidgeting", "hyperactive", "hyperactivity", "distract", "distracted", "distraction", "impulsive", "impulsivity", "can't sit", "always moving", "can't focus", "trouble focusing"]
        adhd_count = sum(1 for kw in adhd_keywords if kw in text_lower)
        
        # Depression keywords
        depression_keywords = ["sad", "depressed", "depression", "hopeless", "worthless", "no energy", "fatigue", "tired", "sleep", "appetite", "suicidal", "feel sad", "always sad"]
        depression_count = sum(1 for kw in depression_keywords if kw in text_lower)
        
        # Strong depression indicators (these override physical indicators)
        strong_depression_phrases = ["feel sad", "always sad", "sad all the time", "no energy", "depressed", "depression"]
        has_strong_depression = any(phrase in text_lower for phrase in strong_depression_phrases)
        
        # If strong keyword matches, use them as fallback
        # For ADHD: need at least 2 keywords OR one strong match like "can't focus" + "restless"
        if adhd_count >= 2 and not has_physical_indicators:
            subtype = "ADHD"
            subtype_prob = 0.75
            # Override mvpd to MENTAL if it wasn't already
            if mvpd != "MENTAL":
                mvpd = "MENTAL"
                mvpd_prob = 0.8
        elif ("can't focus" in text_lower or "trouble focusing" in text_lower) and ("restless" in text_lower or "fidget" in text_lower) and not has_physical_indicators:
            # Strong ADHD indicators even with just 2 specific phrases
            subtype = "ADHD"
            subtype_prob = 0.8
            if mvpd != "MENTAL":
                mvpd = "MENTAL"
                mvpd_prob = 0.85
        elif depression_count >= 2:
            # Depression detection: if we have 2+ depression keywords, prioritize mental health
            # Even if physical indicators are present, depression takes precedence
            subtype = "DEPRESSION"
            subtype_prob = 0.75
            # Override mvpd to MENTAL if it wasn't already
            if mvpd != "MENTAL":
                mvpd = "MENTAL"
                mvpd_prob = 0.8
        elif has_strong_depression and ("sad" in text_lower or "depressed" in text_lower or "depression" in text_lower):
            # Strong depression phrase + sad/depressed keyword = depression
            subtype = "DEPRESSION"
            subtype_prob = 0.8
            if mvpd != "MENTAL":
                mvpd = "MENTAL"
                mvpd_prob = 0.85
        
        # Also run classifier if we're confident it's mental (or if keyword heuristics didn't match)
        if mvpd == "MENTAL" and self.ms_clf is not None and subtype is None:
            try:
                sp = self.ms_clf.predict_proba([text])[0]
                classes = list(self.ms_clf.classes_)
                idx = int(sp.argmax()) if hasattr(sp, "argmax") else max(range(len(sp)), key=lambda i: sp[i])
                potential_subtype = classes[idx]
                potential_prob = float(sp[idx])
                # Use classifier result if confidence is reasonable (lower threshold for mental health)
                if potential_prob >= 0.5:
                    subtype = potential_subtype
                    subtype_prob = potential_prob
            except Exception:
                try:
                    subtype = self.ms_clf.predict([text])[0]
                    subtype_prob = 0.6
                except Exception:
                    subtype = None
        return {
            "sentiment": sentiment,
            "emotion": emotion,
            "entities": ents,
            "mental_or_physical": mvpd,
            "mental_subtype": subtype,
            "mental_subtype_prob": subtype_prob,
            "mvpd_prob": mvpd_prob,
        }

    def diagnose(self, user_text: str) -> Dict[str, Any]:
        """
        Perform full diagnosis pipeline on user input.
        
        Steps:
        1. Analyze text (sentiment, entities, classification)
        2. Separate mental and physical symptoms
        3. Match physical symptoms to diseases
        4. Detect mental health conditions
        5. Score and rank diseases
        6. Attach precautions and treatments
        7. Calculate risk scores and triage advice
        
        Args:
            user_text: User's symptom description
        
        Returns:
            Dictionary with:
            - analysis: Full NLP analysis
            - symptoms: List of detected physical symptoms
            - suggestions: List of matched diseases with scores, treatments, precautions (physical)
            - mental_flag: Mental health indicator (if present)
            - mental_symptoms: List of mental health symptoms detected
        """
        analysis = self.analyze_text(user_text)
        all_symptoms = analysis["entities"]["symptoms"]
        
        # Separate mental and physical symptoms
        text_lower = user_text.lower()
        mental_symptom_keywords = ["anxiety", "anxious", "panic", "worry", "worried", "stress", "stressed", "depressed", "depression", "sad", "focus", "concentrate", "restless", "fidget", "hyperactive", "distract", "impulsive", "ocd", "obsessive", "compulsive", "ptsd", "trauma", "adhd", "aspergers", "autism"]
        
        # Identify mental health symptoms mentioned in text
        mental_symptoms_detected = []
        for kw in mental_symptom_keywords:
            if kw in text_lower:
                # Map to canonical mental health condition names (must match database names)
                if kw in ["anxiety", "anxious", "panic", "worry", "worried", "stress", "stressed"]:
                    if "anxiety" not in [m.lower() for m in mental_symptoms_detected]:
                        # Check what the actual disease name is in the database
                        if not self.tables["master"].empty:
                            dm = self.tables["master"]
                            # Try to find anxiety-related disease names
                            anxiety_names = dm[dm["disease_name"].str.lower().str.contains("anxiety", na=False)]["disease_name"].unique()
                            if len(anxiety_names) > 0:
                                mental_symptoms_detected.append(anxiety_names[0])  # Use the actual database name
                            else:
                                mental_symptoms_detected.append("ANXIETY")  # Fallback
                        else:
                            mental_symptoms_detected.append("ANXIETY")
                elif kw in ["depressed", "depression", "sad"]:
                    if "depression" not in [m.lower() for m in mental_symptoms_detected]:
                        mental_symptoms_detected.append("depression")
                elif kw in ["focus", "concentrate", "restless", "fidget", "hyperactive", "distract", "impulsive", "adhd"]:
                    if "adhd" not in [m.lower() for m in mental_symptoms_detected]:
                        mental_symptoms_detected.append("adhd")
                elif kw in ["ocd", "obsessive", "compulsive"]:
                    if "ocd" not in [m.lower() for m in mental_symptoms_detected]:
                        mental_symptoms_detected.append("ocd")
                elif kw in ["ptsd", "trauma"]:
                    if "ptsd" not in [m.lower() for m in mental_symptoms_detected]:
                        mental_symptoms_detected.append("ptsd")
                elif kw in ["aspergers", "autism"]:
                    if "aspergers" not in [m.lower() for m in mental_symptoms_detected]:
                        mental_symptoms_detected.append("aspergers")
        
        # Check if we have strong mental health indicators BEFORE filtering symptoms
        # This prevents ambiguous symptoms like "fatigue" from being matched to physical diseases
        # when we have clear mental health indicators
        has_strong_mental_health = (
            analysis.get("mental_subtype") is not None or
            analysis.get("mental_or_physical") == "MENTAL" and (analysis.get("mvpd_prob") or 0) >= 0.7
        )
        
        # Also check for strong depression/anxiety keywords in text
        text_lower_check = user_text.lower()
        strong_mental_keywords_present = (
            "sad" in text_lower_check or "depressed" in text_lower_check or "depression" in text_lower_check or
            "anxiety" in text_lower_check or "anxious" in text_lower_check or
            "feel sad" in text_lower_check or "always sad" in text_lower_check or "sad all the time" in text_lower_check
        )
        
        # Physical symptoms are those extracted by NER (from symptom vocabulary)
        # Filter out any symptoms that are mental health related
        # Also filter out ambiguous symptoms (like "fatigue") when we have strong mental health indicators
        physical_symptoms = []
        ambiguous_symptoms = ["fatigue", "tired", "sleep"]  # These can be mental or physical
        for symptom in all_symptoms:
            symptom_lower = symptom.lower().replace("_", " ")
            # Check if symptom is mental health related
            is_mental = any(mh in symptom_lower for mh in mental_symptom_keywords)
            # If we have strong mental health indicators, filter out ambiguous symptoms
            if has_strong_mental_health or strong_mental_keywords_present:
                is_ambiguous_mental = any(amb in symptom_lower for amb in ambiguous_symptoms)
                if is_ambiguous_mental:
                    continue  # Skip ambiguous symptoms when mental health is detected
            if not is_mental:
                physical_symptoms.append(symptom)
        
        # Disease matching for physical symptoms only
        # Skip physical disease matching entirely if we have strong mental health indicators and no clear physical symptoms
        suggestions: List[Dict] = []
        # Only run physical disease matching if:
        # - We have physical symptoms, AND
        # - Either no strong mental health indicators, OR we have both mental and physical (mixed case)
        should_run_physical_matching = (
            physical_symptoms and 
            not (has_strong_mental_health and strong_mental_keywords_present and len(physical_symptoms) == 0)
        )
        
        if should_run_physical_matching:
            suggestions = score_diseases_from_symptoms(
                physical_symptoms,
                self.tables["disease_symptoms"],
                self.tables["symptom_severity"],
                self.tables["master"],
                top_k=5,
            )
            suggestions = attach_precautions_and_treatments(suggestions, self.tables["disease_precautions"], self.tables["disease_treatments"])
            # Risk per suggestion
            for s in suggestions:
                s["risk_score"] = risk_score(
                    s["match_score"],
                    s.get("danger_level", ""),
                    analysis["sentiment"]["label"],
                    len(physical_symptoms),
                )
                s["triage"] = triage_advice(s["risk_score"], physical_symptoms, s.get("danger_level", ""))
        
        out = {
            "analysis": analysis,
            "symptoms": physical_symptoms,  # Physical symptoms only
            "suggestions": suggestions,  # Physical disease suggestions
            "mental_symptoms": mental_symptoms_detected,  # Mental health symptoms detected
        }
        
        # Attach mental note if mental health detected (either via classifier or keyword detection)
        if analysis.get("mental_subtype"):
            out["mental_flag"] = {"label": analysis["mental_subtype"], "prob": analysis.get("mental_subtype_prob")}
        elif mental_symptoms_detected:
            # If we detected mental symptoms via keywords but classifier didn't catch it, use the detected one
            # Use the first detected mental symptom as the subtype
            detected_subtype = mental_symptoms_detected[0].upper()
            out["mental_flag"] = {"label": detected_subtype, "prob": 0.7}
        
        return out

    def _generate_natural_response(self, diag: Dict[str, Any], session: Session, new_symptoms: List[str] = None) -> str:
        """
        Generate natural, conversational response like an LLM.
        
        Args:
            diag: Diagnosis dictionary with analysis, symptoms, and suggestions
            session: Conversation session object with accumulated symptoms
            new_symptoms: List of symptoms extracted from current turn only
        
        Returns:
            Natural language response string
        """
        analysis = diag["analysis"]
        physical_symptoms = diag["symptoms"]  # Physical symptoms only (for physical disease matching)
        mental_symptoms = diag.get("mental_symptoms", [])  # Mental health symptoms detected
        suggestions = diag.get("suggestions", [])  # Physical disease suggestions
        new_symptoms = new_symptoms or []
        
        parts = []
        
        # Separate mental and physical symptoms for acknowledgment
        # Physical symptoms are from diag["symptoms"] (already filtered)
        # Mental symptoms are from diag["mental_symptoms"] (keywords detected)
        has_mental = diag.get("mental_flag") is not None
        has_physical = len(physical_symptoms) > 0 or len(suggestions) > 0
        
        # Acknowledge symptoms - separate mental and physical if both present
        if has_mental and has_physical:
            # Mixed case: acknowledge both separately
            # Use new_symptoms for mental health symptoms if available, otherwise extract from text
            if new_symptoms:
                # Filter mental health symptoms from new_symptoms
                mental_symptom_list = [s for s in new_symptoms if isinstance(s, str) and (
                    "focus" in s.lower() or "restless" in s.lower() or "sad" in s.lower() or 
                    "anxiety" in s.lower() or "depression" in s.lower() or "worry" in s.lower() or
                    "energy" in s.lower() or "panic" in s.lower() or "stress" in s.lower() or
                    "fidget" in s.lower() or "hyperactive" in s.lower() or "distract" in s.lower()
                )]
                if mental_symptom_list:
                    if len(mental_symptom_list) == 1:
                        mental_symptom_text = mental_symptom_list[0]
                    elif len(mental_symptom_list) == 2:
                        mental_symptom_text = f"{mental_symptom_list[0]} and {mental_symptom_list[1]}"
                    else:
                        mental_symptom_text = f"{mental_symptom_list[0]}, {mental_symptom_list[1]}, and others"
                else:
                    # Fallback to disease name
                    mental_symptom_text = diag.get("mental_flag", {}).get("label", "mental health concerns")
            else:
                # Fallback: use disease name
                mental_symptom_text = diag.get("mental_flag", {}).get("label", "mental health concerns")
            physical_symptom_names = [s.replace("_", " ") for s in physical_symptoms]
            
            if len(physical_symptom_names) == 1:
                parts.append(f"Based on your description - {mental_symptom_text} (mental health) and {physical_symptom_names[0]} (physical health) - ")
            elif len(physical_symptom_names) == 2:
                parts.append(f"Based on your description - {mental_symptom_text} (mental health) and {physical_symptom_names[0]} and {physical_symptom_names[1]} (physical health) - ")
            else:
                parts.append(f"Based on your description - {mental_symptom_text} (mental health) and {physical_symptom_names[0]}, {physical_symptom_names[1]}, and others (physical health) - ")
        elif has_mental:
            # Pure mental health case - show symptoms, not disease name
            # Use new_symptoms if available (from current turn), otherwise extract from mental_symptoms
            if new_symptoms:
                # Use the symptoms from the current turn
                symptom_names = [s.replace("_", " ") if isinstance(s, str) else str(s) for s in new_symptoms]
                total_count = len(symptom_names)
                if total_count == 1:
                    parts.append(f"Based on your description - {symptom_names[0]} - ")
                elif total_count == 2:
                    parts.append(f"Based on the 2 symptoms you've described - {symptom_names[0]} and {symptom_names[1]} - ")
                else:
                    parts.append(f"Based on the {total_count} symptoms you've described - {symptom_names[0]}, {symptom_names[1]}, and others - ")
            elif mental_symptoms:
                # Fallback: use mental_symptoms from diagnosis
                symptom_names = [s.replace("_", " ") if isinstance(s, str) else str(s) for s in mental_symptoms]
                total_count = len(symptom_names)
                if total_count == 1:
                    parts.append(f"Based on your description - {symptom_names[0]} - ")
                elif total_count == 2:
                    parts.append(f"Based on the 2 symptoms you've described - {symptom_names[0]} and {symptom_names[1]} - ")
                else:
                    parts.append(f"Based on the {total_count} symptoms you've described - {symptom_names[0]}, {symptom_names[1]}, and others - ")
            else:
                # Last resort: use generic description
                parts.append("Based on your description - ")
        elif has_physical:
            # Pure physical case - use existing logic
            total_symptoms = len(session.collected_symptoms) if session.collected_symptoms else 0
            symptoms_to_display = new_symptoms if new_symptoms else []
            
            if session.collected_symptoms and len(session.collected_symptoms) > len(symptoms_to_display) and symptoms_to_display:
                all_symptom_names = [s.replace("_", " ") for s in session.collected_symptoms]
                total_count = len(all_symptom_names)
                
                if total_count == 1:
                    parts.append(f"Based on what you've described - {all_symptom_names[0]} - ")
                elif total_count == 2:
                    parts.append(f"Based on the 2 symptoms you've described - {all_symptom_names[0]} and {all_symptom_names[1]} - ")
                else:
                    parts.append(f"Based on the {total_count} symptoms you've described - {all_symptom_names[0]}, {all_symptom_names[1]}, and others - ")
            elif symptoms_to_display:
                symptom_names = [s.replace("_", " ") for s in symptoms_to_display]
                total_count = len(symptom_names)
                
                if total_count == 1:
                    parts.append(f"I understand you're experiencing {symptom_names[0]}.")
                elif total_count == 2:
                    parts.append(f"Based on the 2 symptoms you've described - {symptom_names[0]} and {symptom_names[1]} - ")
                else:
                    parts.append(f"Based on the {total_count} symptoms you've described - {symptom_names[0]}, {symptom_names[1]}, and others - ")
            elif session.collected_symptoms and suggestions:
                total_count = len(session.collected_symptoms)
                parts.append(f"Based on the {total_count} symptom{'s' if total_count != 1 else ''} you've shared, ")
        
        # Mental health diagnosis first (if present)
        if diag.get("mental_flag"):
            mf = diag["mental_flag"]
            mental_disease_name = mf['label']
            
            if has_physical:
                # Mixed case: show full mental health assessment first, then physical diagnosis
                parts.append(f"\n\n🧠 **Mental Health Assessment:**\nBased on your description, I notice indicators of {mental_disease_name}.")
                
                # Get mental health information if available
                if not self.tables["master"].empty:
                    dm = self.tables["master"]
                    row = dm[dm["disease_name"].str.lower() == mental_disease_name.lower()]
                    if not row.empty:
                        desc = str(row.iloc[0].get("description", ""))
                        if desc and len(desc) > 20:
                            desc_clean = desc.strip()
                            desc_lower = desc_clean.lower().strip()
                            disease_lower = mental_disease_name.lower().strip()
                            if desc_lower.startswith(disease_lower) or desc_lower.startswith(f"{disease_lower} is"):
                                parts.append(f"\n\n📋 **About {mental_disease_name}:**\n{desc_clean}")
                            else:
                                parts.append(f"\n\n📋 **About {mental_disease_name}:**\n{mental_disease_name} is {desc_clean.lower()}")
                        
                        # Get treatments if available
                        if not self.tables["disease_treatments"].empty:
                            trs = self.tables["disease_treatments"]
                            matching = trs[trs["disease_name"].str.lower() == mental_disease_name.lower()]
                            if not matching.empty:
                                ts = matching["treatment"].astype(str).unique().tolist()
                                ts = [t for t in ts if t and t.lower() not in ["nan", "none", ""]]
                                if ts:
                                    parts.append(f"\n\n💊 **Treatment Options for {mental_disease_name}:**")
                                    for treatment in ts:
                                        parts.append(f"  • {str(treatment).strip()}")
                        
                        # Get precautions if available
                        if not self.tables["disease_precautions"].empty:
                            pr = self.tables["disease_precautions"]
                            matching = pr[pr["disease_name"].str.lower() == mental_disease_name.lower()]
                            if not matching.empty:
                                ps = matching["precaution"].astype(str).unique().tolist()
                                ps = [p for p in ps if p and p.lower() not in ["nan", "none", ""]]
                                if ps:
                                    parts.append(f"\n\n🛡️ **Precautions & Self-Care for {mental_disease_name}:**")
                                    for precaution in ps:
                                        parts.append(f"  • {str(precaution).strip()}")
                
                # Add separator before physical diagnosis
                parts.append("\n\n---\n\n🏥 **Physical Health Diagnosis:**")
            # Pure mental health case: show simple note (as before, don't change)
            # This will be handled later in the code to maintain previous behavior
        
        # Physical diagnosis explanation
        if suggestions:
            top = suggestions[0]
            disease_name = top["disease_name"]
            risk = top["risk_score"]
            
            # Check if multiple diseases have similar scores (within 0.15) - ask for more symptoms
            similar_count = 0
            if len(suggestions) > 1:
                top_score = risk
                for s in suggestions[1:]:
                    if abs(s.get("risk_score", 0) - top_score) <= 0.15:
                        similar_count += 1
            
            # If more than 2 diseases have similar scores, ask for more info
            if similar_count >= 2:
                parts.append(get_multiple_conditions_prompt())
                # Still mention top candidates with bullet points
                top_3 = suggestions[:min(3, len(suggestions))]
                candidate_names = [s["disease_name"] for s in top_3]
                parts.append("\n\n🔍 **Possible Conditions:**")
                for name in candidate_names:
                    parts.append(f"  • {name}")
                # Don't return early - continue to show mental health if detected
                # The mental health parts are already added above, so we can continue
            
            # Natural explanation - only be confident if risk >= 0.75
            # If confidence is lower, indicate more diagnosis needed
            if risk >= 0.75:
                parts.append(f"these symptoms strongly suggest {disease_name}.")
            else:
                # Lower confidence - mention it's the most likely but need more info
                parts.append(f"these symptoms could indicate {disease_name}, but I need more information to be more certain.")
                parts.append(f"\n\n⚠️ **Note:** Based on what you've shared, {disease_name} is the most likely condition, but I'm not confident enough to make a definitive diagnosis. Please provide more symptoms for a more accurate assessment.")
            
            # Don't show description, treatments, or precautions automatically
            # These are only shown when explicitly asked via intents
        
        # Pure mental health case (no physical symptoms) - show simple note (as before, don't change)
        if diag.get("mental_flag") and not has_physical:
            mf = diag["mental_flag"]
            parts.append(f"\n\n🧠 **Mental Health Note:**\nI notice some indicators of {mf['label']} in your description. Mental health can sometimes affect physical symptoms, so it's worth discussing both with a healthcare provider.")
        
        # If no good match, ask for more info naturally (without asking about time or what makes things better/worse)
        if not suggestions or (suggestions and suggestions[0]["risk_score"] < 0.4):
            parts.append("To give you a more accurate assessment, are there any other symptoms you can tell me about?")
        
        # Join parts with newlines for better formatting, but keep sentences together
        # Convert list of parts to formatted string
        formatted_parts = []
        for part in parts:
            if part.strip():
                formatted_parts.append(part.strip())
        return "\n".join(formatted_parts)
    
    def _extract_disease_name_from_query(self, user_text: str) -> Optional[str]:
        """
        Extract disease name from user query if mentioned.
        First tries to match against known diseases, then extracts any capitalized disease-like name.
        
        Args:
            user_text: User's input message
            
        Returns:
            Disease name if found (from database or extracted), None otherwise
        """
        if self.tables["master"].empty:
            return None
        
        user_lower = user_text.lower()
        disease_names = self.tables["master"]["disease_name"].str.lower().unique().tolist()
        
        # First, check for exact matches against known diseases
        for disease in disease_names:
            # Check for exact word match (case-insensitive)
            if re.search(rf"\b{re.escape(disease)}\b", user_lower):
                # Get the original case from the table
                matching_row = self.tables["master"][self.tables["master"]["disease_name"].str.lower() == disease]
                if not matching_row.empty:
                    return matching_row.iloc[0]["disease_name"]
        
        # If no match found, try to extract a disease-like name from the query
        # Look for patterns like "for DiseaseName" or "treatment for DiseaseName"
        # Extract capitalized words/phrases that might be disease names
        # Pattern matches: single capitalized word (e.g., "RareDisease", "Pneumonia") or multiple words (e.g., "Rare Disease")
        # Note: patterns allow trailing punctuation (?, !, .) which will be stripped later
        patterns = [
            r'\bfor\s+([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*)[?!.]?\b',  # "for DiseaseName" or "for Rare Disease"
            r'\btreatment\s+for\s+([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*)[?!.]?\b',  # "treatment for DiseaseName"
            r'\bprecautions?\s+for\s+([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*)[?!.]?\b',  # "precautions for DiseaseName"
            r'\bwhat\s+is\s+([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*)[?!.]?\b',  # "what is DiseaseName"
            r'\babout\s+([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*)[?!.]?\b',  # "about DiseaseName"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, user_text, re.IGNORECASE)
            if match:
                potential_disease = match.group(1).strip()
                # Remove trailing punctuation (?, !, .)
                potential_disease = re.sub(r'[?!.]$', '', potential_disease).strip()
                if not potential_disease:
                    continue
                # Check if it's a known disease (case-insensitive)
                potential_lower = potential_disease.lower()
                for disease in disease_names:
                    if disease == potential_lower:
                        matching_row = self.tables["master"][self.tables["master"]["disease_name"].str.lower() == disease]
                        if not matching_row.empty:
                            return matching_row.iloc[0]["disease_name"]
                # If not found in database, return it anyway (will be handled as missing data)
                return potential_disease
        
        return None

    def respond(self, user_text: str) -> str:
        diag = self.diagnose(user_text)
        return self._generate_natural_response(diag, Session())

    def handle_turn(self, user_text: str, session: Session) -> str:
        """
        Process a single conversation turn with state management.
        
        This method:
        1. Detects user intent (greeting, ask_treatments, etc.)
        2. Extracts symptoms from current turn
        3. Accumulates symptoms in session (session.collected_symptoms is source of truth)
        4. Re-diagnoses with all accumulated symptoms for better accuracy
        5. Handles intents (treatments, precautions, etc.)
        6. Generates natural language response
        
        Args:
            user_text: User's input message
            session: Conversation session object (maintains state across turns)
        
        Returns:
            Natural language response string
        """
        intent = self.intent.detect(user_text)
        diag_current = self.diagnose(user_text)
        
        # Track new symptoms from this turn - only add if not already in session
        # Check if current turn is purely mental health BEFORE mixing with session
        # This prevents mixing physical symptoms from previous turns with new mental health symptoms
        current_has_strong_mental = (
            diag_current.get("mental_flag") is not None and
            diag_current.get("analysis", {}).get("mental_or_physical") == "MENTAL"
        )
        current_has_physical_symptoms = len(diag_current.get("suggestions", [])) > 0
        previous_was_physical = (
            len(session.collected_symptoms) > 0 and
            len(session.last_diagnosis.get("suggestions", [])) > 0  # Had physical matches
        )
        
        # Initialize new_symptoms_this_turn to avoid UnboundLocalError
        new_symptoms_this_turn = []
        
        # If current turn is purely mental health (no physical symptoms) and previous was physical, don't mix them
        # Treat as a new mental health conversation
        if current_has_strong_mental and not current_has_physical_symptoms and previous_was_physical:
            # Reset session for mental health conversation
            session.collected_symptoms = []
            diag = diag_current
            # Extract mental health symptoms from the current turn for display
            # Extract actual symptoms from user text, not disease names
            text_lower = user_text.lower()
            mental_keywords_found = []
            
            # ADHD symptoms
            if "focus" in text_lower or "concentrate" in text_lower or "can't focus" in text_lower or "trouble focusing" in text_lower:
                mental_keywords_found.append("trouble focusing")
            if "restless" in text_lower or "restlessness" in text_lower or "always restless" in text_lower:
                mental_keywords_found.append("restlessness")
            if "fidget" in text_lower or "fidgeting" in text_lower:
                mental_keywords_found.append("fidgeting")
            if "hyperactive" in text_lower or "hyperactivity" in text_lower:
                mental_keywords_found.append("hyperactivity")
            if "distract" in text_lower or "distracted" in text_lower:
                mental_keywords_found.append("difficulty staying focused")
            if "impulsive" in text_lower or "impulsivity" in text_lower:
                mental_keywords_found.append("impulsivity")
            
            # Depression symptoms
            if "sad" in text_lower or "feel sad" in text_lower or "always sad" in text_lower or "sad all the time" in text_lower:
                mental_keywords_found.append("feeling sad")
            if "depressed" in text_lower or "depression" in text_lower:
                mental_keywords_found.append("depression")
            if "no energy" in text_lower or "lack of energy" in text_lower:
                mental_keywords_found.append("lack of energy")
            if "hopeless" in text_lower:
                mental_keywords_found.append("feeling hopeless")
            if "worthless" in text_lower:
                mental_keywords_found.append("feeling worthless")
            if "tired" in text_lower and "sad" in text_lower:  # Only if combined with sad
                mental_keywords_found.append("fatigue")
            
            # Anxiety symptoms
            if "anxiety" in text_lower or "anxious" in text_lower:
                mental_keywords_found.append("anxiety")
            if "panic" in text_lower:
                mental_keywords_found.append("panic")
            if "worry" in text_lower or "worried" in text_lower:
                mental_keywords_found.append("excessive worry")
            if "stress" in text_lower or "stressed" in text_lower:
                mental_keywords_found.append("stress")
            
            # Remove duplicates while preserving order
            seen = set()
            unique_symptoms = []
            for symptom in mental_keywords_found:
                if symptom not in seen:
                    seen.add(symptom)
                    unique_symptoms.append(symptom)
            new_symptoms_this_turn = unique_symptoms
        else:
            # Normal flow: accumulate symptoms and re-diagnose
            # For mental health cases (pure or mixed), extract symptoms from text
            if current_has_strong_mental:
                # Extract mental health symptoms from text (works for both pure and mixed cases)
                text_lower = user_text.lower()
                mental_keywords_found = []
                
                # ADHD symptoms
                if "focus" in text_lower or "concentrate" in text_lower or "can't focus" in text_lower or "trouble focusing" in text_lower:
                    mental_keywords_found.append("trouble focusing")
                if "restless" in text_lower or "restlessness" in text_lower or "always restless" in text_lower:
                    mental_keywords_found.append("restlessness")
                if "fidget" in text_lower or "fidgeting" in text_lower:
                    mental_keywords_found.append("fidgeting")
                if "hyperactive" in text_lower or "hyperactivity" in text_lower:
                    mental_keywords_found.append("hyperactivity")
                if "distract" in text_lower or "distracted" in text_lower:
                    mental_keywords_found.append("difficulty staying focused")
                if "impulsive" in text_lower or "impulsivity" in text_lower:
                    mental_keywords_found.append("impulsivity")
                
                # Depression symptoms
                if "sad" in text_lower or "feel sad" in text_lower or "always sad" in text_lower or "sad all the time" in text_lower:
                    mental_keywords_found.append("feeling sad")
                if "depressed" in text_lower or "depression" in text_lower:
                    mental_keywords_found.append("depression")
                if "no energy" in text_lower or "lack of energy" in text_lower:
                    mental_keywords_found.append("lack of energy")
                if "hopeless" in text_lower:
                    mental_keywords_found.append("feeling hopeless")
                if "worthless" in text_lower:
                    mental_keywords_found.append("feeling worthless")
                if "tired" in text_lower and "sad" in text_lower:
                    mental_keywords_found.append("fatigue")
                
                # Anxiety symptoms
                if "anxiety" in text_lower or "anxious" in text_lower:
                    mental_keywords_found.append("anxiety")
                if "panic" in text_lower:
                    mental_keywords_found.append("panic")
                if "worry" in text_lower or "worried" in text_lower:
                    mental_keywords_found.append("excessive worry")
                if "stress" in text_lower or "stressed" in text_lower:
                    mental_keywords_found.append("stress")
                
                # Remove duplicates while preserving order
                seen = set()
                unique_symptoms = []
                for symptom in mental_keywords_found:
                    if symptom not in seen:
                        seen.add(symptom)
                        unique_symptoms.append(symptom)
                new_symptoms_this_turn = unique_symptoms
                
                # Also accumulate physical symptoms if present
                if diag_current["symptoms"]:
                    for s in diag_current["symptoms"]:
                        if s not in session.collected_symptoms:
                            session.collected_symptoms.append(s)
            else:
                # Physical symptoms only: accumulate normally
                if diag_current["symptoms"]:
                    for s in diag_current["symptoms"]:
                        if s not in session.collected_symptoms:
                            session.collected_symptoms.append(s)
                            new_symptoms_this_turn.append(s)
            
            # Re-diagnose with accumulated symptoms for better recall
            if session.collected_symptoms:
                combined_text = " ".join(session.collected_symptoms).replace("_", " ")
                diag = self.diagnose(combined_text)
            else:
                diag = diag_current
        
        previous_top = session.last_disease
        previous_risk = session.last_diagnosis.get("suggestions", [{}])[0].get("risk_score", 0) if session.last_diagnosis.get("suggestions") else 0
        
        session.last_diagnosis = diag
        top = diag["suggestions"][0] if diag["suggestions"] else None
        # Preserve last_disease if current diagnosis is empty but we had a previous disease
        # This is important for intents like "ask_precautions" where user doesn't provide new symptoms
        if top:
            session.last_disease = top["disease_name"]
        # If no current diagnosis but we have a previous disease, keep it (don't overwrite with None)
        # Only set to None if we truly have no disease information
        elif not top and not session.last_disease:
            session.last_disease = None
        # else: keep session.last_disease as is (preserve previous value)
        
        current_risk = top["risk_score"] if top else 0
        session.last_risk_score = current_risk
        
        # Preserve last_suggestions if current diagnosis is empty but we had previous suggestions
        if diag.get("suggestions"):
            session.last_suggestions = diag.get("suggestions", [])
        # If no current suggestions but we have previous suggestions, keep them (don't overwrite with empty)
        # Only set to empty if we truly have no suggestions
        elif not diag.get("suggestions") and not session.last_suggestions:
            session.last_suggestions = []
        # else: keep session.last_suggestions as is (preserve previous value)

        if intent == "greeting":
            return "Hello! I'm here to help assess your symptoms. Please tell me what you're experiencing - for example, you might say something like 'I have a high fever and cough' or 'I've been feeling chest pain and shortness of breath.'"
        if intent == "goodbye":
            return "Take care, and remember to seek professional medical attention if your symptoms worsen or if you're concerned. I hope you feel better soon!"
        if intent == "ask_treatments":
            # First, check if user mentioned a specific disease name
            specific_disease = self._extract_disease_name_from_query(user_text)
            
            if specific_disease:
                # User asked for treatment for a specific disease - check if it exists in database
                dn = specific_disease
                # Verify the disease exists in treatments database
                if self.tables["disease_treatments"].empty:
                    return get_missing_data_response("treatment", dn)
                trs = self.tables["disease_treatments"]
                matching = trs[trs["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    # Disease not found in database - return missing data response
                    return get_missing_data_response("treatment", dn)
                
                # Disease exists - provide it directly
                # Maintain conversation context by acknowledging previous discussion
                context_note = ""
                if session.last_disease and session.last_disease.lower() != specific_disease.lower():
                    context_note = f"\n\n💡 **Note:** Based on your earlier symptoms, {session.last_disease} was also a possibility, but here's the treatment information for {specific_disease} as you requested."
            else:
                # No specific disease mentioned - use the most likely condition from diagnosis
                if not session.last_suggestions or len(session.last_suggestions) == 0:
                    return "I'd be happy to discuss treatments! First, could you share your symptoms so I can identify the most likely condition?"
                
                # Get the most likely condition (top suggestion)
                top_suggestion = session.last_suggestions[0]
                dn = top_suggestion.get("disease_name")
                if not dn:
                    return "I'd be happy to discuss treatments! First, could you share your symptoms so I can identify the most likely condition?"
                
                # Check if ANY of the suggested conditions have >= 75% confidence
                has_confident_diagnosis = any(s.get("risk_score", 0) >= 0.75 for s in session.last_suggestions)
                context_note = ""
                if not has_confident_diagnosis:
                    # None of the conditions are >= 75% confident - add warning
                    context_note = f"\n\n⚠️ **Important Note:** I need more diagnostic information to give a more precise answer. The treatment below is for the most likely condition ({dn}), but please provide more symptoms or consult with a healthcare provider for a proper diagnosis and personalized treatment plan."
            
            # Get treatment for the disease (either specific or most likely)
            # Note: If specific_disease was found above, we already checked and have matching
            if not specific_disease:
                # Only check database if we didn't already check (for most likely condition path)
                if self.tables["disease_treatments"].empty:
                    return get_missing_data_response("treatment", dn)
                trs = self.tables["disease_treatments"]
                # Case-insensitive matching
                matching = trs[trs["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    return get_missing_data_response("treatment", dn)
            else:
                # We already have matching from the specific_disease check above
                trs = self.tables["disease_treatments"]
                matching = trs[trs["disease_name"].str.lower() == dn.lower()]
            
            ts = matching["treatment"].astype(str).unique().tolist()
            ts = [t for t in ts if t and t.lower() not in ["nan", "none", ""]]  # Show all treatments
            if not ts:
                return get_missing_data_response("treatment", dn)
            
            # Format treatments with bullet points
            response = f"For {dn}, here are the treatment options:\n\n💊 **Treatment Options:**"
            for treatment in ts:
                response += f"\n  • {str(treatment).strip()}"
            
            # Add context note if needed (either for specific disease or low confidence)
            if context_note:
                response += context_note
            else:
                response += "\n\nHowever, it's important to consult with a healthcare provider for a proper diagnosis and personalized treatment plan."
            
            return response
        if intent == "ask_precautions":
            # First, check if user mentioned a specific disease name
            specific_disease = self._extract_disease_name_from_query(user_text)
            
            if specific_disease:
                # User asked for precautions for a specific disease - check if it exists in database
                dn = specific_disease
                # Verify the disease exists in precautions database
                if self.tables["disease_precautions"].empty:
                    return get_missing_data_response("precaution", dn)
                pr = self.tables["disease_precautions"]
                matching = pr[pr["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    # Disease not found in database - return missing data response
                    return get_missing_data_response("precaution", dn)
                
                # Disease exists - provide it directly
                # Maintain conversation context by acknowledging previous discussion
                context_note = ""
                if session.last_disease and session.last_disease.lower() != specific_disease.lower():
                    context_note = f"\n\n💡 **Note:** Based on your earlier symptoms, {session.last_disease} was also a possibility, but here are the precautions for {specific_disease} as you requested."
            else:
                # No specific disease mentioned - use the most likely condition from diagnosis
                if not session.last_suggestions or len(session.last_suggestions) == 0:
                    # If no suggestions but we have a last_disease, use that
                    if session.last_disease:
                        dn = session.last_disease
                    else:
                        return "I can provide precautions once I understand your symptoms. Could you describe what you're experiencing?"
                else:
                    # Get the most likely condition (top suggestion)
                    top_suggestion = session.last_suggestions[0]
                    dn = top_suggestion.get("disease_name")
                    if not dn:
                        # Fallback to last_disease if available
                        if session.last_disease:
                            dn = session.last_disease
                        else:
                            return "I can provide precautions once I understand your symptoms. Could you describe what you're experiencing?"
                
                # Check if ANY of the suggested conditions have >= 75% confidence
                context_note = ""
                if not session.last_suggestions or len(session.last_suggestions) == 0:
                    # Using last_disease without current suggestions - add note
                    context_note = f"\n\n💡 **Note:** These precautions are for {dn}, which was identified as the most likely condition based on your previous symptoms. If your symptoms have changed, please provide an update for a more accurate assessment."
                else:
                    has_confident_diagnosis = any(s.get("risk_score", 0) >= 0.75 for s in session.last_suggestions)
                    if not has_confident_diagnosis:
                        # None of the conditions are >= 75% confident - add warning
                        context_note = f"\n\n⚠️ **Important Note:** I need more diagnostic information to give a more precise answer. The precautions below are for the most likely condition ({dn}), but please provide more symptoms or consult with a healthcare provider for a proper diagnosis and personalized treatment plan."
            
            # Get precautions for the disease (either specific or most likely)
            # Note: If specific_disease was found above, we already checked and have matching
            if not specific_disease:
                # Only check database if we didn't already check (for most likely condition path)
                if self.tables["disease_precautions"].empty:
                    return get_missing_data_response("precaution", dn)
                pr = self.tables["disease_precautions"]
                # Case-insensitive matching
                matching = pr[pr["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    return get_missing_data_response("precaution", dn)
            else:
                # We already have matching from the specific_disease check above
                pr = self.tables["disease_precautions"]
                matching = pr[pr["disease_name"].str.lower() == dn.lower()]
            
            ps = matching["precaution"].astype(str).unique().tolist()
            ps = [p for p in ps if p and p.lower() not in ["nan", "none", ""]]  # Show all precautions
            if not ps:
                return get_missing_data_response("precaution", dn)
            # Format precautions with bullet points
            response = f"To help manage {dn}, here are the recommended precautions:\n\n🛡️ **Precautions & Self-Care:**"
            for precaution in ps:
                response += f"\n  • {str(precaution).strip()}"
            
            # Add context note if needed (either for specific disease or low confidence)
            if context_note:
                response += context_note
            else:
                response += "\n\nThese precautions can help alleviate symptoms and prevent complications."
            return response
        if intent == "ask_description":
            # First, check if user mentioned a specific disease name
            specific_disease = self._extract_disease_name_from_query(user_text)
            
            if specific_disease:
                # User asked for description of a specific disease - check if it exists in database
                dn = specific_disease
                # Verify the disease exists in master database
                if self.tables["master"].empty:
                    return get_missing_data_response("description", dn)
                dm = self.tables["master"]
                row = dm[dm["disease_name"].str.lower() == dn.lower()]
                if row.empty:
                    # Disease not found in database - return missing data response
                    return get_missing_data_response("description", dn)
                
                # Disease exists - provide it directly
                # Maintain conversation context by acknowledging previous discussion
                context_note = ""
                if session.last_disease and session.last_disease.lower() != specific_disease.lower():
                    context_note = f"\n\n💡 **Note:** Based on your earlier symptoms, {session.last_disease} was also a possibility, but here's information about {specific_disease} as you requested."
            else:
                # No specific disease mentioned - use the most likely condition from diagnosis
                if not session.last_suggestions or len(session.last_suggestions) == 0:
                    return "I'd be happy to explain! Could you first tell me about your symptoms so I can identify what condition we're discussing?"
                
                # Get the most likely condition (top suggestion)
                top_suggestion = session.last_suggestions[0]
                dn = top_suggestion.get("disease_name")
                if not dn:
                    return "I'd be happy to explain! Could you first tell me about your symptoms so I can identify what condition we're discussing?"
                
                # Check if ANY of the suggested conditions have >= 75% confidence
                has_confident_diagnosis = any(s.get("risk_score", 0) >= 0.75 for s in session.last_suggestions)
                context_note = ""
                if not has_confident_diagnosis:
                    # None of the conditions are >= 75% confident - add warning
                    context_note = f"\n\n⚠️ **Important Note:** I need more diagnostic information to give a more precise answer. Based on your symptoms, none of the possible conditions have reached 75% confidence. The description below is for the most likely condition ({dn}), but please provide more symptoms or consult with a healthcare provider for a proper diagnosis and personalized treatment plan."
            
            # Get description for the disease (either specific or most likely)
            # Note: If specific_disease was found above, we already checked and have row
            if not specific_disease:
                # Only check database if we didn't already check (for most likely condition path)
                if self.tables["master"].empty:
                    return get_missing_data_response("description", dn)
                dm = self.tables["master"]
                # Case-insensitive matching
                row = dm[dm["disease_name"].str.lower() == dn.lower()]
                if row.empty:
                    return get_missing_data_response("description", dn)
            else:
                # We already have row from the specific_disease check above
                dm = self.tables["master"]
                row = dm[dm["disease_name"].str.lower() == dn.lower()]
            
            desc = str(row.iloc[0].get("description", ""))
            if not desc or desc.lower() in ["nan", "none", ""]:
                return get_missing_data_response("description", dn)
            
            # Fix linguistic error: avoid "Common cold is the common cold is..." or "Common cold is common cold is..."
            desc_lower = desc.lower().strip()
            disease_lower = dn.lower().strip()
            
            # Check for repetition patterns and clean them up
            # Pattern 1: "the common cold is the common cold is..." or "the common cold is common cold is..."
            pattern1 = f"the {disease_lower} is the {disease_lower}"
            pattern2 = f"the {disease_lower} is {disease_lower}"
            pattern3 = f"{disease_lower} is {disease_lower}"
            pattern4 = f"{disease_lower} is the {disease_lower}"
            
            cleaned_desc = None
            if desc_lower.startswith(pattern1):
                # Remove "the common cold is the common cold" -> keep the rest
                cleaned_desc = desc[len(pattern1):].strip()
                if cleaned_desc.startswith(" is "):
                    cleaned_desc = cleaned_desc[4:].strip()
                elif cleaned_desc.startswith("is "):
                    cleaned_desc = cleaned_desc[3:].strip()
                cleaned_desc = f"{dn} is {cleaned_desc}"
            elif desc_lower.startswith(pattern2):
                # Remove "the common cold is common cold" -> keep the rest
                cleaned_desc = desc[len(pattern2):].strip()
                if cleaned_desc.startswith(" is "):
                    cleaned_desc = cleaned_desc[4:].strip()
                elif cleaned_desc.startswith("is "):
                    cleaned_desc = cleaned_desc[3:].strip()
                cleaned_desc = f"{dn} is {cleaned_desc}"
            elif desc_lower.startswith(pattern3):
                # Remove "common cold is common cold" -> keep the rest
                cleaned_desc = desc[len(pattern3):].strip()
                if cleaned_desc.startswith(" is "):
                    cleaned_desc = cleaned_desc[4:].strip()
                elif cleaned_desc.startswith("is "):
                    cleaned_desc = cleaned_desc[3:].strip()
                cleaned_desc = f"{dn} is {cleaned_desc}"
            elif desc_lower.startswith(pattern4):
                # Remove "common cold is the common cold" -> keep the rest
                cleaned_desc = desc[len(pattern4):].strip()
                if cleaned_desc.startswith(" is "):
                    cleaned_desc = cleaned_desc[4:].strip()
                elif cleaned_desc.startswith("is "):
                    cleaned_desc = cleaned_desc[3:].strip()
                cleaned_desc = f"{dn} is {cleaned_desc}"
            
            # Use cleaned description if we found a repetition pattern, otherwise use original logic
            if cleaned_desc:
                response = f"📋 **About {dn}:**\n\n{cleaned_desc}"
            # Check if description already starts with disease name (with or without "the")
            elif desc_lower.startswith(disease_lower) or desc_lower.startswith(f"the {disease_lower}"):
                # Description already includes disease name - use it as-is
                response = f"📋 **About {dn}:**\n\n{desc}"
            elif desc_lower.startswith(f"{disease_lower} is") or desc_lower.startswith(f"the {disease_lower} is"):
                # Description starts with "disease is" or "the disease is" - use it as-is
                response = f"📋 **About {dn}:**\n\n{desc}"
            else:
                # Description doesn't start with disease name - add it naturally
                # Capitalize first letter of description
                desc_capitalized = desc[0].upper() + desc[1:] if len(desc) > 0 else desc
                response = f"📋 **About {dn}:**\n\n{dn} is {desc_capitalized.lower()}"
            
            # Add context note if needed (either for specific disease or low confidence)
            if context_note:
                response += context_note
            else:
                response += " This is general information - a healthcare provider can give you a proper diagnosis based on your specific situation."
            
            return response
        if intent == "ask_symptoms":
            # First, check if user mentioned a specific disease name
            specific_disease = self._extract_disease_name_from_query(user_text)
            
            if specific_disease:
                # User asked for symptoms of a specific disease - check if it exists in database
                dn = specific_disease
                # Verify the disease exists in symptoms database
                if self.tables["disease_symptoms"].empty:
                    return get_missing_data_response("symptoms", dn)
                ds = self.tables["disease_symptoms"]
                matching = ds[ds["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    # Disease not found in database - return missing data response
                    return get_missing_data_response("symptoms", dn)
                
                # Disease exists - provide symptoms directly
                # Maintain conversation context by acknowledging previous discussion
                context_note = ""
                if session.last_disease and session.last_disease.lower() != specific_disease.lower():
                    context_note = f"\n\n💡 **Note:** Based on your earlier symptoms, {session.last_disease} was also a possibility, but here are the symptoms for {specific_disease} as you requested."
            else:
                # No specific disease mentioned - use the most likely condition from diagnosis
                if not session.last_suggestions or len(session.last_suggestions) == 0:
                    return "I'd be happy to tell you about symptoms! First, could you share your symptoms so I can identify the most likely condition?"
                
                # Get the most likely condition (top suggestion)
                top_suggestion = session.last_suggestions[0]
                dn = top_suggestion.get("disease_name")
                if not dn:
                    return "I'd be happy to tell you about symptoms! First, could you share your symptoms so I can identify the most likely condition?"
                
                # Check if ANY of the suggested conditions have >= 75% confidence
                has_confident_diagnosis = any(s.get("risk_score", 0) >= 0.75 for s in session.last_suggestions)
                context_note = ""
                if not has_confident_diagnosis:
                    # None of the conditions are >= 75% confident - add warning
                    context_note = f"\n\n⚠️ **Important Note:** I need more diagnostic information to give a more precise answer. The symptoms below are for the most likely condition ({dn}), but please provide more symptoms or consult with a healthcare provider for a proper diagnosis and personalized treatment plan."
            
            # Get symptoms for the disease (either specific or most likely)
            # Note: If specific_disease was found above, we already checked and have matching
            if not specific_disease:
                # Only check database if we didn't already check (for most likely condition path)
                if self.tables["disease_symptoms"].empty:
                    return get_missing_data_response("symptoms", dn)
                ds = self.tables["disease_symptoms"]
                # Case-insensitive matching
                matching = ds[ds["disease_name"].str.lower() == dn.lower()]
                if matching.empty:
                    return get_missing_data_response("symptoms", dn)
            else:
                # We already have matching from the specific_disease check above
                ds = self.tables["disease_symptoms"]
                matching = ds[ds["disease_name"].str.lower() == dn.lower()]
            
            symptoms_list = matching["symptom"].astype(str).unique().tolist()
            symptoms_list = [s for s in symptoms_list if s and s.lower() not in ["nan", "none", ""]]
            if not symptoms_list:
                return get_missing_data_response("symptoms", dn)
            
            # Format symptoms with bullet points
            response = f"🔍 **Symptoms of {dn}:**\n\n"
            for symptom in symptoms_list:
                symptom_display = str(symptom).strip().replace("_", " ")
                response += f"  • {symptom_display}\n"
            
            # Add context note if needed (either for specific disease or low confidence)
            if context_note:
                response += context_note
            else:
                response += "\n\nThese are common symptoms associated with this condition. If you're experiencing any of these, please consult with a healthcare provider for proper evaluation."
            
            return response
        if intent == "ask_triage":
            # Use session state if available (from previous diagnosis)
            suggestions_to_use = session.last_suggestions if session.last_suggestions else diag.get("suggestions", [])
            
            if suggestions_to_use and len(suggestions_to_use) > 0:
                top = suggestions_to_use[0]
                risk = top.get("risk_score", 0)
                triage = top.get("triage", "")
                disease_name = top.get("disease_name", "your condition")
                symptoms_list = session.collected_symptoms if session.collected_symptoms else diag.get("symptoms", [])
                danger_level = top.get("danger_level", "")
                
                # If triage is not set, generate it
                if not triage:
                    triage = triage_advice(risk, symptoms_list, danger_level)
                
                # Format risk score as percentage
                risk_percent = int(risk * 100)
                
                # Build response with risk assessment
                response = f"📊 **Risk Assessment:**\n\n"
                response += f"Based on your symptoms suggesting **{disease_name}**, your risk score is **{risk_percent}%**.\n\n"
                
                if risk >= 0.7:
                    response += f"⚠️ **This appears to be a serious condition that requires prompt medical attention.**\n\n"
                elif risk >= 0.5:
                    response += f"⚠️ **You should consult a healthcare provider soon.**\n\n"
                else:
                    response += f"ℹ️ **While this may not be immediately urgent, it's still wise to see a doctor.**\n\n"
                
                response += f"**Recommendation:** {triage}"
                return response
            return "To assess how urgent your situation is, I need to understand your symptoms first. Could you describe what you're experiencing?"

        # Default: provide symptoms / mixed input - use natural response
        # Check if diagnosis evolved (became clearer)
        diagnosis_evolved = False
        if previous_top and top and previous_top != top["disease_name"]:
            diagnosis_evolved = True
        elif previous_risk < 0.5 and current_risk >= 0.5:
            diagnosis_evolved = True
        elif previous_risk < 0.7 and current_risk >= 0.7:
            diagnosis_evolved = True
        
        # Use current turn's symptoms for display - ensure we use all symptoms from current input
        # For mental health cases, prefer new_symptoms_this_turn (which contains extracted mental health symptoms)
        # For physical cases, use diag_current["symptoms"]
        if current_has_strong_mental and new_symptoms_this_turn:
            # Use extracted mental health symptoms
            current_turn_symptoms = new_symptoms_this_turn
        else:
            # Use physical symptoms from diagnosis
            current_turn_symptoms = diag_current.get("symptoms", [])
            if not current_turn_symptoms:
                current_turn_symptoms = new_symptoms_this_turn
        resp = self._generate_natural_response(diag, session, current_turn_symptoms)
        
        # Add evolution acknowledgment if diagnosis became clearer
        # Only show "With this additional information" if there was a previous diagnosis (not at conversation start)
        if diagnosis_evolved and new_symptoms_this_turn and previous_top is not None:
            resp = resp.replace("Based on what you've described", "With this additional information, based on what you've described")
            if top and previous_top and previous_top != top["disease_name"]:
                # Always add on a new line to avoid formatting issues with bullet points
                # Check if response ends with a bullet point or newline
                resp = resp.rstrip()  # Remove trailing whitespace
                resp += f"\n\nThe diagnosis is now clearer - {top['disease_name']} is the most likely condition."
        
        if not session.collected_symptoms and not diag.get("suggestions"):
            resp += f" {get_more_symptoms_prompt()}"
        return resp


