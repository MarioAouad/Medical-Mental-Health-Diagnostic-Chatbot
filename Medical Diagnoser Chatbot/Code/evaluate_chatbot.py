"""
Evaluation script for Medical Chatbot.
Calculates accuracy, precision, recall, and F1-score for various chatbot tasks.

This script evaluates:
1. Mental vs Physical Classification
2. Mental Health Subtype Classification
3. Disease Matching (Top-1 and Top-3 accuracy)
4. Risk Score Prediction (if ground truth available)
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from app.chatbot import MedicalChatbot
from app.data_loader import load_all


class ChatbotEvaluator:
    """Evaluates chatbot performance on various tasks."""
    
    def __init__(self):
        """Initialize chatbot for evaluation."""
        print("Initializing chatbot for evaluation...")
        self.chatbot = MedicalChatbot()
        self.tables = load_all()
        print("Chatbot initialized.\n")
    
    def evaluate_mental_vs_physical(
        self, 
        test_data: pd.DataFrame = None,
        use_mental_posts: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate mental vs physical classification.
        
        Args:
            test_data: Optional DataFrame with 'text' and 'label' columns
            use_mental_posts: If True, use mental health posts as test data
        
        Returns:
            Dictionary with accuracy, precision, recall, F1-score
        """
        print("="*70)
        print("Evaluating Mental vs Physical Classification")
        print("="*70)
        
        if test_data is None and use_mental_posts:
            # Use mental health posts as test data
            mental_posts = self.tables.get("mental_posts", pd.DataFrame())
            if not mental_posts.empty:
                test_data = mental_posts.copy()
                test_data["text"] = (
                    test_data.get("title", "").fillna("").astype(str) + " " + 
                    test_data.get("body", "").fillna("").astype(str)
                ).str.strip()
                test_data = test_data[test_data["text"].str.len() > 20]
                test_data["label"] = "MENTAL"
                # Add physical examples from disease symptoms (not descriptions)
                # Create symptom-based text like "I have fever, cough, chest pain"
                disease_symptoms = self.tables.get("disease_symptoms", pd.DataFrame())
                if not disease_symptoms.empty:
                    # Group symptoms by disease
                    physical_examples = []
                    for disease_name, group in disease_symptoms.groupby("disease_name"):
                        symptoms = group["symptom"].dropna().astype(str).tolist()
                        # Filter out invalid symptoms
                        symptoms = [s for s in symptoms if s.lower() not in ["nan", "none", ""] and len(s.strip()) > 0]
                        if len(symptoms) >= 2:  # Need at least 2 symptoms
                            # Create natural language text from symptoms
                            symptom_text = "I have " + ", ".join(symptoms[:5])  # Use up to 5 symptoms
                            if len(symptom_text) > 20:  # Ensure meaningful length
                                physical_examples.append({
                                    "text": symptom_text,
                                    "label": "PHYSICAL",
                                    "disease_name": disease_name
                                })
                    
                    if physical_examples:
                        physical_data = pd.DataFrame(physical_examples)
                        # Sample equal amounts (increased limit for better evaluation)
                        # Use more samples if available, but ensure balanced classes
                        max_samples_per_class = min(len(test_data), len(physical_data), 1000)
                        test_data = pd.concat([
                            test_data.sample(max_samples_per_class, random_state=42),
                            physical_data.sample(max_samples_per_class, random_state=42)
                        ])
        
        if test_data is None or test_data.empty:
            return {"error": "No test data available"}
        
        # Get predictions
        texts = test_data["text"].astype(str).tolist()
        true_labels = test_data["label"].astype(str).tolist()
        
        predictions = []
        for text in texts:
            try:
                analysis = self.chatbot.analyze_text(text)
                pred = analysis.get("mental_or_physical", "PHYSICAL")
                predictions.append(pred)
            except Exception as e:
                predictions.append("PHYSICAL")
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        report = classification_report(true_labels, predictions, output_dict=True, zero_division=0)
        cm = confusion_matrix(true_labels, predictions)
        
        # Get class labels in the order used by confusion_matrix (sorted unique labels)
        unique_labels = sorted(set(true_labels + predictions))
        
        results = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_labels": unique_labels,
            "num_samples": len(test_data)
        }
        
        print(f"\nResults:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  Samples:   {len(test_data)}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nClassification Report:")
        print(classification_report(true_labels, predictions, zero_division=0))
        
        return results
    
    def evaluate_mental_subtype(
        self,
        test_data: pd.DataFrame = None
    ) -> Dict[str, Any]:
        """
        Evaluate mental health subtype classification.
        
        Args:
            test_data: Optional DataFrame with 'text' and 'label' columns
        
        Returns:
            Dictionary with accuracy, precision, recall, F1-score
        """
        print("\n" + "="*70)
        print("Evaluating Mental Health Subtype Classification")
        print("="*70)
        
        if test_data is None:
            # Use mental health posts
            mental_posts = self.tables.get("mental_posts", pd.DataFrame())
            if not mental_posts.empty:
                test_data = mental_posts.copy()
                test_data["text"] = (
                    test_data.get("title", "").fillna("").astype(str) + " " + 
                    test_data.get("body", "").fillna("").astype(str)
                ).str.strip()
                test_data = test_data[test_data["text"].str.len() > 20]
                # Filter to known subtypes
                valid_labels = ["ADHD", "OCD", "ASPERGERS", "DEPRESSION", "PTSD"]
                test_data = test_data[test_data["label"].isin(valid_labels)]
                # Sample up to 200 per class
                sampled = []
                for label in valid_labels:
                    label_data = test_data[test_data["label"] == label]
                    if len(label_data) > 200:
                        sampled.append(label_data.sample(200, random_state=42))
                    else:
                        sampled.append(label_data)
                test_data = pd.concat(sampled) if sampled else pd.DataFrame()
        
        if test_data is None or test_data.empty:
            return {"error": "No test data available"}
        
        # Get predictions
        texts = test_data["text"].astype(str).tolist()
        true_labels = test_data["label"].astype(str).tolist()
        
        predictions = []
        for text in texts:
            try:
                analysis = self.chatbot.analyze_text(text)
                pred = analysis.get("mental_subtype")
                if pred is None:
                    pred = "UNKNOWN"
                predictions.append(pred)
            except Exception as e:
                predictions.append("UNKNOWN")
        
        # Filter out UNKNOWN for main metrics
        valid_indices = [i for i, p in enumerate(predictions) if p != "UNKNOWN"]
        if len(valid_indices) < 10:
            return {"error": "Too few valid predictions"}
        
        valid_true = [true_labels[i] for i in valid_indices]
        valid_pred = [predictions[i] for i in valid_indices]
        
        # Calculate metrics
        accuracy = accuracy_score(valid_true, valid_pred)
        precision = precision_score(valid_true, valid_pred, average='weighted', zero_division=0)
        recall = recall_score(valid_true, valid_pred, average='weighted', zero_division=0)
        f1 = f1_score(valid_true, valid_pred, average='weighted', zero_division=0)
        
        report = classification_report(valid_true, valid_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(valid_true, valid_pred)
        
        # Get class labels in the order used by confusion_matrix (sorted unique labels)
        unique_labels = sorted(set(valid_true + valid_pred))
        
        results = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_labels": unique_labels,
            "num_samples": len(valid_true),
            "unknown_predictions": len(predictions) - len(valid_indices)
        }
        
        print(f"\nResults:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  Valid Samples: {len(valid_true)}")
        print(f"  Unknown Predictions: {results['unknown_predictions']}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nClassification Report:")
        print(classification_report(valid_true, valid_pred, zero_division=0))
        
        return results
    
    def evaluate_disease_matching(
        self,
        test_cases: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate disease matching accuracy.
        
        Args:
            test_cases: List of dicts with 'symptoms' (list) and 'expected_disease' (str)
        
        Returns:
            Dictionary with Top-1 and Top-3 accuracy
        """
        print("\n" + "="*70)
        print("Evaluating Disease Matching")
        print("="*70)
        
        if test_cases is None:
            # Generate test cases from disease_symptoms data
            disease_symptoms = self.tables.get("disease_symptoms", pd.DataFrame())
            if not disease_symptoms.empty:
                # Group by disease and create test cases
                test_cases = []
                for disease, group in disease_symptoms.groupby("disease_name"):
                    symptoms = group["symptom"].tolist()[:5]  # Use first 5 symptoms
                    if len(symptoms) >= 3:
                        test_cases.append({
                            "symptoms": symptoms,
                            "expected_disease": disease
                        })
                # Limit to 100 test cases
                if len(test_cases) > 100:
                    import random
                    random.seed(42)
                    test_cases = random.sample(test_cases, 100)
        
        if not test_cases:
            return {"error": "No test cases available"}
        
        top1_correct = 0
        top3_correct = 0
        
        for i, case in enumerate(test_cases):
            symptoms = case["symptoms"]
            expected = case["expected_disease"]
            
            # Create symptom text
            symptom_text = "I have " + ", ".join(symptoms[:3])  # Use first 3 symptoms
            
            try:
                result = self.chatbot.diagnose(symptom_text)
                suggestions = result.get("suggestions", [])
                
                if suggestions:
                    top1_disease = suggestions[0].get("disease_name", "")
                    top3_diseases = [s.get("disease_name", "") for s in suggestions[:3]]
                    
                    if top1_disease == expected:
                        top1_correct += 1
                    if expected in top3_diseases:
                        top3_correct += 1
            except Exception as e:
                continue
        
        top1_accuracy = top1_correct / len(test_cases) if test_cases else 0
        top3_accuracy = top3_correct / len(test_cases) if test_cases else 0
        
        results = {
            "top1_accuracy": float(top1_accuracy),
            "top3_accuracy": float(top3_accuracy),
            "num_test_cases": len(test_cases),
            "top1_correct": top1_correct,
            "top3_correct": top3_correct
        }
        
        print(f"\nResults:")
        print(f"  Top-1 Accuracy: {top1_accuracy:.4f} ({top1_correct}/{len(test_cases)})")
        print(f"  Top-3 Accuracy: {top3_accuracy:.4f} ({top3_correct}/{len(test_cases)})")
        print(f"  Test Cases: {len(test_cases)}")
        
        return results
    
    def evaluate_all(self) -> Dict[str, Any]:
        """Run all evaluations and return combined results."""
        print("\n" + "="*70)
        print("COMPREHENSIVE CHATBOT EVALUATION")
        print("="*70)
        
        results = {
            "mental_vs_physical": self.evaluate_mental_vs_physical(),
            "mental_subtype": self.evaluate_mental_subtype(),
            "disease_matching": self.evaluate_disease_matching()
        }
        
        # Summary
        print("\n" + "="*70)
        print("EVALUATION SUMMARY")
        print("="*70)
        
        if "error" not in results["mental_vs_physical"]:
            print(f"\nMental vs Physical Classification:")
            print(f"  Accuracy: {results['mental_vs_physical']['accuracy']:.4f}")
            print(f"  F1-Score: {results['mental_vs_physical']['f1_score']:.4f}")
        
        if "error" not in results["mental_subtype"]:
            print(f"\nMental Subtype Classification:")
            print(f"  Accuracy: {results['mental_subtype']['accuracy']:.4f}")
            print(f"  F1-Score: {results['mental_subtype']['f1_score']:.4f}")
        
        if "error" not in results["disease_matching"]:
            print(f"\nDisease Matching:")
            print(f"  Top-1 Accuracy: {results['disease_matching']['top1_accuracy']:.4f}")
            print(f"  Top-3 Accuracy: {results['disease_matching']['top3_accuracy']:.4f}")
        
        return results


def main():
    """Run chatbot evaluation."""
    try:
        evaluator = ChatbotEvaluator()
        results = evaluator.evaluate_all()
        
        # Save results to file
        import json
        output_file = "evaluation_results.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✅ Evaluation results saved to {output_file}")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

