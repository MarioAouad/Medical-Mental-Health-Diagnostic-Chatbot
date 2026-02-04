"""
Comprehensive benchmark script to compare the current Medical Chatbot
with baseline models.

This script:
1. Tests the current chatbot on various tasks
2. Tests baseline (simple) models on the same tasks
3. Compares accuracy, precision, recall, F1-score, and other metrics
4. Runs in isolation to ensure it doesn't affect the bot's output
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.chatbot import MedicalChatbot
from app.data_loader import load_all
from app.baseline_model import (
    BaselineMentalVsPhysicalClassifier,
    BaselineMentalSubtypeClassifier,
    BaselineDiseaseMatcher
)
from app.classifier import (
    build_mental_vs_physical_dataset,
    build_mental_subtype_dataset
)


class ComprehensiveBenchmark:
    """Comprehensive benchmark comparing current bot vs baseline models."""
    
    def __init__(self):
        """Initialize benchmark with chatbot and data."""
        print("Initializing benchmark system...")
        print("Note: This benchmark runs in isolation and will NOT affect the bot's output.\n")
        
        # Initialize chatbot (this is a separate instance, won't affect production)
        self.chatbot = MedicalChatbot()
        self.tables = load_all()
        
        # Initialize baseline models
        self.baseline_mvp = BaselineMentalVsPhysicalClassifier()
        self.baseline_subtype = BaselineMentalSubtypeClassifier()
        
        # Initialize baseline disease matcher
        disease_symptoms_dict = {}
        if not self.tables.get("disease_symptoms", pd.DataFrame()).empty:
            ds = self.tables["disease_symptoms"]
            for disease, group in ds.groupby("disease_name"):
                symptoms = group["symptom"].dropna().astype(str).tolist()
                symptoms = [s for s in symptoms if s.lower() not in ["nan", "none", ""]]
                if symptoms:
                    disease_symptoms_dict[disease] = symptoms
        self.baseline_disease_matcher = BaselineDiseaseMatcher(disease_symptoms_dict)
        
        print("Benchmark system initialized.\n")
    
    def benchmark_mental_vs_physical(self) -> Dict[str, Any]:
        """
        Benchmark mental vs physical classification.
        
        Compares:
        - Current chatbot (TF-IDF + LR)
        - Baseline (keyword-based)
        
        Returns:
            Dictionary with comparison results
        """
        print("="*70)
        print("BENCHMARK: Mental vs Physical Classification")
        print("="*70)
        
        # Prepare test data
        df = build_mental_vs_physical_dataset(
            self.tables.get("mental_posts", pd.DataFrame()),
            self.tables.get("master", pd.DataFrame()),
            self.tables.get("disease_symptoms_agg", pd.DataFrame())
        )
        
        if df.empty:
            return {"error": "No test data available"}
        
        # Sample test data (limit to 500 for faster benchmarking)
        if len(df) > 500:
            df = df.sample(500, random_state=42)
        
        texts = df["text"].astype(str).tolist()
        true_labels = df["label"].astype(str).tolist()
        
        print(f"Testing on {len(texts)} samples...\n")
        
        # Get predictions from current chatbot
        print("Running current chatbot...")
        chatbot_predictions = []
        for text in texts:
            try:
                analysis = self.chatbot.analyze_text(text)
                pred = analysis.get("mental_or_physical", "PHYSICAL")
                chatbot_predictions.append(pred)
            except Exception as e:
                chatbot_predictions.append("PHYSICAL")
        
        # Get predictions from baseline
        print("Running baseline model...")
        baseline_predictions = self.baseline_mvp.predict(texts)
        
        # Calculate metrics for current chatbot
        chatbot_accuracy = accuracy_score(true_labels, chatbot_predictions)
        chatbot_precision = precision_score(true_labels, chatbot_predictions, average='weighted', zero_division=0)
        chatbot_recall = recall_score(true_labels, chatbot_predictions, average='weighted', zero_division=0)
        chatbot_f1 = f1_score(true_labels, chatbot_predictions, average='weighted', zero_division=0)
        
        # Calculate metrics for baseline
        baseline_accuracy = accuracy_score(true_labels, baseline_predictions)
        baseline_precision = precision_score(true_labels, baseline_predictions, average='weighted', zero_division=0)
        baseline_recall = recall_score(true_labels, baseline_predictions, average='weighted', zero_division=0)
        baseline_f1 = f1_score(true_labels, baseline_predictions, average='weighted', zero_division=0)
        
        results = {
            "task": "mental_vs_physical",
            "num_samples": len(texts),
            "current_chatbot": {
                "accuracy": float(chatbot_accuracy),
                "precision": float(chatbot_precision),
                "recall": float(chatbot_recall),
                "f1_score": float(chatbot_f1)
            },
            "baseline": {
                "accuracy": float(baseline_accuracy),
                "precision": float(baseline_precision),
                "recall": float(baseline_recall),
                "f1_score": float(baseline_f1)
            },
            "improvement": {
                "accuracy_diff": float(chatbot_accuracy - baseline_accuracy),
                "precision_diff": float(chatbot_precision - baseline_precision),
                "recall_diff": float(chatbot_recall - baseline_recall),
                "f1_diff": float(chatbot_f1 - baseline_f1),
                "accuracy_improvement_pct": float((chatbot_accuracy - baseline_accuracy) / baseline_accuracy * 100) if baseline_accuracy > 0 else 0
            }
        }
        
        # Print results
        print(f"\n{'Current Chatbot':<30} {'Baseline':<30} {'Improvement':<30}")
        print("-" * 90)
        print(f"Accuracy:  {chatbot_accuracy:<29.4f} {baseline_accuracy:<29.4f} {results['improvement']['accuracy_diff']:+.4f} ({results['improvement']['accuracy_improvement_pct']:+.2f}%)")
        print(f"Precision: {chatbot_precision:<29.4f} {baseline_precision:<29.4f} {results['improvement']['precision_diff']:+.4f}")
        print(f"Recall:    {chatbot_recall:<29.4f} {baseline_recall:<29.4f} {results['improvement']['recall_diff']:+.4f}")
        print(f"F1-Score:  {chatbot_f1:<29.4f} {baseline_f1:<29.4f} {results['improvement']['f1_diff']:+.4f}")
        print()
        
        return results
    
    def benchmark_mental_subtype(self) -> Dict[str, Any]:
        """
        Benchmark mental health subtype classification.
        
        Compares:
        - Current chatbot (TF-IDF + LR)
        - Baseline (keyword-based)
        
        Returns:
            Dictionary with comparison results
        """
        print("="*70)
        print("BENCHMARK: Mental Health Subtype Classification")
        print("="*70)
        
        # Prepare test data
        df = build_mental_subtype_dataset(
            self.tables.get("mental_posts", pd.DataFrame())
        )
        
        if df.empty:
            return {"error": "No test data available"}
        
        # Filter to known subtypes and sample
        valid_labels = ["ADHD", "OCD", "ASPERGERS", "DEPRESSION", "PTSD"]
        df = df[df["label"].isin(valid_labels)]
        
        # Sample up to 200 per class
        sampled = []
        for label in valid_labels:
            label_data = df[df["label"] == label]
            if len(label_data) > 200:
                sampled.append(label_data.sample(200, random_state=42))
            else:
                sampled.append(label_data)
        df = pd.concat(sampled) if sampled else pd.DataFrame()
        
        if df.empty:
            return {"error": "No test data available after filtering"}
        
        texts = df["text"].astype(str).tolist()
        true_labels = df["label"].astype(str).tolist()
        
        print(f"Testing on {len(texts)} samples...\n")
        
        # Get predictions from current chatbot
        print("Running current chatbot...")
        chatbot_predictions = []
        for text in texts:
            try:
                analysis = self.chatbot.analyze_text(text)
                pred = analysis.get("mental_subtype")
                if pred is None:
                    pred = "UNKNOWN"
                chatbot_predictions.append(pred)
            except Exception as e:
                chatbot_predictions.append("UNKNOWN")
        
        # Get predictions from baseline
        print("Running baseline model...")
        baseline_predictions = self.baseline_subtype.predict(texts)
        
        # Filter out UNKNOWN for main metrics
        valid_indices = [i for i, (t, p) in enumerate(zip(true_labels, chatbot_predictions)) if p != "UNKNOWN"]
        if len(valid_indices) < 10:
            return {"error": "Too few valid predictions from chatbot"}
        
        valid_true = [true_labels[i] for i in valid_indices]
        valid_chatbot_pred = [chatbot_predictions[i] for i in valid_indices]
        valid_baseline_pred = [baseline_predictions[i] for i in valid_indices]
        
        # Filter baseline predictions to valid indices only
        valid_baseline_pred = [p for i, p in enumerate(baseline_predictions) if i in valid_indices]
        
        # Calculate metrics for current chatbot
        chatbot_accuracy = accuracy_score(valid_true, valid_chatbot_pred)
        chatbot_precision = precision_score(valid_true, valid_chatbot_pred, average='weighted', zero_division=0)
        chatbot_recall = recall_score(valid_true, valid_chatbot_pred, average='weighted', zero_division=0)
        chatbot_f1 = f1_score(valid_true, valid_chatbot_pred, average='weighted', zero_division=0)
        
        # Calculate metrics for baseline
        baseline_accuracy = accuracy_score(valid_true, valid_baseline_pred)
        baseline_precision = precision_score(valid_true, valid_baseline_pred, average='weighted', zero_division=0)
        baseline_recall = recall_score(valid_true, valid_baseline_pred, average='weighted', zero_division=0)
        baseline_f1 = f1_score(valid_true, valid_baseline_pred, average='weighted', zero_division=0)
        
        results = {
            "task": "mental_subtype",
            "num_samples": len(valid_true),
            "unknown_predictions_chatbot": len(chatbot_predictions) - len(valid_indices),
            "unknown_predictions_baseline": sum(1 for p in baseline_predictions if p == "UNKNOWN"),
            "current_chatbot": {
                "accuracy": float(chatbot_accuracy),
                "precision": float(chatbot_precision),
                "recall": float(chatbot_recall),
                "f1_score": float(chatbot_f1)
            },
            "baseline": {
                "accuracy": float(baseline_accuracy),
                "precision": float(baseline_precision),
                "recall": float(baseline_recall),
                "f1_score": float(baseline_f1)
            },
            "improvement": {
                "accuracy_diff": float(chatbot_accuracy - baseline_accuracy),
                "precision_diff": float(chatbot_precision - baseline_precision),
                "recall_diff": float(chatbot_recall - baseline_recall),
                "f1_diff": float(chatbot_f1 - baseline_f1),
                "accuracy_improvement_pct": float((chatbot_accuracy - baseline_accuracy) / baseline_accuracy * 100) if baseline_accuracy > 0 else 0
            }
        }
        
        # Print results
        print(f"\n{'Current Chatbot':<30} {'Baseline':<30} {'Improvement':<30}")
        print("-" * 90)
        print(f"Accuracy:  {chatbot_accuracy:<29.4f} {baseline_accuracy:<29.4f} {results['improvement']['accuracy_diff']:+.4f} ({results['improvement']['accuracy_improvement_pct']:+.2f}%)")
        print(f"Precision: {chatbot_precision:<29.4f} {baseline_precision:<29.4f} {results['improvement']['precision_diff']:+.4f}")
        print(f"Recall:    {chatbot_recall:<29.4f} {baseline_recall:<29.4f} {results['improvement']['recall_diff']:+.4f}")
        print(f"F1-Score:  {chatbot_f1:<29.4f} {baseline_f1:<29.4f} {results['improvement']['f1_diff']:+.4f}")
        print(f"\nUnknown predictions - Chatbot: {results['unknown_predictions_chatbot']}, Baseline: {results['unknown_predictions_baseline']}")
        print()
        
        return results
    
    def benchmark_disease_matching(self) -> Dict[str, Any]:
        """
        Benchmark disease matching accuracy.
        
        Compares:
        - Current chatbot (symptom-based matching)
        - Baseline (keyword overlap)
        
        Returns:
            Dictionary with comparison results
        """
        print("="*70)
        print("BENCHMARK: Disease Matching")
        print("="*70)
        
        # Generate test cases from disease_symptoms data
        disease_symptoms = self.tables.get("disease_symptoms", pd.DataFrame())
        if disease_symptoms.empty:
            return {"error": "No disease symptoms data available"}
        
        # Create test cases
        test_cases = []
        for disease, group in disease_symptoms.groupby("disease_name"):
            symptoms = group["symptom"].dropna().astype(str).tolist()
            symptoms = [s for s in symptoms if s.lower() not in ["nan", "none", ""] and len(s.strip()) > 0]
            if len(symptoms) >= 3:
                test_cases.append({
                    "symptoms": symptoms[:5],
                    "expected_disease": disease
                })
        
        # Limit to 100 test cases
        if len(test_cases) > 100:
            import random
            random.seed(42)
            test_cases = random.sample(test_cases, 100)
        
        if not test_cases:
            return {"error": "No test cases available"}
        
        print(f"Testing on {len(test_cases)} test cases...\n")
        
        # Evaluate current chatbot
        print("Running current chatbot...")
        chatbot_top1_correct = 0
        chatbot_top3_correct = 0
        
        for case in test_cases:
            symptoms = case["symptoms"]
            expected = case["expected_disease"]
            
            # Create symptom text
            symptom_text = "I have " + ", ".join(symptoms[:3])
            
            try:
                result = self.chatbot.diagnose(symptom_text)
                suggestions = result.get("suggestions", [])
                
                if suggestions:
                    top1_disease = suggestions[0].get("disease_name", "")
                    top3_diseases = [s.get("disease_name", "") for s in suggestions[:3]]
                    
                    if top1_disease == expected:
                        chatbot_top1_correct += 1
                    if expected in top3_diseases:
                        chatbot_top3_correct += 1
            except Exception as e:
                continue
        
        chatbot_top1_accuracy = chatbot_top1_correct / len(test_cases)
        chatbot_top3_accuracy = chatbot_top3_correct / len(test_cases)
        
        # Evaluate baseline
        print("Running baseline model...")
        baseline_top1_correct = 0
        baseline_top3_correct = 0
        
        for case in test_cases:
            symptoms = case["symptoms"]
            expected = case["expected_disease"]
            
            try:
                matches = self.baseline_disease_matcher.match(symptoms, top_k=3)
                
                if matches:
                    top1_disease = matches[0].get("disease_name", "")
                    top3_diseases = [m.get("disease_name", "") for m in matches[:3]]
                    
                    if top1_disease == expected:
                        baseline_top1_correct += 1
                    if expected in top3_diseases:
                        baseline_top3_correct += 1
            except Exception as e:
                continue
        
        baseline_top1_accuracy = baseline_top1_correct / len(test_cases)
        baseline_top3_accuracy = baseline_top3_correct / len(test_cases)
        
        results = {
            "task": "disease_matching",
            "num_test_cases": len(test_cases),
            "current_chatbot": {
                "top1_accuracy": float(chatbot_top1_accuracy),
                "top3_accuracy": float(chatbot_top3_accuracy),
                "top1_correct": chatbot_top1_correct,
                "top3_correct": chatbot_top3_correct
            },
            "baseline": {
                "top1_accuracy": float(baseline_top1_accuracy),
                "top3_accuracy": float(baseline_top3_accuracy),
                "top1_correct": baseline_top1_correct,
                "top3_correct": baseline_top3_correct
            },
            "improvement": {
                "top1_accuracy_diff": float(chatbot_top1_accuracy - baseline_top1_accuracy),
                "top3_accuracy_diff": float(chatbot_top3_accuracy - baseline_top3_accuracy),
                "top1_improvement_pct": float((chatbot_top1_accuracy - baseline_top1_accuracy) / baseline_top1_accuracy * 100) if baseline_top1_accuracy > 0 else 0,
                "top3_improvement_pct": float((chatbot_top3_accuracy - baseline_top3_accuracy) / baseline_top3_accuracy * 100) if baseline_top3_accuracy > 0 else 0
            }
        }
        
        # Print results
        print(f"\n{'Metric':<20} {'Current Chatbot':<30} {'Baseline':<30} {'Improvement':<30}")
        print("-" * 110)
        print(f"Top-1 Accuracy: {chatbot_top1_accuracy:<29.4f} {baseline_top1_accuracy:<29.4f} {results['improvement']['top1_accuracy_diff']:+.4f} ({results['improvement']['top1_improvement_pct']:+.2f}%)")
        print(f"Top-3 Accuracy: {chatbot_top3_accuracy:<29.4f} {baseline_top3_accuracy:<29.4f} {results['improvement']['top3_accuracy_diff']:+.4f} ({results['improvement']['top3_improvement_pct']:+.2f}%)")
        print(f"Top-1 Correct:  {chatbot_top1_correct:<29} {baseline_top1_correct:<29} {chatbot_top1_correct - baseline_top1_correct:+d}")
        print(f"Top-3 Correct:  {chatbot_top3_correct:<29} {baseline_top3_correct:<29} {chatbot_top3_correct - baseline_top3_correct:+d}")
        print()
        
        return results
    
    def run_all_benchmarks(self) -> Dict[str, Any]:
        """Run all benchmarks and return combined results."""
        print("\n" + "="*70)
        print("COMPREHENSIVE BENCHMARK: Current Chatbot vs Baseline Models")
        print("="*70)
        print("\nThis benchmark compares your current chatbot with simple baseline models.")
        print("The benchmark runs in isolation and will NOT affect the bot's output.\n")
        
        results = {
            "mental_vs_physical": self.benchmark_mental_vs_physical(),
            "mental_subtype": self.benchmark_mental_subtype(),
            "disease_matching": self.benchmark_disease_matching()
        }
        
        # Summary
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)
        
        if "error" not in results["mental_vs_physical"]:
            mvp = results["mental_vs_physical"]
            print(f"\nMental vs Physical Classification:")
            print(f"  Current Chatbot Accuracy: {mvp['current_chatbot']['accuracy']:.4f}")
            print(f"  Baseline Accuracy:        {mvp['baseline']['accuracy']:.4f}")
            print(f"  Improvement:              {mvp['improvement']['accuracy_diff']:+.4f} ({mvp['improvement']['accuracy_improvement_pct']:+.2f}%)")
        
        if "error" not in results["mental_subtype"]:
            subtype = results["mental_subtype"]
            print(f"\nMental Subtype Classification:")
            print(f"  Current Chatbot Accuracy: {subtype['current_chatbot']['accuracy']:.4f}")
            print(f"  Baseline Accuracy:        {subtype['baseline']['accuracy']:.4f}")
            print(f"  Improvement:              {subtype['improvement']['accuracy_diff']:+.4f} ({subtype['improvement']['accuracy_improvement_pct']:+.2f}%)")
        
        if "error" not in results["disease_matching"]:
            dm = results["disease_matching"]
            print(f"\nDisease Matching:")
            print(f"  Current Chatbot Top-1: {dm['current_chatbot']['top1_accuracy']:.4f}")
            print(f"  Baseline Top-1:        {dm['baseline']['top1_accuracy']:.4f}")
            print(f"  Improvement:           {dm['improvement']['top1_accuracy_diff']:+.4f} ({dm['improvement']['top1_improvement_pct']:+.2f}%)")
        
        print("\n" + "="*70)
        print("BENCHMARK COMPLETE")
        print("="*70)
        print("\nNote: The benchmark has completed without affecting the bot's output.")
        print("Your chatbot's production behavior remains unchanged.\n")
        
        return results


def save_results(results: Dict[str, Any], filename: str = "comprehensive_benchmark_results.json"):
    """Save benchmark results to JSON file."""
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        else:
            return str(obj)
    
    serializable_results = convert_to_serializable(results)
    
    output_dir = Path(__file__).parent.parent / "benchmark_results"
    output_dir.mkdir(exist_ok=True)
    
    output_path = output_dir / filename
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"Results saved to: {output_path}")


def main():
    """Run comprehensive benchmark."""
    try:
        benchmark = ComprehensiveBenchmark()
        results = benchmark.run_all_benchmarks()
        
        # Save results
        save_results(results)
        
        print("✅ Benchmark completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during benchmark: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

