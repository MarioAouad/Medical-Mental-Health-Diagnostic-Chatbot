"""
Benchmark script to compare TF-IDF + Logistic Regression vs Transformer models.

This script trains both models on the same dataset and compares their performance
in terms of accuracy, precision, recall, F1-score, and inference time.
"""

import sys
import os
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.data_loader import load_all
from app.classifier import (
    build_mental_vs_physical_dataset,
    build_mental_subtype_dataset,
    benchmark_models
)
import pandas as pd


def print_benchmark_results(results: dict, task_name: str):
    """Pretty print benchmark results."""
    print("\n" + "="*70)
    print(f"BENCHMARK RESULTS: {task_name}")
    print("="*70)
    
    print(f"\nDataset Info:")
    print(f"  Total samples: {results.get('dataset_size', 'N/A')}")
    print(f"  Training samples: {results.get('train_size', 'N/A')}")
    print(f"  Test samples: {results.get('test_size', 'N/A')}")
    print(f"  Number of classes: {results.get('num_classes', 'N/A')}")
    
    # TF-IDF + LR Results
    print(f"\n{'-'*70}")
    print("TF-IDF + Logistic Regression")
    print(f"{'-'*70}")
    tfidf = results.get("tfidf_lr", {})
    if "error" not in tfidf:
        print(f"  Accuracy:  {tfidf.get('accuracy', 0):.4f}")
        print(f"  Precision: {tfidf.get('precision', 0):.4f}")
        print(f"  Recall:    {tfidf.get('recall', 0):.4f}")
        print(f"  F1-Score:  {tfidf.get('f1', 0):.4f}")
        print(f"  Train Time: {tfidf.get('train_time_seconds', 0):.2f} seconds")
        print(f"  Inference Time: {tfidf.get('inference_time_seconds', 0):.4f} seconds")
    else:
        print(f"  Error: {tfidf.get('error', 'Unknown error')}")
    
    # Transformer Results
    print(f"\n{'-'*70}")
    print("Transformer (DistilBERT)")
    print(f"{'-'*70}")
    transformer = results.get("transformer", {})
    if "error" not in transformer:
        print(f"  Accuracy:  {transformer.get('accuracy', 0):.4f}")
        print(f"  Precision: {transformer.get('precision', 0):.4f}")
        print(f"  Recall:    {transformer.get('recall', 0):.4f}")
        print(f"  F1-Score:  {transformer.get('f1', 0):.4f}")
        print(f"  Train Time: {transformer.get('train_time_seconds', 0):.2f} seconds")
        print(f"  Inference Time: {transformer.get('inference_time_seconds', 0):.4f} seconds")
    else:
        print(f"  Error: {transformer.get('error', 'Unknown error')}")
    
    # Comparison
    comparison = results.get("comparison", {})
    if comparison and "error" not in transformer:
        print(f"\n{'-'*70}")
        print("COMPARISON")
        print(f"{'-'*70}")
        print(f"  Accuracy Difference:  {comparison.get('accuracy_diff', 0):+.4f} "
              f"({'Transformer' if comparison.get('accuracy_diff', 0) > 0 else 'TF-IDF+LR'} wins)")
        print(f"  Precision Difference: {comparison.get('precision_diff', 0):+.4f}")
        print(f"  Recall Difference:    {comparison.get('recall_diff', 0):+.4f}")
        print(f"  F1-Score Difference:   {comparison.get('f1_diff', 0):+.4f}")
        print(f"  Train Time Ratio:     {comparison.get('train_time_ratio', 0):.2f}x "
              f"({'Transformer' if comparison.get('train_time_ratio', 0) > 1 else 'TF-IDF+LR'} is slower)")
        print(f"  Inference Time Ratio: {comparison.get('inference_time_ratio', 0):.2f}x "
              f"({'Transformer' if comparison.get('inference_time_ratio', 0) > 1 else 'TF-IDF+LR'} is slower)")
        print(f"\n  [WINNER] Best Model: {comparison.get('best_model', 'N/A').upper()}")
    
    print("\n" + "="*70 + "\n")


def benchmark_mental_vs_physical():
    """Benchmark mental vs physical classification."""
    print("\n" + "="*70)
    print("BENCHMARKING: Mental vs Physical Classification")
    print("="*70)
    
    tables = load_all()
    df = build_mental_vs_physical_dataset(
        tables["mental_posts"],
        tables["master"],
        tables.get("disease_symptoms_agg", pd.DataFrame())
    )
    
    if df.empty:
        print("Error: No data available for benchmarking")
        return None
    
    results = benchmark_models(
        df,
        transformer_model_name="distilbert-base-uncased",
        transformer_epochs=1  # Reduced to 1 epoch for faster training
    )
    
    print_benchmark_results(results, "Mental vs Physical Classification")
    return results


def benchmark_mental_subtype():
    """Benchmark mental health subtype classification."""
    print("\n" + "="*70)
    print("BENCHMARKING: Mental Health Subtype Classification")
    print("="*70)
    
    tables = load_all()
    df = build_mental_subtype_dataset(tables["mental_posts"])
    
    if df.empty:
        print("Error: No data available for benchmarking")
        return None
    
    results = benchmark_models(
        df,
        transformer_model_name="distilbert-base-uncased",
        transformer_epochs=1  # Reduced to 1 epoch for faster training
    )
    
    print_benchmark_results(results, "Mental Health Subtype Classification")
    return results


def save_results_to_json(results: dict, filename: str):
    """Save benchmark results to JSON file."""
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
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
    """Run all benchmarks."""
    print("\n" + "="*70)
    print("ML MODEL BENCHMARKING TOOL")
    print("Comparing TF-IDF + Logistic Regression vs Transformer (DistilBERT)")
    print("="*70)
    
    # Benchmark Mental vs Physical
    results_mvp = benchmark_mental_vs_physical()
    if results_mvp:
        save_results_to_json(results_mvp, "benchmark_mental_vs_physical.json")
    
    # Benchmark Mental Subtype
    results_subtype = benchmark_mental_subtype()
    if results_subtype:
        save_results_to_json(results_subtype, "benchmark_mental_subtype.json")
    
    print("\n" + "="*70)
    print("BENCHMARKING COMPLETE")
    print("="*70)
    print("\nResults have been saved to the 'benchmark_results' directory.")


if __name__ == "__main__":
    main()

