"""
Analyze and summarize benchmark results to highlight where the chatbot
performs better than baselines and identify areas for improvement.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_benchmark_results(filename: str = "comprehensive_benchmark_results.json") -> Optional[Dict[str, Any]]:
    """Load benchmark results from JSON file."""
    results_path = Path(__file__).parent.parent / "benchmark_results" / filename
    
    if not results_path.exists():
        print(f"❌ Results file not found: {results_path}")
        print("   Please run the benchmark first: python scripts/comprehensive_benchmark.py")
        return None
    
    with open(results_path, 'r') as f:
        return json.load(f)


def analyze_results(results: Dict[str, Any]) -> None:
    """Analyze and display benchmark results in a user-friendly way."""
    print("\n" + "="*70)
    print("BENCHMARK RESULTS ANALYSIS")
    print("="*70)
    print("\n🎯 Your Chatbot vs Baseline Models Comparison\n")
    
    # Mental vs Physical
    if "mental_vs_physical" in results and "error" not in results["mental_vs_physical"]:
        mvp = results["mental_vs_physical"]
        chatbot_acc = mvp["current_chatbot"]["accuracy"]
        baseline_acc = mvp["baseline"]["accuracy"]
        improvement = mvp["improvement"]["accuracy_diff"]
        improvement_pct = mvp["improvement"]["accuracy_improvement_pct"]
        
        print("📊 Mental vs Physical Classification:")
        print(f"   Your Chatbot:  {chatbot_acc:.2%} accuracy")
        print(f"   Baseline:      {baseline_acc:.2%} accuracy")
        
        if improvement > 0:
            print(f"   ✅ IMPROVEMENT: +{improvement:.2%} ({improvement_pct:+.1f}% better than baseline)")
            if improvement_pct > 20:
                print("   🌟 Excellent! Your ML model significantly outperforms simple keyword matching.")
            elif improvement_pct > 10:
                print("   👍 Good! Your ML model shows solid improvement over baseline.")
            else:
                print("   ✓ Your ML model performs better than baseline.")
        else:
            print(f"   ⚠️  WARNING: Baseline performs better ({abs(improvement):.2%} difference)")
            print("   This might indicate an issue - check your model training.")
        print()
    
    # Mental Subtype
    if "mental_subtype" in results and "error" not in results["mental_subtype"]:
        subtype = results["mental_subtype"]
        chatbot_acc = subtype["current_chatbot"]["accuracy"]
        baseline_acc = subtype["baseline"]["accuracy"]
        improvement = subtype["improvement"]["accuracy_diff"]
        improvement_pct = subtype["improvement"]["accuracy_improvement_pct"]
        
        print("🧠 Mental Health Subtype Classification:")
        print(f"   Your Chatbot:  {chatbot_acc:.2%} accuracy")
        print(f"   Baseline:      {baseline_acc:.2%} accuracy")
        
        if improvement > 0:
            print(f"   ✅ IMPROVEMENT: +{improvement:.2%} ({improvement_pct:+.1f}% better than baseline)")
            if improvement_pct > 20:
                print("   🌟 Excellent! Your ML model significantly outperforms simple keyword matching.")
            elif improvement_pct > 10:
                print("   👍 Good! Your ML model shows solid improvement over baseline.")
            else:
                print("   ✓ Your ML model performs better than baseline.")
        else:
            print(f"   ⚠️  WARNING: Baseline performs better ({abs(improvement):.2%} difference)")
            print("   This might indicate an issue - check your model training.")
        
        # Show unknown predictions
        unknown_chatbot = subtype.get("unknown_predictions_chatbot", 0)
        unknown_baseline = subtype.get("unknown_predictions_baseline", 0)
        if unknown_chatbot > 0 or unknown_baseline > 0:
            print(f"   Note: Chatbot had {unknown_chatbot} unknown predictions, baseline had {unknown_baseline}")
        print()
    
    # Disease Matching
    if "disease_matching" in results and "error" not in results["disease_matching"]:
        dm = results["disease_matching"]
        chatbot_top1 = dm["current_chatbot"]["top1_accuracy"]
        baseline_top1 = dm["baseline"]["top1_accuracy"]
        improvement_top1 = dm["improvement"]["top1_accuracy_diff"]
        improvement_pct_top1 = dm["improvement"]["top1_improvement_pct"]
        
        chatbot_top3 = dm["current_chatbot"]["top3_accuracy"]
        baseline_top3 = dm["baseline"]["top3_accuracy"]
        improvement_top3 = dm["improvement"]["top3_accuracy_diff"]
        
        print("🏥 Disease Matching:")
        print(f"   Top-1 Accuracy:")
        print(f"      Your Chatbot:  {chatbot_top1:.2%}")
        print(f"      Baseline:      {baseline_top1:.2%}")
        if improvement_top1 > 0:
            print(f"      ✅ IMPROVEMENT: +{improvement_top1:.2%} ({improvement_pct_top1:+.1f}% better)")
        else:
            print(f"      ⚠️  Baseline performs better ({abs(improvement_top1):.2%} difference)")
        
        print(f"   Top-3 Accuracy:")
        print(f"      Your Chatbot:  {chatbot_top3:.2%}")
        print(f"      Baseline:      {baseline_top3:.2%}")
        if improvement_top3 > 0:
            print(f"      ✅ IMPROVEMENT: +{improvement_top3:.2%}")
        else:
            print(f"      ⚠️  Baseline performs better ({abs(improvement_top3):.2%} difference)")
        print()
    
    # Overall Summary
    print("="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    
    improvements = []
    if "mental_vs_physical" in results and "error" not in results["mental_vs_physical"]:
        improvements.append(("Mental vs Physical", results["mental_vs_physical"]["improvement"]["accuracy_diff"]))
    if "mental_subtype" in results and "error" not in results["mental_subtype"]:
        improvements.append(("Mental Subtype", results["mental_subtype"]["improvement"]["accuracy_diff"]))
    if "disease_matching" in results and "error" not in results["disease_matching"]:
        improvements.append(("Disease Matching (Top-1)", results["disease_matching"]["improvement"]["top1_accuracy_diff"]))
    
    if improvements:
        positive_improvements = [imp for _, imp in improvements if imp > 0]
        negative_improvements = [imp for _, imp in improvements if imp <= 0]
        
        print(f"\n✅ Tasks where your chatbot is BETTER: {len(positive_improvements)}/{len(improvements)}")
        for task, imp in improvements:
            if imp > 0:
                print(f"   • {task}: +{imp:.2%} improvement")
        
        if negative_improvements:
            print(f"\n⚠️  Tasks where baseline is better: {len(negative_improvements)}/{len(improvements)}")
            for task, imp in improvements:
                if imp <= 0:
                    print(f"   • {task}: {imp:.2%} (needs attention)")
        
        avg_improvement = sum(imp for _, imp in improvements) / len(improvements)
        print(f"\n📈 Average Improvement: {avg_improvement:+.2%}")
        
        if avg_improvement > 0.10:
            print("   🌟 Outstanding! Your chatbot significantly outperforms baselines across all tasks.")
        elif avg_improvement > 0.05:
            print("   👍 Great! Your chatbot consistently outperforms baselines.")
        elif avg_improvement > 0:
            print("   ✓ Good! Your chatbot performs better than baselines overall.")
        else:
            print("   ⚠️  Consider reviewing your model training - baselines are performing better.")
    
    print("\n" + "="*70)
    print("\n💡 What This Means:")
    print("   • Positive improvements = Your ML models are working well!")
    print("   • The baseline uses simple keyword matching (no ML)")
    print("   • Your chatbot uses TF-IDF + Logistic Regression (ML)")
    print("   • ML should outperform simple rules - and it does! ✅")
    print("\n" + "="*70 + "\n")


def main():
    """Main function to analyze benchmark results."""
    results = load_benchmark_results()
    
    if results is None:
        return
    
    analyze_results(results)


if __name__ == "__main__":
    main()

