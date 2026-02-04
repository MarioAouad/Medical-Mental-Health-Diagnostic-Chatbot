"""
Visualization script for chatbot evaluation metrics.

Creates comprehensive graphs for:
- Accuracy, Precision, Recall, F1-Score across different tasks
- Confusion matrices
- Comparison charts
- Performance summaries
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns
    from matplotlib.gridspec import GridSpec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib and seaborn not installed. Installing...")
    print("Please run: pip install matplotlib seaborn")
    sys.exit(1)

from evaluate_chatbot import ChatbotEvaluator


class EvaluationVisualizer:
    """Creates visualizations for chatbot evaluation metrics."""
    
    def __init__(self, results: Optional[Dict[str, Any]] = None):
        """
        Initialize visualizer.
        
        Args:
            results: Evaluation results dictionary. If None, will run evaluation.
        """
        self.results = results
        self.output_dir = Path(__file__).parent / "evaluation_plots"
        self.output_dir.mkdir(exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        
    def load_results(self, filepath: str = "evaluation_results.json") -> Dict[str, Any]:
        """Load evaluation results from JSON file."""
        filepath = Path(filepath)
        if filepath.exists():
            with open(filepath, 'r') as f:
                return json.load(f)
        return {}
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run evaluation if results not provided."""
        print("Running evaluation...")
        evaluator = ChatbotEvaluator()
        return evaluator.evaluate_all()
    
    def get_metrics_dataframe(self) -> pd.DataFrame:
        """Extract metrics into a DataFrame for easier plotting."""
        if self.results is None:
            self.results = self.run_evaluation()
        
        data = []
        
        # Mental vs Physical
        mvp = self.results.get("mental_vs_physical", {})
        if "error" not in mvp:
            data.append({
                "Task": "Mental vs Physical",
                "Accuracy": mvp.get("accuracy", 0),
                "Precision": mvp.get("precision", 0),
                "Recall": mvp.get("recall", 0),
                "F1-Score": mvp.get("f1_score", 0),
                "Samples": mvp.get("num_samples", 0)
            })
        
        # Mental Subtype
        subtype = self.results.get("mental_subtype", {})
        if "error" not in subtype:
            data.append({
                "Task": "Mental Subtype",
                "Accuracy": subtype.get("accuracy", 0),
                "Precision": subtype.get("precision", 0),
                "Recall": subtype.get("recall", 0),
                "F1-Score": subtype.get("f1_score", 0),
                "Samples": subtype.get("num_samples", 0)
            })
        
        # Disease Matching
        disease = self.results.get("disease_matching", {})
        if "error" not in disease:
            data.append({
                "Task": "Disease Matching (Top-1)",
                "Accuracy": disease.get("top1_accuracy", 0),
                "Precision": 0,
                "Recall": 0,
                "F1-Score": 0,
                "Samples": disease.get("num_test_cases", 0)
            })
            data.append({
                "Task": "Disease Matching (Top-3)",
                "Accuracy": disease.get("top3_accuracy", 0),
                "Precision": 0,
                "Recall": 0,
                "F1-Score": 0,
                "Samples": disease.get("num_test_cases", 0)
            })
        
        return pd.DataFrame(data)
    
    def plot_metrics_comparison(self):
        """Create bar chart comparing all metrics across tasks."""
        df = self.get_metrics_dataframe()
        
        if df.empty:
            print("No data available for plotting.")
            return
        
        # Filter out disease matching for this plot (only accuracy available)
        df_filtered = df[df["Task"].str.contains("Mental", na=False)].copy()
        
        if df_filtered.empty:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df_filtered))
        width = 0.2
        
        metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
        
        for i, metric in enumerate(metrics):
            values = df_filtered[metric].values
            ax.bar(x + i * width, values, width, label=metric, color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Task', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(df_filtered["Task"].values, rotation=0, ha='center')
        ax.set_ylim([0, 1.1])
        ax.legend(loc='upper right', frameon=True, shadow=True)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for i, metric in enumerate(metrics):
            values = df_filtered[metric].values
            for j, v in enumerate(values):
                if v > 0:
                    ax.text(j + i * width, v + 0.02, f'{v:.3f}', 
                           ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "metrics_comparison.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'metrics_comparison.png'}")
        plt.close()
    
    def plot_accuracy_comparison(self):
        """Create bar chart comparing accuracy across all tasks."""
        df = self.get_metrics_dataframe()
        
        if df.empty:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        tasks = df["Task"].values
        accuracies = df["Accuracy"].values
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(tasks)))
        bars = ax.bar(tasks, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Task', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Accuracy Comparison Across All Tasks', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{acc:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / "accuracy_comparison.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'accuracy_comparison.png'}")
        plt.close()
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for classification tasks."""
        if self.results is None:
            self.results = self.run_evaluation()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Mental vs Physical confusion matrix
        mvp = self.results.get("mental_vs_physical", {})
        if "error" not in mvp and "confusion_matrix" in mvp:
            cm = np.array(mvp["confusion_matrix"])
            if cm.size > 0:
                # Get class labels - prefer stored labels, then classification report, then fallback
                if "class_labels" in mvp and len(mvp["class_labels"]) == cm.shape[0]:
                    classes = mvp["class_labels"]
                elif "classification_report" in mvp:
                    classes = sorted([k for k in mvp["classification_report"].keys() 
                                    if k not in ['accuracy', 'macro avg', 'weighted avg']])
                    if len(classes) != cm.shape[0]:
                        classes = ["MENTAL", "PHYSICAL"] if cm.shape[0] == 2 else [f"Class_{i}" for i in range(cm.shape[0])]
                else:
                    # Fallback: use standard labels
                    classes = ["MENTAL", "PHYSICAL"] if cm.shape[0] == 2 else [f"Class_{i}" for i in range(cm.shape[0])]
                
                # Create heatmap with labels
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                           cbar_kws={'label': 'Count'}, square=True, linewidths=0.5,
                           xticklabels=classes, yticklabels=classes)
                axes[0].set_title('Mental vs Physical Classification\nConfusion Matrix', 
                                 fontsize=12, fontweight='bold', pad=15)
                axes[0].set_xlabel('Predicted', fontsize=11, fontweight='bold')
                axes[0].set_ylabel('Actual', fontsize=11, fontweight='bold')
                axes[0].tick_params(axis='x', rotation=0)
                axes[0].tick_params(axis='y', rotation=0)
        
        # Mental Subtype confusion matrix
        subtype = self.results.get("mental_subtype", {})
        if "error" not in subtype and "confusion_matrix" in subtype:
            cm = np.array(subtype["confusion_matrix"])
            if cm.size > 0:
                # Get class labels - prefer stored labels, then classification report, then fallback
                if "class_labels" in subtype and len(subtype["class_labels"]) == cm.shape[0]:
                    classes = subtype["class_labels"]
                elif "classification_report" in subtype:
                    classes = sorted([k for k in subtype["classification_report"].keys() 
                                    if k not in ['accuracy', 'macro avg', 'weighted avg']])
                    if len(classes) != cm.shape[0]:
                        standard_labels = ["ADHD", "ASPERGERS", "DEPRESSION", "OCD", "PTSD"]
                        classes = standard_labels[:cm.shape[0]] if cm.shape[0] <= 5 else [f"Class_{i}" for i in range(cm.shape[0])]
                else:
                    # Fallback: use standard mental health subtype labels
                    standard_labels = ["ADHD", "ASPERGERS", "DEPRESSION", "OCD", "PTSD"]
                    classes = standard_labels[:cm.shape[0]] if cm.shape[0] <= 5 else [f"Class_{i}" for i in range(cm.shape[0])]
                
                # Create heatmap with labels
                sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
                           cbar_kws={'label': 'Count'}, square=True, linewidths=0.5,
                           xticklabels=classes, yticklabels=classes)
                axes[1].set_title('Mental Health Subtype Classification\nConfusion Matrix', 
                                 fontsize=12, fontweight='bold', pad=15)
                axes[1].set_xlabel('Predicted', fontsize=11, fontweight='bold')
                axes[1].set_ylabel('Actual', fontsize=11, fontweight='bold')
                for label in axes[1].get_xticklabels():
                    label.set_ha('right')
                axes[1].tick_params(axis='y', rotation=0)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "confusion_matrices.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'confusion_matrices.png'}")
        plt.close()
    
    def plot_radar_chart(self):
        """Create radar/spider chart for overall performance."""
        df = self.get_metrics_dataframe()
        
        if df.empty:
            return
        
        # Filter to tasks with all metrics
        df_filtered = df[df["Task"].str.contains("Mental", na=False)].copy()
        
        if df_filtered.empty:
            return
        
        # Number of variables
        metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
        num_vars = len(metrics)
        
        # Compute angle for each axis
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
        
        for idx, row in df_filtered.iterrows():
            values = [row[m] for m in metrics]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=row["Task"], color=colors[idx % len(colors)])
            ax.fill(angles, values, alpha=0.15, color=colors[idx % len(colors)])
        
        # Add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.7)
        
        ax.set_title('Performance Radar Chart\n(All Metrics)', 
                    fontsize=14, fontweight='bold', pad=30)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), frameon=True, shadow=True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "radar_chart.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'radar_chart.png'}")
        plt.close()
    
    def plot_metric_trends(self):
        """Create line plot showing metric trends."""
        df = self.get_metrics_dataframe()
        
        if df.empty:
            return
        
        df_filtered = df[df["Task"].str.contains("Mental", na=False)].copy()
        
        if df_filtered.empty:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
        colors_map = {
            "Accuracy": '#3498db',    # Blue - more visible
            "Precision": '#e67e22',   # Orange
            "Recall": '#2ecc71',      # Green
            "F1-Score": '#e74c3c'     # Red
        }
        line_styles = {
            "Accuracy": '-',          # Solid line for accuracy
            "Precision": '--',        # Dashed
            "Recall": '-.',          # Dash-dot
            "F1-Score": ':'          # Dotted
        }
        tasks = df_filtered["Task"].values
        x = np.arange(len(tasks))
        
        for metric in metrics:
            values = df_filtered[metric].values
            ax.plot(x, values, marker='o', linewidth=3, markersize=10, 
                   label=metric, alpha=0.9, color=colors_map[metric],
                   linestyle=line_styles[metric], markerfacecolor=colors_map[metric],
                   markeredgecolor='white', markeredgewidth=1.5)
        
        ax.set_xlabel('Task', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Metric Trends Across Tasks', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(tasks, rotation=15, ha='right')
        ax.set_ylim([0.8, 1])
        # Make legend more prominent
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=11, 
                 framealpha=0.95, edgecolor='black', fancybox=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Add value labels on points for better visibility
        for metric in metrics:
            values = df_filtered[metric].values
            for i, (task_idx, val) in enumerate(zip(x, values)):
                if val > 0:
                    ax.annotate(f'{val:.2f}', (task_idx, val), 
                              textcoords="offset points", xytext=(0,10), 
                              ha='center', fontsize=9, fontweight='bold',
                              color=colors_map[metric],
                              bbox=dict(boxstyle='round,pad=0.3', 
                                      facecolor='white', alpha=0.7, 
                                      edgecolor=colors_map[metric], linewidth=1))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "metric_trends.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'metric_trends.png'}")
        plt.close()
    
    def plot_summary_dashboard(self):
        """Create a comprehensive summary dashboard."""
        if self.results is None:
            self.results = self.run_evaluation()
        
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # 1. Metrics Comparison (Top Left)
        ax1 = fig.add_subplot(gs[0, :2])
        df = self.get_metrics_dataframe()
        df_filtered = df[df["Task"].str.contains("Mental", na=False)].copy()
        if not df_filtered.empty:
            x = np.arange(len(df_filtered))
            width = 0.2
            metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
            colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
            for i, metric in enumerate(metrics):
                values = df_filtered[metric].values
                ax1.bar(x + i * width, values, width, label=metric, color=colors[i], alpha=0.8)
            ax1.set_xlabel('Task', fontsize=11, fontweight='bold')
            ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
            ax1.set_title('Performance Metrics Comparison', fontsize=12, fontweight='bold')
            ax1.set_xticks(x + width * 1.5)
            ax1.set_xticklabels(df_filtered["Task"].values, rotation=0)
            ax1.set_ylim([0, 1.1])
            ax1.legend(loc='upper left')
            ax1.grid(axis='y', alpha=0.3)
        
        # 2. Accuracy Comparison (Top Right)
        ax2 = fig.add_subplot(gs[0, 2])
        if not df.empty:
            tasks = df["Task"].values
            accuracies = df["Accuracy"].values
            colors = plt.cm.viridis(np.linspace(0, 1, len(tasks)))
            ax2.barh(tasks, accuracies, color=colors, alpha=0.8)
            ax2.set_xlabel('Accuracy', fontsize=11, fontweight='bold')
            ax2.set_title('Accuracy by Task', fontsize=12, fontweight='bold')
            ax2.set_xlim([0, 1.1])
            ax2.grid(axis='x', alpha=0.3)
        
        # 3. Confusion Matrix - Mental vs Physical (Middle Left)
        ax3 = fig.add_subplot(gs[1, 0])
        mvp = self.results.get("mental_vs_physical", {})
        if "error" not in mvp and "confusion_matrix" in mvp:
            cm = np.array(mvp["confusion_matrix"])
            if cm.size > 0:
                # Get class labels - prefer stored labels, then classification report, then fallback
                if "class_labels" in mvp and len(mvp["class_labels"]) == cm.shape[0]:
                    classes = mvp["class_labels"]
                elif "classification_report" in mvp:
                    classes = sorted([k for k in mvp["classification_report"].keys() 
                                    if k not in ['accuracy', 'macro avg', 'weighted avg']])
                    if len(classes) != cm.shape[0]:
                        classes = ["MENTAL", "PHYSICAL"] if cm.shape[0] == 2 else [f"Class_{i}" for i in range(cm.shape[0])]
                else:
                    classes = ["MENTAL", "PHYSICAL"] if cm.shape[0] == 2 else [f"Class_{i}" for i in range(cm.shape[0])]
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, cbar=False,
                           xticklabels=classes, yticklabels=classes)
                ax3.set_title('Mental vs Physical\nConfusion Matrix', fontsize=11, fontweight='bold')
                ax3.tick_params(axis='x', rotation=0)
                ax3.tick_params(axis='y', rotation=0)
        
        # 4. Confusion Matrix - Subtype (Middle Center)
        ax4 = fig.add_subplot(gs[1, 1])
        subtype = self.results.get("mental_subtype", {})
        if "error" not in subtype and "confusion_matrix" in subtype:
            cm = np.array(subtype["confusion_matrix"])
            if cm.size > 0:
                # Get class labels - prefer stored labels, then classification report, then fallback
                if "class_labels" in subtype and len(subtype["class_labels"]) == cm.shape[0]:
                    classes = subtype["class_labels"]
                elif "classification_report" in subtype:
                    classes = sorted([k for k in subtype["classification_report"].keys() 
                                    if k not in ['accuracy', 'macro avg', 'weighted avg']])
                    if len(classes) != cm.shape[0]:
                        standard_labels = ["ADHD", "ASPERGERS", "DEPRESSION", "OCD", "PTSD"]
                        classes = standard_labels[:cm.shape[0]] if cm.shape[0] <= 5 else [f"Class_{i}" for i in range(cm.shape[0])]
                else:
                    standard_labels = ["ADHD", "ASPERGERS", "DEPRESSION", "OCD", "PTSD"]
                    classes = standard_labels[:cm.shape[0]] if cm.shape[0] <= 5 else [f"Class_{i}" for i in range(cm.shape[0])]
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax4, cbar=False,
                           xticklabels=classes, yticklabels=classes)
                ax4.set_title('Mental Subtype\nConfusion Matrix', fontsize=11, fontweight='bold')
                for label in ax4.get_xticklabels():
                    label.set_ha('right')
                ax4.tick_params(axis='y', rotation=0)
        
        # 5. Disease Matching (Middle Right)
        ax5 = fig.add_subplot(gs[1, 2])
        disease = self.results.get("disease_matching", {})
        if "error" not in disease:
            top1 = disease.get("top1_accuracy", 0)
            top3 = disease.get("top3_accuracy", 0)
            ax5.bar(['Top-1', 'Top-3'], [top1, top3], color=['#e74c3c', '#3498db'], alpha=0.8)
            ax5.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
            ax5.set_title('Disease Matching\nAccuracy', fontsize=11, fontweight='bold')
            ax5.set_ylim([0, 1.1])
            ax5.grid(axis='y', alpha=0.3)
            for i, (label, val) in enumerate(zip(['Top-1', 'Top-3'], [top1, top3])):
                ax5.text(i, val + 0.02, f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 6. Summary Statistics (Bottom)
        ax6 = fig.add_subplot(gs[2, :])
        ax6.axis('off')
        
        summary_text = "EVALUATION SUMMARY\n" + "="*80 + "\n\n"
        
        if "error" not in mvp:
            summary_text += f"Mental vs Physical Classification:\n"
            summary_text += f"  • Accuracy:  {mvp.get('accuracy', 0):.4f}\n"
            summary_text += f"  • Precision: {mvp.get('precision', 0):.4f}\n"
            summary_text += f"  • Recall:    {mvp.get('recall', 0):.4f}\n"
            summary_text += f"  • F1-Score:  {mvp.get('f1_score', 0):.4f}\n"
            summary_text += f"  • Samples:   {mvp.get('num_samples', 0)}\n\n"
        
        if "error" not in subtype:
            summary_text += f"Mental Health Subtype Classification:\n"
            summary_text += f"  • Accuracy:  {subtype.get('accuracy', 0):.4f}\n"
            summary_text += f"  • Precision: {subtype.get('precision', 0):.4f}\n"
            summary_text += f"  • Recall:    {subtype.get('recall', 0):.4f}\n"
            summary_text += f"  • F1-Score:  {subtype.get('f1_score', 0):.4f}\n"
            summary_text += f"  • Samples:   {subtype.get('num_samples', 0)}\n\n"
        
        if "error" not in disease:
            summary_text += f"Disease Matching:\n"
            summary_text += f"  • Top-1 Accuracy: {disease.get('top1_accuracy', 0):.4f}\n"
            summary_text += f"  • Top-3 Accuracy: {disease.get('top3_accuracy', 0):.4f}\n"
            summary_text += f"  • Test Cases: {disease.get('num_test_cases', 0)}\n"
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.suptitle('Chatbot Evaluation Dashboard', fontsize=16, fontweight='bold', y=0.98)
        plt.savefig(self.output_dir / "evaluation_dashboard.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.output_dir / 'evaluation_dashboard.png'}")
        plt.close()
    
    def visualize_all(self, results_file: Optional[str] = None):
        """Create all visualizations."""
        print("\n" + "="*70)
        print("CREATING EVALUATION VISUALIZATIONS")
        print("="*70)
        
        # Load or run evaluation
        if results_file and Path(results_file).exists():
            print(f"Loading results from {results_file}...")
            self.results = self.load_results(results_file)
        elif self.results is None:
            print("No results provided. Running evaluation...")
            self.results = self.run_evaluation()
        
        print(f"\nSaving plots to: {self.output_dir}")
        print("-" * 70)
        
        # Create all plots
        self.plot_metrics_comparison()
        self.plot_accuracy_comparison()
        self.plot_confusion_matrices()
        self.plot_radar_chart()
        self.plot_metric_trends()
        self.plot_summary_dashboard()
        
        print("-" * 70)
        print(f"\n✅ All visualizations saved to: {self.output_dir}")
        print("\nGenerated files:")
        for file in sorted(self.output_dir.glob("*.png")):
            print(f"  • {file.name}")


def main():
    """Main function to run visualization."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize chatbot evaluation metrics')
    parser.add_argument('--results', type=str, default=None,
                       help='Path to evaluation_results.json file (optional)')
    parser.add_argument('--no-eval', action='store_true',
                       help='Skip evaluation if results file not found')
    
    args = parser.parse_args()
    
    if not HAS_MATPLOTLIB:
        print("Error: matplotlib and seaborn are required.")
        print("Please install: pip install matplotlib seaborn")
        sys.exit(1)
    
    visualizer = EvaluationVisualizer()
    
    if args.results:
        if Path(args.results).exists():
            visualizer.visualize_all(results_file=args.results)
        else:
            print(f"Error: Results file not found: {args.results}")
            if not args.no_eval:
                print("Running evaluation instead...")
                visualizer.visualize_all()
            else:
                sys.exit(1)
    else:
        # Try to load existing results
        results_file = "evaluation_results.json"
        if Path(results_file).exists():
            print(f"Found existing results file: {results_file}")
            visualizer.visualize_all(results_file=results_file)
        else:
            if args.no_eval:
                print("Error: No results file found and --no-eval specified.")
                sys.exit(1)
            print("No results file found. Running evaluation...")
            visualizer.visualize_all()


if __name__ == "__main__":
    main()

