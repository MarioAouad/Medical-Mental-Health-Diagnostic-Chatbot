## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Steps

1. **Navigate to the project directory:**

   ```bash
   cd Code
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data (if needed):**
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('vader_lexicon')
   ```

## Dependencies

The project requires the following Python packages (see `requirements.txt`):

- **pandas** (>=2.0.0): Data manipulation and CSV handling
- **numpy** (>=1.24.0): Numerical computations
- **scikit-learn** (>=1.3.0): Machine learning models (TF-IDF, Logistic Regression, Random Forest)
- **nltk** (>=3.8.1): Natural language processing utilities
- **transformers** (>=4.40.0): Pre-trained transformer models (DistilBERT, BART)
- **torch** (>=2.1.0): PyTorch for transformer models
- **sentencepiece** (>=0.1.99): Tokenization for transformers
- **scipy** (>=1.10.0): Scientific computing
- **joblib** (>=1.3.0): Model serialization
- **matplotlib** (>=3.7.0): Plotting and visualization
- **seaborn** (>=0.12.0): Statistical data visualization

## Quick Start

### 1. Prepare Data (First Time Only)

If you need to regenerate cleaned datasets from raw data:

```bash
python scripts/prepare_datasets.py
```

This processes raw data from `Medical Symptom Checking Chatbot DataSets/` and creates cleaned files in `cleaned/`.

### 2. Run the Chatbot

```bash
python run_cli.py
```

The chatbot will:

- Load all datasets
- Train ML models (takes 10-30 seconds on first run)
- Load/train risk regression model
- Start interactive conversation


Type `quit` or `exit` to stop.

### Evaluation Output

```bash
python evaluate_chatbot.py
```

The script will:

- Test on available datasets
- Print metrics for each task
- Save results to `evaluation_results.json` (in the Code/ directory)

### Visualization

Create comprehensive graphs and charts for evaluation metrics:

```bash
python visualize_evaluation.py
```

This will:

- Run evaluation (or load from `evaluation_results.json` if available)
- Generate multiple visualization plots:
  - **Metrics Comparison**: Bar chart comparing Accuracy, Precision, Recall, F1-Score
  - **Accuracy Comparison**: Bar chart showing accuracy across all tasks
  - **Confusion Matrices**: Heatmaps for classification tasks
  - **Radar Chart**: Spider/radar chart showing all metrics
  - **Metric Trends**: Line plot showing metric trends
  - **Summary Dashboard**: Comprehensive dashboard with all metrics

All plots are saved to `evaluation_plots/` directory.

### Evaluation Metrics Explained

- **Accuracy**: Percentage of correct predictions
- **Precision**: How many positive predictions were actually correct
- **Recall**: How many actual positives were correctly identified
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)
- **Top-1 Accuracy**: Correct disease is the #1 prediction
- **Top-3 Accuracy**: Correct disease is in the top 3 predictions

## Benchmarking

The benchmark system compares our model with baseline models (simple keyword-based approaches) to demonstrate the value of ML.

### Option 1: Comprehensive Benchmark (Recommended)

Compares our model with baseline models:

```bash
python scripts/comprehensive_benchmark.py
```

This will:

- Test mental vs physical classification
- Test mental health subtype classification
- Test disease matching accuracy
- Compare current models vs baseline models
- Save results to `benchmark_results/comprehensive_benchmark_results.json`

**Analyze Results:**

```bash
python scripts/analyze_benchmark_results.py
```

This provides a user-friendly summary of benchmark results.

### Option 2: ML Model Benchmark (TF-IDF vs Transformer)

Compares different ML approaches:

```bash
python scripts/benchmark_models.py
```

This will:

- Compare TF-IDF + Logistic Regression vs Transformer (DistilBERT)
- Test on mental vs physical classification
- Test on mental health subtype classification
- Save results to `benchmark_results/` directory

### Understanding Benchmark Results

**Positive Improvement Values:**

- If `accuracy_diff` is positive, our model performs better than baseline
- If `accuracy_improvement_pct` is positive, our model is X% better

This means our ML model is working well and significantly outperforms simple keyword matching.

### Baseline Models Explained

- **Baseline Mental vs Physical**: Simple keyword matching (counts mental vs physical keywords)
- **Baseline Mental Subtype**: Keyword matching for each subtype (ADHD, OCD, etc.)
- **Baseline Disease Matcher**: Simple symptom keyword overlap

### Why Compare with Baselines?

1. **Understand ML Value**: See how much ML improves over simple rules

## Project Structure

```
Code/
├── app/                          # Main application code
│   ├── chatbot.py               # Main chatbot class
│   ├── classifier.py            # ML classifiers (mental vs physical, subtypes)
│   ├── baseline_model.py        # Baseline models for benchmarking
│   ├── risk_model.py            # Risk regression model
│   ├── disease_matcher.py       # Disease matching algorithm
│   ├── sentiment_emotion.py     # Sentiment analysis
│   ├── ner_keywords.py          # Named entity recognition
│   ├── conversation.py          # Intent detection and session management
│   ├── data_loader.py           # Data loading utilities
│   ├── prompts.py               # Response templates
│   ├── text_preprocess.py       # Text preprocessing
│   ├── synonyms.py              # Synonym handling
│   └── transformer_classifier.py # Transformer model support
├── cleaned/                      # Processed datasets (CSV files)
│   ├── disease_master.csv
│   ├── disease_symptoms.csv
│   ├── disease_treatments.csv
│   ├── disease_precautions.csv
│   ├── mental_health_posts.csv
│   └── ...
├── Medical Symptom Checking Chatbot DataSets/  # Raw data sources
├── models/                       # Saved ML models
│   ├── risk_regression_model.pkl
│   └── risk_label_encoder.pkl
├── scripts/                      # Utility scripts
│   ├── prepare_datasets.py      # Data preparation
│   ├── comprehensive_benchmark.py # Comprehensive benchmark
│   ├── benchmark_models.py       # ML model comparison
│   └── analyze_benchmark_results.py # Benchmark analysis
├── benchmark_results/            # Benchmark output files
├── evaluation_plots/             # Evaluation visualization plots
├── run_cli.py                   # Interactive CLI interface
├── evaluate_chatbot.py           # Evaluation script
├── visualize_evaluation.py       # Visualization script
├── requirements.txt             # Python dependencies
└── README.md                     # This file
```

**Quick Commands:**

- Run chatbot: `python run_cli.py`
- Evaluate: `python evaluate_chatbot.py`
- Visualize: `python visualize_evaluation.py`
- Benchmark: `python scripts/comprehensive_benchmark.py`
- Analyze benchmark: `python scripts/analyze_benchmark_results.py`
