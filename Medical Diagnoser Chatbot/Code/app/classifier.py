from typing import Tuple, Dict, Any, Optional, List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import time

# Transformer imports
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    pipeline = None


def build_mental_vs_physical_dataset(mental_posts: pd.DataFrame, disease_master: pd.DataFrame, disease_symptoms_agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Mental: use titles + bodies from posts labeled
    if not mental_posts.empty:
        mp = mental_posts.copy()
        mp["text"] = (mp.get("title", "").fillna("").astype(str) + " " + mp.get("body", "").fillna("").astype(str)).str.strip()
        mp = mp[mp["text"].str.len() > 20]
        for lbl, df in mp.groupby("label"):
            n = len(df)
            if n <= 0:
                continue
            if n <= 4000:
                sample_series = df["text"]
            else:
                sample_series = df["text"].sample(4000, random_state=42)
            for t in sample_series:
                rows.append({"text": t, "label": "MENTAL"})
    # Physical: use symptom-based text (not descriptions) to match how users actually describe symptoms
    # Create natural language symptom descriptions like "I have fever, cough, chest pain"
    if not disease_symptoms_agg.empty:
        ds = disease_symptoms_agg.copy()
        ds["symp"] = ds.get("symptoms", "").fillna("").astype(str)
        ds = ds[ds["symp"].str.len() > 10]
        if len(ds) > 0:
            if len(ds) > 4000:
                ds = ds.sample(4000, random_state=42)
            for _, row in ds.iterrows():
                symptoms_text = row["symp"]
                # Create natural language format: "I have symptom1, symptom2, symptom3"
                # Parse symptoms (they're separated by semicolons or commas in agg format)
                symptoms_list = [s.strip() for s in symptoms_text.replace(";", ",").split(",") if s.strip()]
                if len(symptoms_list) >= 2:
                    symptom_text = "I have " + ", ".join(symptoms_list[:5])  # Use up to 5 symptoms
                    if len(symptom_text) > 20:
                        rows.append({"text": symptom_text, "label": "PHYSICAL"})
    return pd.DataFrame(rows)


def train_classifier(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Any]]:
    if df.empty or df["label"].nunique() < 2 or len(df) < 20:
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, n_jobs=1))])
        report: Dict[str, Any] = {}
        return pipe, report
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(str).tolist()
    test_size = 0.2 if len(df) * 0.2 >= df["label"].nunique() * 2 else 0.1
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=None)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=1)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    return pipe, report


def build_mental_subtype_dataset(mental_posts: pd.DataFrame) -> pd.DataFrame:
    if mental_posts.empty:
        return pd.DataFrame(columns=["text", "label"])
    mp = mental_posts.copy()
    mp["text"] = (mp.get("title", "").fillna("").astype(str) + " " + mp.get("body", "").fillna("").astype(str)).str.strip()
    mp = mp[mp["text"].str.len() > 20]
    keep = mp["label"].isin(["ADHD", "OCD", "ASPERGERS", "DEPRESSION", "PTSD"])
    mp = mp[keep]
    # Balance per class
    parts = []
    for lbl, df in mp.groupby("label"):
        n = len(df)
        if n <= 0:
            continue
        if n > 4000:
            parts.append(df.sample(4000, random_state=42))
        else:
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["text", "label"])
    mp = pd.concat(parts, ignore_index=True)
    return mp[["text", "label"]].rename(columns={"label": "label"})


def train_subtype_classifier(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Any]]:
    if df.empty or df["label"].nunique() < 2 or len(df) < 50:
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=30000)), ("clf", LogisticRegression(max_iter=1000, n_jobs=1))])
        report: Dict[str, Any] = {}
        return pipe, report
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(str).tolist()
    test_size = 0.2 if len(df) * 0.2 >= df["label"].nunique() * 2 else 0.1
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=None)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=1)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    return pipe, report


def benchmark_models(
    df: pd.DataFrame,
    transformer_model_name: str = "distilbert-base-uncased",
    transformer_epochs: int = 1
) -> Dict[str, Any]:
    """
    Benchmark TF-IDF + Logistic Regression vs Transformer models.
    
    Args:
        df: DataFrame with 'text' and 'label' columns
        transformer_model_name: HuggingFace model name for transformer
        transformer_epochs: Number of training epochs for transformer
        
    Returns:
        Dictionary with benchmark results for both models
    """
    if df.empty or df["label"].nunique() < 2 or len(df) < 20:
        return {"error": "Insufficient data for benchmarking"}
    
    results = {
        "dataset_size": len(df),
        "num_classes": df["label"].nunique()
    }
    
    # Split data
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(str).tolist()
    test_size = 0.2 if len(df) * 0.2 >= df["label"].nunique() * 2 else 0.1
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=None
        )
    
    results["train_size"] = len(X_train)
    results["test_size"] = len(X_test)
    
    # Benchmark TF-IDF + Logistic Regression
    print("Training TF-IDF + Logistic Regression...")
    start_time = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=1)),
    ])
    pipe.fit(X_train, y_train)
    train_time_tfidf = time.time() - start_time
    
    # Evaluate TF-IDF + LR
    start_time = time.time()
    y_pred_tfidf = pipe.predict(X_test)
    inference_time_tfidf = time.time() - start_time
    
    accuracy_tfidf = accuracy_score(y_test, y_pred_tfidf)
    precision_tfidf, recall_tfidf, f1_tfidf, _ = precision_recall_fscore_support(
        y_test, y_pred_tfidf, average='weighted', zero_division=0
    )
    
    results["tfidf_lr"] = {
        "accuracy": float(accuracy_tfidf),
        "precision": float(precision_tfidf),
        "recall": float(recall_tfidf),
        "f1": float(f1_tfidf),
        "train_time_seconds": train_time_tfidf,
        "inference_time_seconds": inference_time_tfidf / len(X_test)  # Per-sample
    }
    
    # Benchmark Transformer
    print("Training Transformer model...")
    try:
        from app.transformer_classifier import train_transformer_classifier
        
        start_time = time.time()
        transformer_clf, transformer_report = train_transformer_classifier(
            pd.DataFrame({"text": X_train, "label": y_train}),
            model_name=transformer_model_name,
            epochs=transformer_epochs,
            batch_size=16
        )
        train_time_transformer = time.time() - start_time
        
        if transformer_clf is not None and "error" not in transformer_report:
            # Evaluate transformer
            start_time = time.time()
            y_pred_transformer = transformer_clf.predict(X_test)
            inference_time_transformer = time.time() - start_time
            
            if y_pred_transformer:
                accuracy_transformer = accuracy_score(y_test, y_pred_transformer)
                precision_transformer, recall_transformer, f1_transformer, _ = precision_recall_fscore_support(
                    y_test, y_pred_transformer, average='weighted', zero_division=0
                )
                
                results["transformer"] = {
                    "accuracy": float(accuracy_transformer),
                    "precision": float(precision_transformer),
                    "recall": float(recall_transformer),
                    "f1": float(f1_transformer),
                    "train_time_seconds": train_time_transformer,
                    "inference_time_seconds": inference_time_transformer / len(X_test)  # Per-sample
                }
            else:
                results["transformer"] = {"error": "Prediction failed"}
        else:
            results["transformer"] = transformer_report if transformer_report else {"error": "Training failed"}
    except Exception as e:
        results["transformer"] = {"error": str(e)}
    
    # Comparison
    if "error" not in results.get("transformer", {}):
        tfidf = results["tfidf_lr"]
        transformer = results["transformer"]
        
        results["comparison"] = {
            "accuracy_diff": transformer["accuracy"] - tfidf["accuracy"],
            "precision_diff": transformer["precision"] - tfidf["precision"],
            "recall_diff": transformer["recall"] - tfidf["recall"],
            "f1_diff": transformer["f1"] - tfidf["f1"],
            "train_time_ratio": transformer["train_time_seconds"] / tfidf["train_time_seconds"] if tfidf["train_time_seconds"] > 0 else 0,
            "inference_time_ratio": transformer["inference_time_seconds"] / tfidf["inference_time_seconds"] if tfidf["inference_time_seconds"] > 0 else 0,
            "best_model": "transformer" if transformer["accuracy"] > tfidf["accuracy"] else "tfidf_lr"
        }
    
    return results