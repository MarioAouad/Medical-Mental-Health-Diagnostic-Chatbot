import os
import pandas as pd
from typing import Dict, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CLEAN_DIR = os.path.join(ROOT, "cleaned")

FILES = {
    "master": "disease_master.csv",
    "symptom_severity": "symptom_severity.csv",
    "disease_symptoms": "disease_symptoms.csv",
    "disease_symptoms_agg": "disease_symptoms_agg.csv",
    "disease_precautions": "disease_precautions.csv",
    "disease_treatments": "disease_treatments.csv",
    "mental_posts": "mental_health_posts.csv",
}


def load_all() -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    for key, fname in FILES.items():
        path = os.path.join(CLEAN_DIR, fname)
        if os.path.exists(path):
            try:
                # Try reading with error handling for problematic files
                data[key] = pd.read_csv(path, on_bad_lines='skip', engine='python', encoding='utf-8')
            except Exception as e:
                print(f"Warning: Error loading {fname}: {e}")
                print(f"Attempting to load with alternative settings...")
                try:
                    # Try with different encoding and error handling
                    data[key] = pd.read_csv(path, encoding='latin-1', on_bad_lines='skip', engine='python')
                except Exception as e2:
                    print(f"Error: Could not load {fname} even with alternative settings: {e2}")
                    data[key] = pd.DataFrame()
        else:
            data[key] = pd.DataFrame()
    return data


def get_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = load_all()
    return (
        d["master"],
        d["symptom_severity"],
        d["disease_symptoms"],
        d["disease_precautions"],
        d["disease_treatments"],
    )


