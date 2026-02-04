from typing import List, Dict, Tuple, Optional
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import os
import joblib

DANGER_NUM = {"Low": 0.3, "Medium": 0.6, "High": 0.9}
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "risk_regression_model.pkl")
LABEL_ENCODER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "risk_label_encoder.pkl")

# Global variables for model and encoders
_risk_model: Optional[RandomForestRegressor] = None
_danger_encoder: Optional[LabelEncoder] = None
_sentiment_encoder: Optional[LabelEncoder] = None


def _generate_training_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate training data for risk regression model based on the original formula.
    This creates a diverse dataset covering various combinations of inputs.
    """
    np.random.seed(random_state)
    data = []
    
    for _ in range(n_samples):
        # Generate diverse inputs
        match_score = np.random.randint(0, 50)  # 0-50 range
        danger_level = np.random.choice(["Low", "Medium", "High", ""])
        sentiment_label = np.random.choice(["POSITIVE", "NEUTRAL", "NEGATIVE"])
        symptom_count = np.random.randint(1, 15)  # 1-14 symptoms
        
        # Calculate target using original formula
        base = min(1.0, match_score / 40.0)
        danger = DANGER_NUM.get(str(danger_level), 0.5)
        emo = 0.0 if sentiment_label == "POSITIVE" else 0.05 if sentiment_label == "NEUTRAL" else 0.1
        sc = base * 0.5 + danger * 0.4 + min(1.0, symptom_count / 10.0) * 0.1 + emo
        target = float(max(0.0, min(1.0, sc)))
        
        data.append({
            "match_score": match_score,
            "danger_level": danger_level,
            "sentiment_label": sentiment_label,
            "symptom_count": symptom_count,
            "risk_score": target
        })
    
    return pd.DataFrame(data)


def train_risk_regression_model(
    training_data: Optional[pd.DataFrame] = None,
    n_samples: int = 5000,
    model_type: str = "random_forest",
    save_model: bool = True
) -> Tuple[RandomForestRegressor, Dict[str, float]]:
    """
    Train a regression model to predict risk scores.
    
    Args:
        training_data: Optional DataFrame with columns: match_score, danger_level, 
                      sentiment_label, symptom_count, risk_score
        n_samples: Number of samples to generate if training_data is None
        model_type: "random_forest" or "gradient_boosting"
        save_model: Whether to save the trained model to disk
    
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    global _risk_model, _danger_encoder, _sentiment_encoder
    
    # Generate or use provided training data
    if training_data is None:
        df = _generate_training_data(n_samples=n_samples)
    else:
        df = training_data.copy()
    
    # Prepare features
    X = df[["match_score", "danger_level", "sentiment_label", "symptom_count"]].copy()
    y = df["risk_score"].values
    
    # Encode categorical variables
    _danger_encoder = LabelEncoder()
    _sentiment_encoder = LabelEncoder()
    
    # Handle missing/empty danger_level
    X["danger_level"] = X["danger_level"].fillna("").astype(str)
    X["danger_level_encoded"] = _danger_encoder.fit_transform(X["danger_level"])
    X["sentiment_encoded"] = _sentiment_encoder.fit_transform(X["sentiment_label"])
    
    # Create feature matrix
    X_features = np.column_stack([
        X["match_score"].values,
        X["danger_level_encoded"].values,
        X["sentiment_encoded"].values,
        X["symptom_count"].values
    ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y, test_size=0.2, random_state=42
    )
    
    # Train model
    if model_type == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
    else:  # random_forest (default)
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        "train_mse": mean_squared_error(y_train, y_pred_train),
        "test_mse": mean_squared_error(y_test, y_pred_test),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "train_mae": mean_absolute_error(y_train, y_pred_train),
        "test_mae": mean_absolute_error(y_test, y_pred_test),
        "train_r2": r2_score(y_train, y_pred_train),
        "test_r2": r2_score(y_test, y_pred_test),
    }
    
    _risk_model = model
    
    # Save model and encoders
    if save_model:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump({
            "danger_encoder": _danger_encoder,
            "sentiment_encoder": _sentiment_encoder
        }, LABEL_ENCODER_PATH)
    
    return model, metrics


def load_risk_regression_model() -> bool:
    """
    Load the trained risk regression model from disk.
    
    Returns:
        True if model loaded successfully, False otherwise
    """
    global _risk_model, _danger_encoder, _sentiment_encoder
    
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_ENCODER_PATH):
            _risk_model = joblib.load(MODEL_PATH)
            encoders = joblib.load(LABEL_ENCODER_PATH)
            _danger_encoder = encoders["danger_encoder"]
            _sentiment_encoder = encoders["sentiment_encoder"]
            return True
    except Exception as e:
        print(f"Warning: Could not load risk regression model: {e}")
    
    return False


def risk_score(
    match_score: int,
    danger_level: str,
    sentiment_label: str,
    symptom_count: int,
    use_ml: bool = True,
) -> float:
    """
    Calculate risk score using ML regression model or fallback to rule-based.
    
    Args:
        match_score: Disease-symptom match score
        danger_level: "Low", "Medium", "High", or ""
        sentiment_label: "POSITIVE", "NEUTRAL", or "NEGATIVE"
        symptom_count: Number of symptoms reported
        use_ml: Whether to use ML model (True) or rule-based (False)
    
    Returns:
        Risk score between 0.0 and 1.0
    """
    global _risk_model, _danger_encoder, _sentiment_encoder
    
    # Try to use ML model if requested and available
    if use_ml:
        # Load model if not already loaded
        if _risk_model is None:
            if not load_risk_regression_model():
                # Fallback to rule-based if model not available
                use_ml = False
        
        if use_ml and _risk_model is not None:
            try:
                # Prepare features
                danger_level_str = str(danger_level).strip() if danger_level else ""
                sentiment_str = str(sentiment_label).strip()
                
                # Encode categorical features
                if danger_level_str not in _danger_encoder.classes_:
                    # Handle unseen danger level
                    danger_encoded = _danger_encoder.transform([""])[0] if "" in _danger_encoder.classes_ else 0
                else:
                    danger_encoded = _danger_encoder.transform([danger_level_str])[0]
                
                if sentiment_str not in _sentiment_encoder.classes_:
                    # Handle unseen sentiment
                    sentiment_encoded = _sentiment_encoder.transform(["NEUTRAL"])[0] if "NEUTRAL" in _sentiment_encoder.classes_ else 0
                else:
                    sentiment_encoded = _sentiment_encoder.transform([sentiment_str])[0]
                
                # Create feature array
                features = np.array([[match_score, danger_encoded, sentiment_encoded, symptom_count]])
                
                # Predict
                prediction = _risk_model.predict(features)[0]
                
                # Ensure output is in valid range
                return float(max(0.0, min(1.0, prediction)))
            except Exception as e:
                # Fallback to rule-based on error
                print(f"Warning: ML prediction failed, using rule-based: {e}")
                use_ml = False
    
    # Rule-based fallback (original formula)
    if not use_ml:
        base = min(1.0, match_score / 40.0)  # normalize by heuristic
        danger = DANGER_NUM.get(str(danger_level), 0.5)
        emo = 0.0 if sentiment_label == "POSITIVE" else 0.05 if sentiment_label == "NEUTRAL" else 0.1
        sc = base * 0.5 + danger * 0.4 + min(1.0, symptom_count / 10.0) * 0.1 + emo
        return float(max(0.0, min(1.0, sc)))
    
    return 0.5


def triage_advice(score: float, symptoms: List[str], danger_level: str = "") -> str:
    """Generate triage advice based on risk score and danger level. Only urgent for High danger."""
    urgent_symptoms = {"chest_pain", "shortness_of_breath", "breathlessness", "loss_of_consciousness", "blood_in_sputum", "coma"}
    danger_high = str(danger_level).strip().lower() == "high"
    danger_medium = str(danger_level).strip().lower() == "medium"
    
    # Only show "urgent/immediately" for High danger or very high risk + urgent symptoms
    if danger_high and (score >= 0.7 or any(s in urgent_symptoms for s in symptoms)):
        return "Seek urgent medical care immediately."
    if score >= 0.8 and any(s in urgent_symptoms for s in symptoms):
        return "Seek urgent medical care immediately."
    if danger_medium and score >= 0.6:
        return "Consult a doctor within 24-48 hours."
    if score >= 0.7:
        return "Consult a doctor within 24-48 hours."
    if score >= 0.5:
        return "Schedule an appointment with a healthcare provider soon."
    if score >= 0.4:
        return "Monitor symptoms and consult a primary care provider if they persist or worsen."
    return "Low immediate risk; follow precautions and self-care guidance."


