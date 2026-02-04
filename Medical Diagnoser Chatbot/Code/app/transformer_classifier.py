from typing import Tuple, Dict, Any, Optional, List
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import time

# Transformer imports
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None


class TransformerClassifier:
    """Wrapper for pre-trained transformer models for text classification."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", num_labels: int = 2):
        """
        Initialize transformer classifier.
        
        Args:
            model_name: HuggingFace model name (default: distilbert-base-uncased)
            num_labels: Number of classification labels
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = None
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.device = "cuda" if (TRANSFORMERS_AVAILABLE and torch and torch.cuda.is_available()) else "cpu" if TRANSFORMERS_AVAILABLE else None
        
        if TRANSFORMERS_AVAILABLE:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=num_labels
                )
                if self.device:
                    self.model.to(self.device)
                self.model.eval()
            except Exception as e:
                print(f"Warning: Could not load transformer model {model_name}: {e}")
                self.model = None
    
    def fine_tune(self, X_train: List[str], y_train: List[str], epochs: int = 3, batch_size: int = 16):
        """
        Fine-tune the transformer model on training data.
        
        Args:
            X_train: Training texts
            y_train: Training labels
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            return
        
        from torch.utils.data import Dataset, DataLoader
        from torch.optim import AdamW
        
        # Create label mapping
        unique_labels = sorted(set(y_train))
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.reverse_label_map = {idx: label for label, idx in self.label_map.items()}
        
        # Update model for correct number of labels
        if len(unique_labels) != self.num_labels:
            self.num_labels = len(unique_labels)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels
            )
            if self.device:
                self.model.to(self.device)
        
        # Create dataset
        class TextDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, label_map, max_length=512):
                self.texts = texts
                self.labels = [label_map[label] for label in labels]
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = str(self.texts[idx])
                label = self.labels[idx]
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                return {
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten(),
                    'label': torch.tensor(label, dtype=torch.long)
                }
        
        train_dataset = TextDataset(X_train, y_train, self.tokenizer, self.label_map)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Training setup
        optimizer = AdamW(self.model.parameters(), lr=2e-5)
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")
        
        self.model.eval()
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Predict labels for given texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of predicted labels
        """
        if not TRANSFORMERS_AVAILABLE or self.model is None or not self.label_map:
            return []
        
        predictions = []
        self.model.eval()
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    str(text),
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                predicted_id = torch.argmax(logits, dim=-1).item()
                
                predicted_label = self.reverse_label_map.get(predicted_id, "UNKNOWN")
                predictions.append(predicted_label)
        
        return predictions
    
    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Predict label probabilities for given texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of dictionaries with label probabilities
        """
        if not TRANSFORMERS_AVAILABLE or self.model is None or not self.label_map:
            return []
        
        probabilities = []
        self.model.eval()
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    str(text),
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                
                prob_dict = {
                    self.reverse_label_map.get(i, "UNKNOWN"): float(probs[i])
                    for i in range(len(probs))
                }
                probabilities.append(prob_dict)
        
        return probabilities


def train_transformer_classifier(
    df: pd.DataFrame,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 3,
    batch_size: int = 16
) -> Tuple[Optional[TransformerClassifier], Dict[str, Any]]:
    """
    Train a transformer-based classifier.
    
    Args:
        df: DataFrame with 'text' and 'label' columns
        model_name: HuggingFace model name
        epochs: Number of training epochs
        batch_size: Batch size for training
        
    Returns:
        Tuple of (trained classifier, evaluation report)
    """
    if not TRANSFORMERS_AVAILABLE:
        return None, {"error": "Transformers library not available"}
    
    if df.empty or df["label"].nunique() < 2 or len(df) < 20:
        return None, {"error": "Insufficient data"}
    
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
    
    # Initialize and train transformer
    num_labels = df["label"].nunique()
    classifier = TransformerClassifier(model_name=model_name, num_labels=num_labels)
    
    if classifier.model is None:
        return None, {"error": "Could not initialize transformer model"}
    
    print(f"Fine-tuning {model_name} on {len(X_train)} training samples...")
    classifier.fine_tune(X_train, y_train, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    print("Evaluating transformer model...")
    y_pred = classifier.predict(X_test)
    
    if y_pred:
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        report = classification_report(y_test, y_pred, output_dict=True)
        report["accuracy"] = accuracy
        report["precision"] = precision
        report["recall"] = recall
        report["f1"] = f1
    else:
        report = {"error": "Prediction failed"}
    
    return classifier, report



