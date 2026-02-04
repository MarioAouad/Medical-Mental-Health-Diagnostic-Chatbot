from typing import Dict

try:
    from transformers import pipeline
except Exception:
    pipeline = None

try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
except Exception:
    nltk = None


class SentimentEmotion:
    def __init__(self) -> None:
        self.hf_sent = None
        if pipeline is not None:
            try:
                self.hf_sent = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
            except Exception:
                self.hf_sent = None
        self.vader = None
        if nltk is not None:
            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            try:
                self.vader = SentimentIntensityAnalyzer()
            except Exception:
                self.vader = None

    def sentiment(self, text: str) -> Dict[str, float | str]:
        if self.hf_sent is not None:
            try:
                res = self.hf_sent(text[:512])[0]
                return {"tool": "hf-sst2", "label": res["label"], "score": float(res["score"])}
            except Exception:
                pass
        if self.vader is not None:
            s = self.vader.polarity_scores(text or "")
            label = "POSITIVE" if s["compound"] >= 0.2 else "NEGATIVE" if s["compound"] <= -0.2 else "NEUTRAL"
            return {"tool": "vader", "label": label, "score": float(s["compound"])}
        return {"tool": "none", "label": "NEUTRAL", "score": 0.0}

    def emotion(self, text: str) -> Dict[str, float]:
        # Lightweight lexicon approach: map keywords to emotions (extendable)
        emo_map = {
            "anxiety": "anxious",
            "panic": "anxious",
            "fear": "anxious",
            "sad": "sadness",
            "depress": "sadness",
            "hopeless": "sadness",
            "angry": "anger",
            "anger": "anger",
            "frustrat": "anger",
            "happy": "joy",
            "joy": "joy",
            "excited": "joy",
        }
        scores: Dict[str, float] = {"anxious": 0.0, "sadness": 0.0, "anger": 0.0, "joy": 0.0}
        low = (text or "").lower()
        for k, emo in emo_map.items():
            if k in low:
                scores[emo] += 1.0
        # Normalize
        total = sum(scores.values())
        if total > 0:
            for k in list(scores.keys()):
                scores[k] /= total
        return scores


