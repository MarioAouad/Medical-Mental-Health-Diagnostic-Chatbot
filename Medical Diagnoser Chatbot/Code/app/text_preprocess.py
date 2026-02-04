import re
from typing import List

try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import sent_tokenize, word_tokenize
except Exception:
    nltk = None


def ensure_nltk() -> None:
    if nltk is None:
        return
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4", quiet=True)


def simple_sentence_split(text: str) -> List[str]:
    if not text:
        return []
    if nltk is not None:
        ensure_nltk()
        try:
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        except Exception:
            pass
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]  # fallback


def simple_tokenize(text: str) -> List[str]:
    if not text:
        return []
    if nltk is not None:
        ensure_nltk()
        try:
            return [t for t in word_tokenize(text) if t.strip()]  # includes punctuation tokens
        except Exception:
            pass
    return re.findall(r"[A-Za-z]+", text)


def lemmatize(tokens: List[str]) -> List[str]:
    if not tokens:
        return []
    if nltk is not None:
        ensure_nltk()
        try:
            lem = WordNetLemmatizer()
            return [lem.lemmatize(t.lower()) for t in tokens]
        except Exception:
            pass
    return [t.lower() for t in tokens]


def preprocess_text(text: str) -> List[str]:
    toks = simple_tokenize(text or "")
    toks = lemmatize(toks)
    return toks


