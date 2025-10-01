# Add at end of file
def extract(
    text: str,
    event_type: str | None = None,
    actual: float | None = None,
    forecast: float | None = None,
    prior: float | None = None,
    deadline: str | None = None,
    extractor=None
) -> dict[str, float]:
    if extractor is None:
        extractor = default_extractor
    return extractor.extract(text, event_type, actual, forecast, prior, deadline)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
# ...existing code...

class FinBERTExtractor:
    """
    Feature extractor using FinBERT for financial sentiment analysis.
    Extracts sentiment scores (positive, negative, neutral) as features.
    """
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
        self.model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")

    def extract(self, text: str, event_type: str | None = None, actual: float | None = None,
               forecast: float | None = None, prior: float | None = None, deadline: str | None = None) -> dict[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = torch.nn.functional.softmax(outputs.logits, dim=1)[0].tolist()
        # FinBERT order: [positive, negative, neutral]
        feats = {
            "finbert_positive": scores[0],
            "finbert_negative": scores[1],
            "finbert_neutral": scores[2],
        }
        # Optionally add rule-based features
        feats.update(RuleBasedExtractor().extract(text, event_type, actual, forecast, prior, deadline))
        return feats

class RuleBasedExtractor:
    """
    Simple rule-based feature extractor for financial news/events.
    Extracts stance, uncertainty, and surprise features.
    """
    def extract(self, text: str, event_type: str | None = None, actual: float | None = None,
                forecast: float | None = None, prior: float | None = None, deadline: str | None = None) -> dict[str, float]:
        stance = 0.0
        if _count_hits(text, hawkish) > _count_hits(text, dovish):
            stance = 1.0
        elif _count_hits(text, dovish) > _count_hits(text, hawkish):
            stance = -1.0
        uncertainty = float(_count_hits(text, uncertain_words))
        z_surprise = 0.0
        if actual is not None and forecast is not None:
            try:
                z_surprise = (actual - forecast) / (abs(forecast) + 1e-6)
            except Exception:
                z_surprise = 0.0
        time_to_deadline = 0.0
        if deadline:
            try:
                dt = parser.parse(deadline)
                time_to_deadline = (dt - datetime.now()).total_seconds() / 3600.0
            except Exception:
                time_to_deadline = 0.0
        return {
            "stance": stance,
            "uncertainty": uncertainty,
            "z_surprise": z_surprise,
            "time_to_deadline": time_to_deadline,
        }

# Example: use FinBERTExtractor as the default
default_extractor = FinBERTExtractor()
import re, math, regex
from datetime import datetime
from dateutil import parser

hawkish = [
    "hawkish","tăng lãi","thắt chặt","kiềm chế lạm phát","tăng lãi suất","thu hẹp bảng cân đối","taper","nóng","quá nóng","áp lực lạm phát"
]
dovish = [
    "dovish","giảm lãi","nới lỏng","hạ lãi suất","kích thích","qe","bơm tiền","hỗ trợ","mềm mỏng"
]
uncertain_words = ["không chắc","chưa rõ","uncertain","uncertainty","mơ hồ","mập mờ","could","might","possibly"]

def _count_hits(text: str, vocab: list[str]) -> int:
    """Count occurrences of vocab words in text (case-insensitive)."""
    t = text.lower()
    return sum(t.count(w) for w in vocab)

def sanitize_float(x: object) -> float | None:
    """Convert input to float, return None if not possible."""
    try:
        v = float(x)
        if v != v or v is None:  # NaN or None
            return None
        return v
    except (TypeError, ValueError):
        return None

