import pytest
from app.features import FinBERTExtractor, RuleBasedExtractor

def test_rule_based_extractor_basic():
    extractor = RuleBasedExtractor()
    feats = extractor.extract("hawkish dovish uncertain", None, 1.0, 2.0, 1.5, None)
    assert isinstance(feats, dict)
    assert "bias" in feats
    assert "z_surprise" in feats
    assert "stance" in feats
    assert "uncertainty" in feats
    assert "time_to_deadline" in feats

@pytest.mark.skip(reason="FinBERT requires model download and torch")
def test_finbert_extractor_sentiment():
    extractor = FinBERTExtractor()
    feats = extractor.extract("Stocks rally on positive earnings.")
    assert "finbert_positive" in feats
    assert "finbert_negative" in feats
    assert "finbert_neutral" in feats
