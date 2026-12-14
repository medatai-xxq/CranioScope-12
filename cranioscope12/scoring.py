"""Uncalibrated 0–1 presentation of the fixed disease-training logits."""
import math

DISPLAY_TEMPERATURE = 0.07

def reference_score_01(raw_score):
    if raw_score is None:
        return None
    value = float(raw_score)
    if not math.isfinite(value):
        raise ValueError('Nonfinite raw score')
    z = value / DISPLAY_TEMPERATURE
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def presentation(scores):
    return {
        'reference_scores_01': {key: reference_score_01(value) for key, value in scores.items()},
        'score_mapping': {'formula': 'sigmoid(raw_score / 0.07)',
                          'temperature': DISPLAY_TEMPERATURE,
                          'calibrated': False, 'diagnostic_threshold': None,
                          'meaning': 'Uncalibrated reference score, not disease probability'},
    }
