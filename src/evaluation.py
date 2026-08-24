
"""Evaluation helpers: exact-match complete FEATS accuracy and per-attribute metrics."""
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def exact_feats_match(gold_dict, pred_dict, attrs):
    return all(gold_dict.get(a) == pred_dict.get(a) for a in attrs)
