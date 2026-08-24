
"""BalMorph preprocessing utilities: text/feats normalization used at training and inference time."""
import re, unicodedata

def normalize_text(s):
    if s is None:
        return s
    s = s.replace("﻿", "")
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()

def parse_feats(feats):
    if feats in (None, "_", ""):
        return {}
    return dict(p.split("=", 1) for p in feats.split("|"))
