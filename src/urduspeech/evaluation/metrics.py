"""Classification and ASR metrics."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "n": int(len(y_true)),
    }


# ---------------------------------------------------------------- ASR
_PUNCT = re.compile(r"[،؛؟۔٫٬.,!?;:\"'()\[\]{}\-–—…«»“”‘’]")


def normalize_urdu(text: str) -> str:
    """Normalisation applied to BOTH reference and hypothesis before WER/CER:
    Unicode NFKC, unify Arabic/Farsi letter variants that Urdu writers use
    interchangeably (ي/ی, ك/ک, ه/ہ), drop diacritics (zer/zabar/pesh etc.),
    remove punctuation, lower-case Latin script, collapse whitespace."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ه", "ہ")
    t = re.sub(r"[ً-ٰٟ]", "", t)  # harakat
    t = _PUNCT.sub(" ", t).lower()
    return re.sub(r"\s+", " ", t).strip()


def asr_metrics(refs: list[str], hyps: list[str]) -> dict:
    import jiwer
    r = [normalize_urdu(x) for x in refs]
    h = [normalize_urdu(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]
    r, h = [r[i] for i in keep], [h[i] if h[i] else "<empty>" for i in keep]
    return {"wer": float(jiwer.wer(r, h)), "cer": float(jiwer.cer(r, h)), "n": len(r)}


def per_utterance_wer(ref: str, hyp: str) -> float:
    import jiwer
    r, h = normalize_urdu(ref), normalize_urdu(hyp)
    if not r:
        return np.nan
    return float(jiwer.wer(r, h or "<empty>"))
