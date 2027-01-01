from __future__ import annotations

import numpy as np

REAL = 0
FAKE = 1
LABEL_MAP = {"real": REAL, "fake": FAKE}
CLASS_NAMES = ("real", "fake")


def p_fake(probs):
    if probs.shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"expected {len(CLASS_NAMES)} classes, got shape {tuple(probs.shape)}")
    return probs[..., FAKE]


def p_fake_from_logits(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return p_fake(exp / exp.sum(axis=-1, keepdims=True))
