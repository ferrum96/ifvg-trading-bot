"""Базовые индикаторы, совместимые по формулам с Pine Script (ta.rma / ta.atr / ta.ema)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _seeded_recursive(values: np.ndarray, length: int, alpha: float) -> np.ndarray:
    """Рекурсивное сглаживание, засеянное SMA первых `length` значений (как в Pine)."""
    out = np.full(len(values), np.nan)
    if len(values) < length:
        return out
    out[length - 1] = np.mean(values[:length])
    for i in range(length, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def rma(values: np.ndarray, length: int) -> np.ndarray:
    return _seeded_recursive(np.asarray(values, float), length, 1.0 / length)


def ema(values: np.ndarray, length: int) -> np.ndarray:
    return _seeded_recursive(np.asarray(values, float), length, 2.0 / (length + 1))


def true_range(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    prev_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    return tr


def atr(df: pd.DataFrame, length: int = 14) -> np.ndarray:
    return rma(true_range(df), length)
