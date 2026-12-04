"""Свинги (pivot high / pivot low) без заглядывания в будущее.

Определение (одинаково в Python и Pine):
  свинг-хай на баре i, если high[i] — максимум окна [i-N, i+N] и high[i] строго больше
  всех high правой части (i+1..i+N). Свинг-лоу — зеркально.
Свинг становится ИЗВЕСТЕН только на баре i+N (подтверждение). Все детекторы используют
именно момент подтверждения, поэтому в бэктесте нет look-ahead.
Pine-эквивалент на баре t:  high[N] == ta.highest(high, 2N+1) and high[N] > ta.highest(high, N)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_max(a: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(a).rolling(w, min_periods=w).max().to_numpy()


def _rolling_min(a: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(a).rolling(w, min_periods=w).min().to_numpy()


def pivots_confirmed(high: np.ndarray, low: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает два массива длины len(high).

    ph_conf[t] = цена свинг-хая, подтверждённого на баре t (сам свинг на баре t-n), иначе NaN.
    pl_conf[t] = аналогично для свинг-лоу.
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    size = len(high)
    ph = np.full(size, np.nan)
    pl = np.full(size, np.nan)
    if size < 2 * n + 1:
        return ph, pl
    win_max = _rolling_max(high, 2 * n + 1)   # max(high[t-2n..t])
    right_max = _rolling_max(high, n)         # max(high[t-n+1..t])
    win_min = _rolling_min(low, 2 * n + 1)
    right_min = _rolling_min(low, n)
    for t in range(2 * n, size):
        c_h, c_l = high[t - n], low[t - n]
        if c_h == win_max[t] and c_h > right_max[t]:
            ph[t] = c_h
        if c_l == win_min[t] and c_l < right_min[t]:
            pl[t] = c_l
    return ph, pl


def pivot_bars(ph_conf: np.ndarray, n: int) -> list[int]:
    """Индексы баров самих свингов (для тестов/визуализации)."""
    return [int(t - n) for t in np.where(~np.isnan(ph_conf))[0]]
