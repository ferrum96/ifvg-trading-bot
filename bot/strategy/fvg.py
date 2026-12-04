"""Трёхсвечной Fair Value Gap (имбаланс).

Бычий FVG, сформированный на баре t (свечи t-2, t-1, t):  low[t] > high[t-2]
    зона: bottom = high[t-2], top = low[t]
Медвежий FVG:  high[t] < low[t-2]
    зона: top = low[t-2], bottom = high[t]
FVG известен по закрытию бара t (без look-ahead).

Инверсия (IFVG):
* бычий FVG инвертируется (становится сопротивлением), когда ТЕЛО свечи закрывается
  НИЖЕ его нижней границы: close < bottom  → сигнал на ШОРТ;
* медвежий FVG инвертируется, когда close > top → сигнал на ЛОНГ.
Тени (прокол фитилём) инверсией НЕ считаются — только close.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FVG:
    kind: str      # "bull" | "bear"
    top: float
    bottom: float
    bar: int       # бар формирования (третья свеча), FVG известен на его закрытии

    @property
    def size(self) -> float:
        return self.top - self.bottom


def detect_fvg_at(high: np.ndarray, low: np.ndarray, t: int, min_size: float = 0.0) -> list[FVG]:
    """FVG, сформированные на баре t (0, 1 или теоретически оба типа)."""
    out: list[FVG] = []
    if t < 2:
        return out
    if low[t] > high[t - 2] and (low[t] - high[t - 2]) >= min_size:
        out.append(FVG("bull", float(low[t]), float(high[t - 2]), t))
    if high[t] < low[t - 2] and (low[t - 2] - high[t]) >= min_size:
        out.append(FVG("bear", float(low[t - 2]), float(high[t]), t))
    return out


def detect_all_fvg(df: pd.DataFrame, min_size: float | np.ndarray = 0.0) -> list[FVG]:
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    res: list[FVG] = []
    for t in range(2, len(df)):
        ms = float(min_size[t]) if isinstance(min_size, np.ndarray) else float(min_size)
        if np.isnan(ms):
            ms = 0.0
        res.extend(detect_fvg_at(h, l, t, ms))
    return res


def is_inverted(fvg: FVG, close: float) -> bool:
    """True, если close закрепился телом за противоположной границей FVG."""
    return close < fvg.bottom if fvg.kind == "bull" else close > fvg.top
