"""Тренд старшего ТФ: структура HH/HL vs LH/LL по подтверждённым свингам + опциональный EMA-фильтр.

structure: +1, если последний свинг-хай > предыдущего (HH) И последний свинг-лоу > предыдущего (HL);
           -1, если LH И LL; иначе 0 (смешанная структура = нейтрально).
ema:       +1, если close > EMA, -1 если close < EMA.
structure_ema: структура, подтверждённая EMA (иначе 0).

Перенос на младший ТФ без репейнта: LTF-бар с временем открытия T получает тренд
последнего HTF-бара, который ЗАКРЫЛСЯ не позже T (htf_open + htf_len <= T).
Это точный аналог Pine: request.security(..., f()[1], lookahead=barmerge.lookahead_on).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bot.strategy.indicators import ema
from bot.strategy.swings import pivots_confirmed


def structure_trend(high: np.ndarray, low: np.ndarray, n: int) -> np.ndarray:
    ph, pl = pivots_confirmed(high, low, n)
    out = np.zeros(len(high), dtype=int)
    last_h = prev_h = last_l = prev_l = np.nan
    for t in range(len(high)):
        if not np.isnan(ph[t]):
            prev_h, last_h = last_h, ph[t]
        if not np.isnan(pl[t]):
            prev_l, last_l = last_l, pl[t]
        if np.isnan(prev_h) or np.isnan(prev_l):
            continue
        if last_h > prev_h and last_l > prev_l:
            out[t] = 1
        elif last_h < prev_h and last_l < prev_l:
            out[t] = -1
    return out


def htf_trend(df_htf: pd.DataFrame, n: int, mode: str = "structure_ema", ema_length: int = 50) -> np.ndarray:
    h, l, c = (df_htf[k].to_numpy(float) for k in ("high", "low", "close"))
    st = structure_trend(h, l, n)
    if mode == "structure":
        return st
    e = ema(c, ema_length)
    ema_dir = np.where(np.isnan(e), 0, np.sign(c - e)).astype(int)
    if mode == "ema":
        return ema_dir
    return np.where(st == ema_dir, st, 0).astype(int)


def align_to_ltf(ltf_ts: np.ndarray, htf_ts: np.ndarray, htf_values: np.ndarray, htf_ms: int) -> np.ndarray:
    """Для каждого LTF open-time берёт значение последнего ЗАКРЫТОГО к этому моменту HTF-бара."""
    htf_close = np.asarray(htf_ts, dtype="int64") + htf_ms
    idx = np.searchsorted(htf_close, np.asarray(ltf_ts, dtype="int64"), side="right") - 1
    out = np.zeros(len(ltf_ts), dtype=int)
    ok = idx >= 0
    out[ok] = np.asarray(htf_values)[idx[ok]]
    return out
