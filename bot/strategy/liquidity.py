"""Ликвидность: несснятые свинг-уровни, снятие (sweep) и выбор цели для TP.

Пулы ликвидности = подтверждённые свинг-хаи (buy-side) и свинг-лоу (sell-side), которые цена
ещё не пробивала.

Sweep свинг-хая на баре t:  high[t] > level  И  close[t] < level  (прокол тенью и возврат).
Sweep свинг-лоу:            low[t]  < level  И  close[t] > level.
Любой пробитый уровень (sweep или пробой телом) удаляется из списка — он больше не
является ни объектом для sweep, ни целью для TP.

Equal highs/lows: два и более несснятых уровня, отличающихся не более чем на tol (доля ATR).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Level:
    price: float
    bar: int  # бар самого свинга


@dataclass
class Sweep:
    side: str        # "high" (сняты buy-side стопы → ищем шорт) | "low" (→ ищем лонг)
    level: float
    bar: int
    extreme: float   # high/low свечи-свипа
    used: bool = False


def process_sweeps(levels: list[Level], side: str, bar_high: float, bar_low: float,
                   bar_close: float, t: int) -> tuple[list[Level], Sweep | None]:
    """Удаляет пробитые уровни; возвращает (оставшиеся уровни, sweep или None).

    Если одной свечой снято несколько уровней, sweep-уровнем считается самый «дальний»
    из тех, за которыми тело закрылось обратно.
    """
    remaining: list[Level] = []
    swept: list[float] = []
    for lv in levels:
        if side == "high" and bar_high > lv.price:
            if bar_close < lv.price:
                swept.append(lv.price)
        elif side == "low" and bar_low < lv.price:
            if bar_close > lv.price:
                swept.append(lv.price)
        else:
            remaining.append(lv)
    if not swept:
        return remaining, None
    if side == "high":
        return remaining, Sweep("high", max(swept), t, bar_high)
    return remaining, Sweep("low", min(swept), t, bar_low)


def find_target(levels: list[Level], entry: float, direction: str, mode: str = "nearest",
                eq_tol: float = 0.0) -> tuple[float | None, bool]:
    """Ближайшая ликвидность в сторону сделки.

    direction="short": ищем несснятые свинг-лоу НИЖЕ entry (ближайший = максимальный);
    direction="long":  несснятые свинг-хаи ВЫШЕ entry (ближайший = минимальный).
    mode="equal_first": сначала ближайший уровень, входящий в кластер equal lows/highs,
    если таких нет — просто ближайший. Возвращает (цена, is_equal_cluster).
    """
    if direction == "short":
        cand = sorted((lv.price for lv in levels if lv.price < entry), reverse=True)
    else:
        cand = sorted(lv.price for lv in levels if lv.price > entry)
    if not cand:
        return None, False

    def is_equal(p: float) -> bool:
        return sum(1 for q in cand if abs(q - p) <= eq_tol) >= 2

    if mode == "equal_first":
        for p in cand:
            if is_equal(p):
                return p, True
    return cand[0], is_equal(cand[0])
