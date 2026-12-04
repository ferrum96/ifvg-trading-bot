"""Движок сигналов IFVG: тренд HTF → sweep ликвидности → FVG → инверсия телом свечи → SL/TP/RR.

ЛОГИКА НАПРАВЛЕНИЙ (на каждом ЗАКРЫТОМ баре t, по порядку):
 1. Sweep: проверяем несснятые свинг-уровни. Снятие свинг-хая (high>lvl, close<lvl) запоминается
    как «sweep high» (сняты buy-side стопы → ищем ШОРТ). Снятие свинг-лоу → «sweep low» (ищем ЛОНГ).
    Новый sweep той же стороны заменяет предыдущий.
 2. ШОРТ: есть неиспользованный sweep high не старше sweep_valid_bars баров, тренд HTF = -1,
    и close[t] < bottom активного БЫЧЬЕГО FVG, сформированного не ранее чем за
    fvg_lookback_before_sweep баров до sweep (типично — FVG, оставленный импульсом вверх
    в зону ликвидности). Это инверсия бычьего FVG → шорт по close[t].
    ЛОНГ — зеркально: sweep low, тренд +1, close[t] > top медвежьего FVG.
 3. SL шорта = максимум high от бара sweep до t (ближайший хай, включая фитиль свипа) + буфер.
    SL лонга = минимум low с бара sweep + буфер. Буфер = ATR*k или % от цены.
 4. TP = ближайшая несснятая ликвидность в сторону сделки (свинг-лоу для шорта, свинг-хай для
    лонга; режим equal_first предпочитает equal lows/highs).
 5. RR = |TP-entry| / |entry-SL|; RR < min_rr → сигнал пропускается (фиксируется как skipped).
 6. Sweep помечается использованным после первой оценки сигнала (взят или пропущен) —
    один sweep = максимум один сигнал (защита от дублей).
 7. Инвертированные FVG (любые, даже без сигнала) удаляются; FVG старше fvg_max_age удаляются;
    затем добавляются новые FVG бара t, затем новые подтверждённые свинги.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from bot.config import StrategyParams
from bot.strategy.fvg import FVG, detect_fvg_at
from bot.strategy.indicators import atr as atr_fn
from bot.strategy.liquidity import Level, Sweep, find_target, process_sweeps
from bot.strategy.swings import pivots_confirmed


@dataclass
class Signal:
    bar: int
    timestamp: int
    side: str            # "long" | "short"
    entry: float
    sl: float
    tp: float
    rr: float
    fvg_top: float
    fvg_bottom: float
    fvg_bar: int
    sweep_level: float
    sweep_bar: int
    target_equal: bool
    status: str = "ok"   # ok | skip_rr | skip_no_target | skip_sl_too_wide

    def to_dict(self) -> dict:
        return asdict(self)


def generate_signals(df: pd.DataFrame, trend: np.ndarray, p: StrategyParams) -> list[Signal]:
    """df — закрытые LTF-свечи (timestamp, open, high, low, close); trend — тренд HTF на каждом баре."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    ts = df["timestamp"].to_numpy("int64")
    n = len(df)
    atr = atr_fn(df, p.atr_length)
    ph, pl = pivots_confirmed(h, l, p.swing_length)

    highs: list[Level] = []
    lows: list[Level] = []
    bull_fvgs: list[FVG] = []
    bear_fvgs: list[FVG] = []
    sw_high: Sweep | None = None
    sw_low: Sweep | None = None
    signals: list[Signal] = []

    for t in range(n):
        a = atr[t]
        # 1. sweeps
        highs, s = process_sweeps(highs, "high", h[t], l[t], c[t], t)
        if s:
            sw_high = s
        lows, s = process_sweeps(lows, "low", h[t], l[t], c[t], t)
        if s:
            sw_low = s

        # 2. инверсии FVG
        inv_bull = [f for f in bull_fvgs if c[t] < f.bottom]
        inv_bear = [f for f in bear_fvgs if c[t] > f.top]
        sig = None
        if not np.isnan(a):
            tr = int(trend[t])
            if sw_high and not sw_high.used and t - sw_high.bar <= p.sweep_valid_bars \
                    and (tr == -1 or (tr == 0 and p.allow_neutral_trend)):
                cands = [f for f in inv_bull if f.bar >= sw_high.bar - p.fvg_lookback_before_sweep]
                if cands:
                    sig = _build(t, ts[t], "short", c[t], max(cands, key=lambda f: f.bar), sw_high,
                                 float(np.max(h[sw_high.bar:t + 1])), a, lows, p)
                    sw_high.used = True
            if sig is None and sw_low and not sw_low.used and t - sw_low.bar <= p.sweep_valid_bars \
                    and (tr == 1 or (tr == 0 and p.allow_neutral_trend)):
                cands = [f for f in inv_bear if f.bar >= sw_low.bar - p.fvg_lookback_before_sweep]
                if cands:
                    sig = _build(t, ts[t], "long", c[t], max(cands, key=lambda f: f.bar), sw_low,
                                 float(np.min(l[sw_low.bar:t + 1])), a, highs, p)
                    sw_low.used = True
        if sig:
            signals.append(sig)

        # 3. обслуживание FVG
        bull_fvgs = [f for f in bull_fvgs if f not in inv_bull and t - f.bar <= p.fvg_max_age]
        bear_fvgs = [f for f in bear_fvgs if f not in inv_bear and t - f.bar <= p.fvg_max_age]
        min_size = 0.0 if np.isnan(a) else p.fvg_min_size_atr * a
        for f in detect_fvg_at(h, l, t, min_size):
            (bull_fvgs if f.kind == "bull" else bear_fvgs).append(f)

        # 4. новые подтверждённые свинги → пулы ликвидности
        if not np.isnan(ph[t]):
            highs.append(Level(float(ph[t]), t - p.swing_length))
            highs = highs[-p.max_liquidity_levels:]
        if not np.isnan(pl[t]):
            lows.append(Level(float(pl[t]), t - p.swing_length))
            lows = lows[-p.max_liquidity_levels:]
    return signals


def _build(t: int, ts: int, side: str, entry: float, fvg: FVG, sw: Sweep, extreme: float,
           a: float, target_levels: list[Level], p: StrategyParams) -> Signal:
    buf = a * p.sl_buffer_atr if p.sl_buffer_mode == "atr" else entry * p.sl_buffer_pct / 100
    sl = extreme + buf if side == "short" else extreme - buf
    tgt, is_eq = find_target(target_levels, entry, side, p.tp_mode, p.equal_tolerance_atr * a)
    sig = Signal(t, int(ts), side, float(entry), float(sl), float("nan"), 0.0, fvg.top, fvg.bottom,
                 fvg.bar, sw.level, sw.bar, is_eq)
    risk = abs(entry - sl)
    if risk <= 0 or risk / entry * 100 > p.max_sl_pct:
        sig.status = "skip_sl_too_wide"
        return sig
    if tgt is None:
        sig.status = "skip_no_target"
        return sig
    tp = tgt + p.tp_offset_atr * a if side == "short" else tgt - p.tp_offset_atr * a
    sig.tp = float(tp)
    sig.rr = float(abs(tp - entry) / risk) if (tp < entry) == (side == "short") else 0.0
    if sig.rr < p.min_rr:
        sig.status = "skip_rr"
    return sig


def signals_for_symbol(ltf: pd.DataFrame, htf: pd.DataFrame, htf_ms: int, p: StrategyParams) -> list[Signal]:
    from bot.strategy.trend import align_to_ltf, htf_trend
    tr_htf = htf_trend(htf, p.htf_swing_length, p.trend_mode, p.htf_ema_length)
    tr = align_to_ltf(ltf["timestamp"].to_numpy(), htf["timestamp"].to_numpy(), tr_htf, htf_ms)
    return generate_signals(ltf, tr, p)
