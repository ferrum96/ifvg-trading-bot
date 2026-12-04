"""Unit-тесты детекторов на синтетических данных."""
import numpy as np
import pandas as pd
import pytest

from bot.backtest.engine import run_backtest
from bot.config import RiskParams, StrategyParams
from bot.data.bingx_client import drop_unclosed
from bot.data.symbol_selector import rank_tickers
from bot.risk.risk_manager import RiskManager, position_size
from bot.strategy.fvg import detect_fvg_at, is_inverted
from bot.strategy.ifvg_strategy import Signal, generate_signals
from bot.strategy.liquidity import Level, find_target, process_sweeps
from bot.strategy.swings import pivots_confirmed
from bot.strategy.trend import align_to_ltf, structure_trend


def frame(bars):
    """bars: список (open, high, low, close)."""
    a = np.array(bars, float)
    return pd.DataFrame({"timestamp": np.arange(len(a)) * 900_000, "open": a[:, 0], "high": a[:, 1],
                         "low": a[:, 2], "close": a[:, 3], "volume": 1.0})


# ---------- свинги ----------
def test_pivot_confirmed_only_after_n_bars():
    high = np.array([1, 2, 3, 10, 3, 2, 1, 2], float)
    low = high - 0.5
    ph, pl = pivots_confirmed(high, low, 3)
    assert np.isnan(ph[:6]).all()          # до подтверждения неизвестен
    assert ph[6] == 10                     # подтверждён на баре 3+3
    assert np.isnan(ph[7])


def test_pivot_low_and_ties_on_right_rejected():
    low = np.array([5, 4, 3, 1, 3, 4, 5], float)
    ph, pl = pivots_confirmed(low + 1, low, 3)
    assert pl[6] == 1
    high = np.array([1, 2, 3, 5, 5, 2, 1], float)   # равный хай справа → не свинг
    ph, _ = pivots_confirmed(high, high - 1, 3)
    assert np.isnan(ph).all()


# ---------- FVG ----------
def test_bullish_and_bearish_fvg():
    h = np.array([10, 12, 15.0]); l = np.array([9, 10, 11.0])
    f = detect_fvg_at(h, l, 2)
    assert len(f) == 1 and f[0].kind == "bull" and f[0].bottom == 10 and f[0].top == 11
    h = np.array([10, 9, 7.0]); l = np.array([9, 7, 6.0])
    f = detect_fvg_at(h, l, 2)
    assert f[0].kind == "bear" and f[0].top == 9 and f[0].bottom == 7


def test_fvg_min_size_filter_and_inversion_by_close():
    h = np.array([10, 12, 15.0]); l = np.array([9, 10, 10.2])
    assert detect_fvg_at(h, l, 2, min_size=0.5) == []
    f = detect_fvg_at(h, l, 2)[0]
    assert not is_inverted(f, 10.0)        # закрытие на границе — не инверсия
    assert is_inverted(f, 9.99)


# ---------- ликвидность ----------
def test_sweep_requires_close_back():
    lv = [Level(100, 0), Level(105, 1)]
    rem, s = process_sweeps(lv, "high", 101, 98, 99.5, 5)
    assert s and s.level == 100 and s.extreme == 101 and [x.price for x in rem] == [105]
    rem, s = process_sweeps([Level(100, 0)], "high", 101, 98, 100.5, 5)   # пробой телом
    assert s is None and rem == []
    rem, s = process_sweeps([Level(50, 0)], "low", 60, 49, 51, 3)
    assert s and s.side == "low"


def test_find_target_nearest_and_equal():
    lv = [Level(90, 0), Level(95, 1), Level(80, 2), Level(80.05, 3)]
    assert find_target(lv, 100, "short")[0] == 95
    p, eq = find_target(lv, 100, "short", "equal_first", eq_tol=0.1)
    assert p == 80.05 and eq
    assert find_target(lv, 70, "short")[0] is None
    assert find_target([Level(110, 0)], 100, "long")[0] == 110


# ---------- тренд ----------
def test_structure_trend_up_down():
    up = np.array([1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8], float)
    assert structure_trend(up + 0.5, up - 0.5, 1)[-1] == 1
    dn = up[::-1].copy()
    assert structure_trend(dn + 0.5, dn - 0.5, 1)[-1] == -1


def test_htf_alignment_no_lookahead():
    htf_ts = np.array([0, 4, 8]) * 3_600_000
    vals = np.array([1, -1, 1])
    ltf_ts = np.array([0, 3.75, 4, 7.75, 8]) * 3_600_000
    # HTF-бар 0 закрывается в 4h → доступен только LTF-барам с open >= 4h
    assert list(align_to_ltf(ltf_ts.astype("int64"), htf_ts, vals, 4 * 3_600_000)) == [0, 0, 1, 1, -1]


# ---------- полный сценарий IFVG ----------
def short_scenario():
    """Даунтренд: свинг-лоу (цель), откат вверх с бычьим FVG, sweep свинг-хая, закрытие ниже FVG."""
    bars = [(100, 101, 99, 100)] * 15                 # разгон ATR
    bars += [(100, 100.5, 95, 95.5), (95.5, 96, 90, 90.5), (90.5, 92, 90.2, 91.8),
             (91.8, 93, 91.5, 92.5), (92.5, 93, 92, 92.6), (92.6, 93, 92.2, 92.8)]  # свинг-лоу 90 (бар 16)
    bars += [(92.8, 94, 92.6, 93.8), (93.8, 97, 93.6, 96.8), (96.8, 99, 96.5, 98.5),   # бычий FVG: low22>high20
             (98.5, 98.8, 97.5, 97.8), (97.8, 98, 97, 97.3), (97.3, 97.6, 96.8, 97.0)]  # свинг-хай 99 (бар 22)
    bars += [(97.0, 97.5, 96.9, 97.2)] * 2
    bars += [(97.2, 99.4, 97.1, 98.0)]                # sweep 99: high>99, close<99
    bars += [(98.0, 98.2, 93.0, 93.4)]                # close < bottom FVG(94) → шорт
    bars += [(93.4, 93.6, 89.5, 89.8)]                # TP 90 достигнут
    return frame(bars)


def params(**kw):
    base = dict(swing_length=3, atr_length=5, max_sl_pct=20.0, fvg_min_size_atr=0.0, min_rr=0.5, sl_buffer_atr=0.1)
    base.update(kw)
    return StrategyParams(**base)


def test_ifvg_short_signal_full_chain():
    df = short_scenario()
    sigs = generate_signals(df, np.full(len(df), -1), params())
    assert len(sigs) == 1
    s = sigs[0]
    assert s.side == "short" and s.bar == len(df) - 2 and s.status == "ok"
    assert s.fvg_bottom == 97 and s.fvg_bar == 24 and s.sweep_level == 99  # самый свежий инвертированный бычий FVG
    assert s.sl > 99.4 and s.tp == 90 and s.rr == pytest.approx((93.4 - 90) / (s.sl - 93.4))


def test_ifvg_filtered_by_trend_and_rr():
    df = short_scenario()
    assert generate_signals(df, np.full(len(df), 1), params()) == []      # тренд вверх → шортов нет
    s = generate_signals(df, np.full(len(df), -1), params(min_rr=5.0))[0]
    assert s.status == "skip_rr"


def test_ifvg_long_mirror():
    df = short_scenario()
    m = 200.0
    mir = df.copy()
    mir["open"], mir["close"] = m - df["open"], m - df["close"]
    mir["high"], mir["low"] = m - df["low"], m - df["high"]
    s = generate_signals(mir, np.full(len(df), 1), params())
    assert len(s) == 1 and s[0].side == "long" and s[0].tp == pytest.approx(110) and s[0].sl < m - 99.4


# ---------- риск и бэктест ----------
def test_position_size_risk_and_leverage_cap():
    rp = RiskParams(risk_per_trade_pct=1, max_leverage=2)
    assert position_size(10_000, 100, 99, rp) == pytest.approx(100)        # 100 USDT риска / 1
    assert position_size(10_000, 100, 99.9, rp) == pytest.approx(200)      # кап плеча: 20000/100


def test_risk_manager_daily_stop_and_limits():
    rm = RiskManager(RiskParams(max_daily_loss_pct=2, max_open_positions=1))
    rm.on_time(0, 10_000)
    assert rm.can_open([], "A")[0]
    assert rm.can_open(["B"], "A") == (False, "max_open_positions")
    rm.on_closed_trade(-250)
    assert rm.can_open([], "A") == (False, "daily_loss_limit")
    rm.on_time(86_400_000, 9_750)
    assert rm.can_open([], "A")[0]


def test_backtest_tp_trade_with_fees():
    df = short_scenario()
    sigs = generate_signals(df, np.full(len(df), -1), params())
    res = run_backtest({"X": df}, {"X": sigs}, RiskParams(risk_per_trade_pct=1, max_leverage=20),
                       10_000, fee_pct=0.05, slip_pct=0.0)
    assert res.metrics["trades"] == 1 and res.trades[0].reason == "tp"
    t = res.trades[0]
    assert t.pnl == pytest.approx((t.entry - 90) * t.qty - t.fees) and t.fees > 0


def test_drop_unclosed_and_rank():
    df = frame([(1, 2, 0, 1)] * 3)
    assert len(drop_unclosed(df, "15m", now_ms=2 * 900_000 + 100)) == 2
    tk = {"A/USDT:USDT": {"quoteVolume": 5e8, "last": 1, "high": 1.1, "low": 0.9},
          "B/USDT:USDT": {"quoteVolume": 9e8, "last": 1, "high": 1.01, "low": 0.99},
          "C/USDC:USDC": {"quoteVolume": 1e9, "last": 1, "high": 2, "low": 0.5}}
    assert rank_tickers(tk, 2) == ["B/USDT:USDT", "A/USDT:USDT"]
    assert rank_tickers(tk, 1, "volatility") == ["A/USDT:USDT"]


def test_signal_dataclass_roundtrip():
    s = Signal(1, 0, "long", 1, 0.9, 1.3, 3, 1, 0.95, 0, 0.9, 0, False)
    assert s.to_dict()["side"] == "long"
