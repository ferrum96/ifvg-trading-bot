"""Портфельный бэктестер на pandas/numpy.

Допущения исполнения:
* вход по close сигнального (закрытого) бара ± проскальзывание; комиссия taker с каждой стороны;
* SL/TP проверяются начиная со следующего бара по high/low; если оба задеты одной свечой — SL
  (консервативно, настраивается same_bar_sl_tp);
* SL исполняется с проскальзыванием, TP — лимитом без проскальзывания (но с taker-комиссией,
  консервативно);
* общий equity для всех пар, лимиты max_open_positions и max_daily_loss_pct (RiskManager).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.config import RiskParams
from bot.risk.risk_manager import RiskManager, position_size
from bot.strategy.ifvg_strategy import Signal


@dataclass
class Trade:
    symbol: str
    side: str
    entry_ts: int
    entry: float
    sl: float
    tp: float
    qty: float
    risk_usd: float
    exit_ts: int = 0
    exit: float = 0.0
    reason: str = ""
    pnl: float = 0.0
    r_multiple: float = 0.0
    fees: float = 0.0


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series
    skipped: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


def run_backtest(data: dict[str, pd.DataFrame], signals: dict[str, list[Signal]], rp: RiskParams,
                 initial_equity: float = 10_000, fee_pct: float = 0.05, slip_pct: float = 0.02,
                 same_bar: str = "sl") -> BacktestResult:
    fee, slip = fee_pct / 100, slip_pct / 100
    rm = RiskManager(rp)
    equity = initial_equity
    open_pos: dict[str, Trade] = {}
    trades: list[Trade] = []
    skipped: dict[str, int] = {}
    sig_map = {(s, sg.timestamp): sg for s, lst in signals.items() for sg in lst}
    for s, lst in signals.items():
        for sg in lst:
            if sg.status != "ok":
                skipped[sg.status] = skipped.get(sg.status, 0) + 1

    events = pd.concat([d[["timestamp", "high", "low", "close"]].assign(symbol=s) for s, d in data.items()])
    events = events.sort_values(["timestamp", "symbol"], kind="stable")
    eq_ts, eq_val = [], []
    last_close: dict[str, float] = {}

    def close(tr: Trade, ts: int, px: float, reason: str):
        nonlocal equity
        gross = (px - tr.entry) * tr.qty if tr.side == "long" else (tr.entry - px) * tr.qty
        f_exit = px * tr.qty * fee
        tr.exit_ts, tr.exit, tr.reason = ts, px, reason
        tr.fees += f_exit
        tr.pnl = gross - tr.fees
        tr.r_multiple = tr.pnl / tr.risk_usd if tr.risk_usd > 0 else 0.0
        equity += gross - f_exit
        rm.on_closed_trade(tr.pnl)
        trades.append(tr)

    for ts, sym, hi, lo, cl in events[["timestamp", "symbol", "high", "low", "close"]].itertuples(index=False):
        rm.on_time(int(ts), equity)
        tr = open_pos.get(sym)
        if tr is not None and ts > tr.entry_ts:
            if tr.side == "long":
                hit_sl, hit_tp = lo <= tr.sl, hi >= tr.tp
            else:
                hit_sl, hit_tp = hi >= tr.sl, lo <= tr.tp
            if hit_sl and (not hit_tp or same_bar == "sl"):
                px = tr.sl * (1 - slip) if tr.side == "long" else tr.sl * (1 + slip)
                close(tr, int(ts), px, "sl")
                del open_pos[sym]
            elif hit_tp:
                close(tr, int(ts), tr.tp, "tp")
                del open_pos[sym]
        sg = sig_map.get((sym, ts))
        if sg is not None and sg.status == "ok":
            ok, why = rm.can_open(list(open_pos), sym)
            if not ok:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                entry = sg.entry * (1 + slip) if sg.side == "long" else sg.entry * (1 - slip)
                # RR пересчитывается с учётом проскальзывания — честнее для фильтра
                qty = position_size(equity, entry, sg.sl, rp)
                if qty > 0:
                    t = Trade(sym, sg.side, int(ts), entry, sg.sl, sg.tp, qty, abs(entry - sg.sl) * qty)
                    t.fees = entry * qty * fee
                    equity -= t.fees
                    open_pos[sym] = t
        eq_ts.append(int(ts))
        last_close[sym] = cl
        eq_val.append(equity + sum((last_close.get(s, p.entry) - p.entry) * p.qty * (1 if p.side == "long" else -1)
                                   for s, p in open_pos.items()))
    # незакрытые позиции закрываем по последней цене
    for sym, tr in list(open_pos.items()):
        last = data[sym].iloc[-1]
        close(tr, int(last["timestamp"]), float(last["close"]), "end")
    eq = pd.Series(eq_val, index=pd.to_datetime(eq_ts, unit="ms", utc=True)).groupby(level=0).last()
    if len(eq):
        eq.iloc[-1] = equity
    res = BacktestResult(trades, eq, skipped)
    res.metrics = compute_metrics(res, initial_equity)
    return res


def compute_metrics(res: BacktestResult, initial_equity: float) -> dict:
    tr = res.trades
    pnl = np.array([t.pnl for t in tr]) if tr else np.array([])
    rs = np.array([t.r_multiple for t in tr]) if tr else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    eq = res.equity
    final = float(eq.iloc[-1]) if len(eq) else initial_equity
    dd = 0.0
    sharpe = float("nan")
    if len(eq):
        dd = float(((eq - eq.cummax()) / eq.cummax()).min() * 100)
        daily = eq.resample("1D").last().ffill().pct_change().dropna()
        if len(daily) > 1 and daily.std() > 0:
            sharpe = float(daily.mean() / daily.std() * math.sqrt(365))
    return {
        "trades": int(len(tr)),
        "winrate_pct": float(len(wins) / len(tr) * 100) if tr else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("inf") if len(wins) else 0.0,
        "net_profit": float(final - initial_equity),
        "return_pct": float((final / initial_equity - 1) * 100),
        "max_drawdown_pct": dd,
        "sharpe_daily_ann": sharpe,
        "avg_r": float(rs.mean()) if len(rs) else 0.0,
        "total_r": float(rs.sum()) if len(rs) else 0.0,
        "best_r": float(rs.max()) if len(rs) else 0.0,
        "worst_r": float(rs.min()) if len(rs) else 0.0,
        "fees_paid": float(sum(t.fees for t in tr)),
        "long_trades": int(sum(t.side == "long" for t in tr)),
        "short_trades": int(sum(t.side == "short" for t in tr)),
        "final_equity": final,
    }


def save_report(res: BacktestResult, out_dir, title: str = "IFVG backtest") -> dict:
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([t.__dict__ for t in res.trades]).to_csv(out / "trades.csv", index=False)
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump({"metrics": res.metrics, "skipped": res.skipped}, fh, ensure_ascii=False, indent=2, default=str)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    if len(res.equity):
        res.equity.plot(ax=ax[0], color="tab:blue")
        ((res.equity - res.equity.cummax()) / res.equity.cummax() * 100).plot(ax=ax[1], color="tab:red")
    m = res.metrics
    ax[0].set_title(f"{title} | trades={m['trades']} WR={m['winrate_pct']:.1f}% PF={m['profit_factor']:.2f} "
                    f"ret={m['return_pct']:.2f}% maxDD={m['max_drawdown_pct']:.2f}%")
    ax[0].set_ylabel("Equity, USDT")
    ax[1].set_ylabel("DD, %")
    ax[0].grid(alpha=.3)
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png", dpi=110)
    plt.close(fig)
    return {"trades": out / "trades.csv", "metrics": out / "metrics.json", "chart": out / "equity_curve.png"}
