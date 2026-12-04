"""Риск-менеджмент: размер позиции по % риска, лимит плеча, max позиций, дневной стоп."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from bot.config import RiskParams

log = logging.getLogger(__name__)


def position_size(equity: float, entry: float, sl: float, rp: RiskParams) -> float:
    """Количество (в базовой валюте). Риск = equity*risk% / |entry-sl|, номинал ≤ equity*max_leverage."""
    dist = abs(entry - sl)
    if equity <= 0 or dist <= 0 or entry <= 0:
        return 0.0
    qty = equity * rp.risk_per_trade_pct / 100 / dist
    max_notional = equity * rp.max_leverage
    if rp.max_position_notional_usdt > 0:
        max_notional = min(max_notional, rp.max_position_notional_usdt)
    return max(0.0, min(qty, max_notional / entry))


class RiskManager:
    """Хранит дневной PnL и решает, можно ли открывать новую сделку."""

    def __init__(self, rp: RiskParams):
        self.rp = rp
        self.day: str | None = None
        self.day_start_equity = 0.0
        self.day_realized = 0.0
        self.halted = False

    @staticmethod
    def _day(ts_ms: int) -> str:
        return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    def on_time(self, ts_ms: int, equity: float) -> None:
        d = self._day(ts_ms)
        if d != self.day:
            self.day, self.day_start_equity, self.day_realized, self.halted = d, equity, 0.0, False

    def on_closed_trade(self, pnl: float) -> None:
        self.day_realized += pnl
        if self.day_start_equity > 0 and \
                -self.day_realized >= self.day_start_equity * self.rp.max_daily_loss_pct / 100 and not self.halted:
            self.halted = True
            log.warning("Достигнут дневной лимит убытка %.2f%% — новые входы остановлены до следующих суток UTC",
                        self.rp.max_daily_loss_pct)

    def can_open(self, open_symbols: list[str], symbol: str) -> tuple[bool, str]:
        if self.halted:
            return False, "daily_loss_limit"
        if len(open_symbols) >= self.rp.max_open_positions:
            return False, "max_open_positions"
        if self.rp.one_position_per_symbol and symbol in open_symbols:
            return False, "position_already_open"
        return True, "ok"
