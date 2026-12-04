"""Исполнение: PaperBroker (симуляция) и BingXBroker (demo/VST или live через ccxt).

Каждый ордер ОБЯЗАТЕЛЬНО отправляется вместе со стоп-лоссом (и тейк-профитом).
BingXBroker в режиме live создаётся только если config.mode.live_trading=true И передан флаг --live.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class PaperBroker:
    def __init__(self, equity: float, state_file: str | Path):
        self.state_file = Path(state_file)
        self.state = {"equity": equity, "positions": {}, "closed": []}
        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))

    def _save(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def equity(self) -> float:
        return float(self.state["equity"])

    def open_symbols(self) -> list[str]:
        return list(self.state["positions"])

    def open_position(self, symbol, side, qty, entry, sl, tp, fee_pct=0.05):
        self.state["positions"][symbol] = dict(side=side, qty=qty, entry=entry, sl=sl, tp=tp)
        self.state["equity"] -= entry * qty * fee_pct / 100
        log.info("[PAPER] открыт %s %s qty=%.6f entry=%.6f SL=%.6f TP=%.6f", side, symbol, qty, entry, sl, tp)
        self._save()

    def update(self, symbol, high, low, fee_pct=0.05) -> float | None:
        """Проверка SL/TP по закрытой свече. Возвращает PnL закрытой сделки или None."""
        p = self.state["positions"].get(symbol)
        if not p:
            return None
        long = p["side"] == "long"
        hit_sl = low <= p["sl"] if long else high >= p["sl"]
        hit_tp = high >= p["tp"] if long else low <= p["tp"]
        if not (hit_sl or hit_tp):
            return None
        px = p["sl"] if hit_sl else p["tp"]
        pnl = ((px - p["entry"]) if long else (p["entry"] - px)) * p["qty"] - px * p["qty"] * fee_pct / 100
        self.state["equity"] += pnl
        self.state["closed"].append({**p, "symbol": symbol, "exit": px, "pnl": pnl, "reason": "sl" if hit_sl else "tp"})
        del self.state["positions"][symbol]
        log.info("[PAPER] закрыт %s по %s, PnL=%.2f, equity=%.2f", symbol, "SL" if hit_sl else "TP", pnl, self.equity())
        self._save()
        return pnl


class BingXBroker:
    def __init__(self, exchange, margin_mode: str, max_leverage: float):
        self.ex = exchange
        self.margin_mode = margin_mode
        self.max_leverage = max_leverage
        self.ex.load_markets()

    def equity(self) -> float:
        bal = self.ex.fetch_balance({"type": "swap"})
        usdt = bal.get("USDT", {}) or bal.get("VST", {})
        return float(usdt.get("total") or 0)

    def open_symbols(self) -> list[str]:
        return [p["symbol"] for p in self.ex.fetch_positions() if float(p.get("contracts") or 0) != 0]

    def open_position(self, symbol, side, qty, entry, sl, tp):
        lev = int(max(1, min(self.max_leverage, 125)))
        try:
            self.ex.set_margin_mode(self.margin_mode, symbol)
        except Exception as e:  # режим уже установлен / открыты позиции
            log.debug("set_margin_mode: %s", type(e).__name__)
        try:
            self.ex.set_leverage(lev, symbol, {"side": "BOTH"})
        except Exception as e:
            log.warning("set_leverage не удался (%s) — ордер НЕ отправляется", type(e).__name__)
            return None
        amount = float(self.ex.amount_to_precision(symbol, qty))
        if amount <= 0:
            log.warning("%s: объём после округления = 0, пропуск", symbol)
            return None
        params = {
            "stopLoss": {"triggerPrice": float(self.ex.price_to_precision(symbol, sl)), "type": "market"},
            "takeProfit": {"triggerPrice": float(self.ex.price_to_precision(symbol, tp)), "type": "market"},
        }
        order = self.ex.create_order(symbol, "market", "buy" if side == "long" else "sell", amount, None, params)
        log.info("Ордер отправлен: %s %s amount=%s SL=%s TP=%s id=%s", side, symbol, amount, sl, tp, order.get("id"))
        return order
