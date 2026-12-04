"""Цикл paper/demo/live: работа ТОЛЬКО по закрытым свечам, без дублей сигналов."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from bot.config import Config
from bot.data.bingx_client import create_exchange, fetch_recent_closed, tf_to_ms
from bot.data.symbol_selector import select_symbols
from bot.execution.brokers import BingXBroker, PaperBroker
from bot.risk.risk_manager import RiskManager, position_size
from bot.strategy.ifvg_strategy import signals_for_symbol

log = logging.getLogger(__name__)


class Runner:
    def __init__(self, cfg: Config, mode: str, live_flag: bool = False):
        if mode == "live" and not (cfg.live_trading and live_flag):
            raise SystemExit("LIVE заблокирован: нужны mode.live_trading: true в config.yaml И флаг --live.")
        self.cfg, self.mode = cfg, mode
        lv = cfg.section("live")
        self.public = create_exchange("public")
        self.symbols = select_symbols(cfg, self.public)
        if mode == "paper":
            self.broker = PaperBroker(cfg.section("paper").get("initial_equity", 10000),
                                      cfg.section("paper").get("state_file", "data/paper_state.json"))
            self.state_file = Path(cfg.section("paper").get("state_file", "data/paper_state.json") + ".signals")
        else:
            self.broker = BingXBroker(create_exchange(mode), cfg.section("exchange").get("margin_mode", "isolated"),
                                      cfg.risk.max_leverage)
            self.state_file = Path(lv.get("state_file", "data/live_state.json"))
        self.processed = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.rm = RiskManager(cfg.risk)
        self.ltf_ms = tf_to_ms(cfg.ltf)
        log.info("Старт режима %s, пары: %s, LTF=%s HTF=%s", mode.upper(), self.symbols, cfg.ltf, cfg.htf)

    def step(self) -> None:
        lv = self.cfg.section("live")
        now = self.public.milliseconds()
        self.rm.on_time(now, self.broker.equity())
        for sym in self.symbols:
            try:
                ltf = fetch_recent_closed(self.public, sym, self.cfg.ltf, lv.get("history_bars_ltf", 600))
                htf = fetch_recent_closed(self.public, sym, self.cfg.htf, lv.get("history_bars_htf", 300))
            except Exception as e:
                log.error("%s: ошибка загрузки данных: %s", sym, type(e).__name__)
                continue
            if len(ltf) < 100:
                continue
            last = ltf.iloc[-1]
            if isinstance(self.broker, PaperBroker):
                pnl = self.broker.update(sym, float(last["high"]), float(last["low"]))
                if pnl is not None:
                    self.rm.on_closed_trade(pnl)
            sigs = signals_for_symbol(ltf, htf, tf_to_ms(self.cfg.htf), self.cfg.strategy)
            if not sigs or sigs[-1].bar != len(ltf) - 1:
                continue
            sg = sigs[-1]
            key = f"{sym}|{sg.timestamp}"
            if self.processed.get(sym) == sg.timestamp:
                continue  # дубль: этот закрытый бар уже обработан
            self.processed[sym] = sg.timestamp
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(self.processed))
            if sg.status != "ok":
                log.info("%s: сигнал %s пропущен (%s, RR=%.2f)", key, sg.side, sg.status, sg.rr)
                continue
            ok, why = self.rm.can_open(self.broker.open_symbols(), sym)
            if not ok:
                log.info("%s: сигнал отклонён риск-менеджером: %s", key, why)
                continue
            qty = position_size(self.broker.equity(), sg.entry, sg.sl, self.cfg.risk)
            log.info("%s: СИГНАЛ %s entry=%.6f SL=%.6f TP=%.6f RR=%.2f qty=%.6f", key, sg.side, sg.entry, sg.sl,
                     sg.tp, sg.rr, qty)
            if qty > 0:
                self.broker.open_position(sym, sg.side, qty, sg.entry, sg.sl, sg.tp)

    def run_forever(self, once: bool = False) -> None:
        lv = self.cfg.section("live")
        last_bar = None
        while True:
            now = self.public.milliseconds()
            bar_open = now - now % self.ltf_ms
            if bar_open != last_bar and now - bar_open >= lv.get("candle_close_delay_sec", 5) * 1000:
                last_bar = bar_open
                self.step()
                if once:
                    return
            time.sleep(lv.get("poll_seconds", 10))
