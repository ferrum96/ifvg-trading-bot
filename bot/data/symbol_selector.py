"""Выбор торговых пар: ручной список из конфига или авто-выбор по 24h-тикерам BingX."""
from __future__ import annotations

import logging

from bot.config import Config

log = logging.getLogger(__name__)


def rank_tickers(tickers: dict, top_n: int, rank_by: str = "volume", min_quote_volume: float = 0,
                 exclude: list[str] | None = None) -> list[str]:
    """Чистая функция ранжирования (тестируется без сети).

    volume — по 24h обороту в USDT; volatility — по (high-low)/last;
    volume_volatility — сумма рангов по обоим критериям.
    """
    exclude = set(exclude or [])
    rows = []
    for sym, t in tickers.items():
        if not sym.endswith("/USDT:USDT") or sym in exclude:
            continue
        qv = t.get("quoteVolume") or 0
        last, hi, lo = t.get("last"), t.get("high"), t.get("low")
        if not last or not hi or not lo or qv < min_quote_volume:
            continue
        rows.append((sym, float(qv), (float(hi) - float(lo)) / float(last)))
    if not rows:
        return []
    if rank_by == "volume":
        rows.sort(key=lambda r: r[1], reverse=True)
    elif rank_by == "volatility":
        rows.sort(key=lambda r: r[2], reverse=True)
    elif rank_by == "volume_volatility":
        by_vol = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: r[1], reverse=True))}
        by_vlt = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: r[2], reverse=True))}
        rows.sort(key=lambda r: by_vol[r[0]] + by_vlt[r[0]])
    else:
        raise ValueError(f"rank_by: недопустимое значение {rank_by!r}")
    return [r[0] for r in rows[:top_n]]


def select_symbols(cfg: Config, exchange=None) -> list[str]:
    auto = cfg.section("symbols").get("auto_select", {}) or {}
    if not auto.get("enabled"):
        return cfg.symbols
    if exchange is None:
        from bot.data.bingx_client import create_exchange
        exchange = create_exchange("public")
    exchange.load_markets()
    tickers = exchange.fetch_tickers(params={"type": "swap"})
    syms = rank_tickers(tickers, int(auto.get("top_n", 5)), auto.get("rank_by", "volume"),
                        float(auto.get("min_quote_volume", 0)), auto.get("exclude"))
    if not syms:
        log.warning("Авто-выбор не дал результатов — используется ручной список")
        return cfg.symbols
    log.info("Авто-выбор пар (%s): %s", auto.get("rank_by", "volume"), syms)
    return syms
