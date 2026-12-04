"""CLI бота.

  python main.py backtest [--days 90] [--refresh]
  python main.py run --mode paper|demo|live [--live] [--once]
  python main.py scan            # показать пары авто-выбора
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from bot.config import PROJECT_ROOT, load_config
from bot.logging_setup import setup_logging


def cmd_backtest(cfg, args, log):
    from bot.backtest.engine import run_backtest, save_report
    from bot.data.bingx_client import create_exchange, load_ohlcv_cached, tf_to_ms
    from bot.data.symbol_selector import select_symbols
    from bot.strategy.ifvg_strategy import signals_for_symbol

    bt = cfg.section("backtest")
    days = args.days or bt.get("days", 90)
    ex = create_exchange("public")
    ex.load_markets()
    symbols = select_symbols(cfg, ex)
    data, sigs = {}, {}
    htf_days = days + 60  # запас истории для свингов/EMA старшего ТФ
    for s in symbols:
        ltf = load_ohlcv_cached(ex, s, cfg.ltf, days, refresh=args.refresh)
        htf = load_ohlcv_cached(ex, s, cfg.htf, htf_days, refresh=args.refresh)
        if ltf.empty or htf.empty:
            log.warning("%s: нет данных, пропуск", s)
            continue
        data[s] = ltf
        sigs[s] = signals_for_symbol(ltf, htf, tf_to_ms(cfg.htf), cfg.strategy)
        st = {}
        for g in sigs[s]:
            st[g.status] = st.get(g.status, 0) + 1
        log.info("%s: %d свечей %s (%s → %s), сигналы: %s", s, len(ltf), cfg.ltf,
                 datetime.fromtimestamp(ltf.timestamp.iloc[0] / 1000, timezone.utc).date(),
                 datetime.fromtimestamp(ltf.timestamp.iloc[-1] / 1000, timezone.utc).date(), st)
    res = run_backtest(data, sigs, cfg.risk, bt.get("initial_equity", 10000), bt.get("taker_fee_pct", 0.05),
                       bt.get("slippage_pct", 0.02), bt.get("same_bar_sl_tp", "sl"))
    out = PROJECT_ROOT / bt.get("output_dir", "reports") / f"bt_{cfg.ltf}_{cfg.htf}_{days}d"
    files = save_report(res, out, f"IFVG {cfg.ltf}/{cfg.htf} {list(data)}")
    print(json.dumps({"metrics": res.metrics, "skipped": res.skipped}, ensure_ascii=False, indent=2, default=str))
    print("Отчёт:", {k: str(v) for k, v in files.items()})


def main():
    ap = argparse.ArgumentParser(description="BingX IFVG bot")
    ap.add_argument("command", choices=["backtest", "run", "scan"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", choices=["paper", "demo", "live"], default=None)
    ap.add_argument("--live", action="store_true", help="подтверждение реальной торговли (нужно и live_trading: true)")
    ap.add_argument("--once", action="store_true", help="один цикл и выход")
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--refresh", action="store_true", help="перекачать историю, игнорируя кэш")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lg = cfg.section("logging")
    log = setup_logging(lg.get("level", "INFO"), PROJECT_ROOT / lg.get("dir", "logs"))
    if args.command == "backtest":
        cmd_backtest(cfg, args, log)
    elif args.command == "scan":
        from bot.data.symbol_selector import rank_tickers
        from bot.data.bingx_client import create_exchange
        ex = create_exchange("public")
        ex.load_markets()
        a = cfg.section("symbols").get("auto_select", {})
        print(rank_tickers(ex.fetch_tickers(params={"type": "swap"}), a.get("top_n", 5), a.get("rank_by", "volume"),
                           a.get("min_quote_volume", 0), a.get("exclude")))
    else:
        from bot.live.runner import Runner
        mode = args.mode or cfg.section("mode").get("default", "paper")
        if mode == "backtest":
            mode = "paper"
        Runner(cfg, mode, args.live).run_forever(once=args.once)


if __name__ == "__main__":
    main()
