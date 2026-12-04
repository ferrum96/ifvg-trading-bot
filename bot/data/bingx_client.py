"""Доступ к BingX через ccxt: создание клиента, загрузка OHLCV с пагинацией и кэшем.

Особенности BingX (проверено на публичном API):
* мелкие ТФ доступны только на ограниченную глубину (≈1–3 месяца для 5m/15m),
  поэтому история грузится «назад» от текущего момента через endTime, пока биржа отдаёт данные;
* при частых запросах биржа возвращает код 100410 («повторите позже») — делаем паузу и повтор.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import ccxt
import pandas as pd

from bot.config import PROJECT_ROOT, load_secrets

log = logging.getLogger(__name__)

TF_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
         "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
         "12h": 43_200_000, "1d": 86_400_000}

OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def tf_to_ms(tf: str) -> int:
    if tf not in TF_MS:
        raise ValueError(f"Неподдерживаемый таймфрейм: {tf}")
    return TF_MS[tf]


def create_exchange(mode: str = "public", timeout_ms: int = 20000) -> ccxt.bingx:
    """mode: public (без ключей) | demo (VST, демо-средства) | live (реальный счёт)."""
    opts = {"enableRateLimit": True, "timeout": timeout_ms, "options": {"defaultType": "swap"}}
    if mode in ("demo", "live"):
        key, secret = load_secrets(demo=(mode == "demo"))
        if not key or not secret:
            raise RuntimeError("Для режима demo/live задайте BINGX_API_KEY / BINGX_API_SECRET в .env "
                               "(значения не логируются).")
        opts.update({"apiKey": key, "secret": secret})
    ex = ccxt.bingx(opts)
    if mode == "demo":
        ex.set_sandbox_mode(True)  # VST-эндпоинты open-api-vst.bingx.com
    return ex


def _call_with_retry(fn, *args, retries: int = 5, **kwargs):
    delay = 1.0
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except (ccxt.NetworkError, ccxt.OperationFailed, ccxt.RateLimitExceeded, ccxt.ExchangeNotAvailable) as e:
            if attempt == retries - 1:
                raise
            log.warning("Ошибка запроса к BingX (%s), повтор через %.1f c", type(e).__name__, delay)
            time.sleep(delay)
            delay = min(delay * 2, 20)


def to_frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=OHLCV_COLS)
    if df.empty:
        return df
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def drop_unclosed(df: pd.DataFrame, tf: str, now_ms: int | None = None) -> pd.DataFrame:
    """Оставляет только ЗАКРЫТЫЕ свечи (open_time + tf <= now)."""
    if df.empty:
        return df
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    return df[df["timestamp"] + tf_to_ms(tf) <= now_ms].reset_index(drop=True)


def fetch_ohlcv_history(ex: ccxt.bingx, symbol: str, tf: str, since_ms: int,
                        until_ms: int | None = None, limit: int = 1000) -> pd.DataFrame:
    """Грузит OHLCV в диапазоне [since_ms, until_ms] пагинацией назад по endTime."""
    step = tf_to_ms(tf)
    until_ms = until_ms or ex.milliseconds()
    end = until_ms
    rows: list[list] = []
    while end > since_ms:
        chunk = _call_with_retry(ex.fetch_ohlcv, symbol, tf, None, limit, {"endTime": end})
        if not chunk:
            break
        rows.extend(chunk)
        first = chunk[0][0]
        if first >= end:  # защита от зацикливания
            break
        end = first - 1
        if len(chunk) < 10:
            break
    df = to_frame(rows)
    if df.empty:
        return df
    df = df[(df["timestamp"] >= since_ms) & (df["timestamp"] <= until_ms)].reset_index(drop=True)
    if not df.empty and df["timestamp"].iloc[0] > since_ms + step:
        log.info("%s %s: биржа отдала историю только с %s (запрошено с %s)", symbol, tf,
                 pd.to_datetime(df["timestamp"].iloc[0], unit="ms"), pd.to_datetime(since_ms, unit="ms"))
    return df


def load_ohlcv_cached(ex: ccxt.bingx, symbol: str, tf: str, days: int,
                      cache_dir: str | Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """История за `days` дней с CSV-кэшем (data/cache). Возвращает только закрытые свечи."""
    cache_dir = Path(cache_dir or PROJECT_ROOT / "data" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    now = ex.milliseconds()
    since = now - days * 86_400_000
    fname = cache_dir / f"{symbol.replace('/', '_').replace(':', '_')}_{tf}.csv"
    cached = pd.DataFrame(columns=OHLCV_COLS)
    if fname.exists() and not refresh:
        cached = pd.read_csv(fname)
    if not cached.empty and cached["timestamp"].iloc[0] <= since + tf_to_ms(tf) * 2:
        last = int(cached["timestamp"].iloc[-1])
        fresh = fetch_ohlcv_history(ex, symbol, tf, last, now)
        df = to_frame(pd.concat([cached, fresh]).values.tolist()) if not fresh.empty else cached
    else:
        df = fetch_ohlcv_history(ex, symbol, tf, since, now)
    df = drop_unclosed(df, tf, now)
    if not df.empty:
        df.to_csv(fname, index=False)
    return df[df["timestamp"] >= since].reset_index(drop=True)


def fetch_recent_closed(ex: ccxt.bingx, symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Последние `bars` закрытых свечей (для paper/live)."""
    since = ex.milliseconds() - (bars + 2) * tf_to_ms(tf)
    df = fetch_ohlcv_history(ex, symbol, tf, since)
    return drop_unclosed(df, tf, ex.milliseconds()).tail(bars).reset_index(drop=True)
