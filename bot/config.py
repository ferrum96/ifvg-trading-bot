"""Загрузка конфигурации (YAML) и секретов (только из окружения / .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class StrategyParams:
    swing_length: int = 5
    htf_swing_length: int = 3
    trend_mode: str = "structure_ema"  # structure | ema | structure_ema
    htf_ema_length: int = 50
    allow_neutral_trend: bool = False
    sweep_valid_bars: int = 20
    max_liquidity_levels: int = 50
    fvg_min_size_atr: float = 0.10
    fvg_lookback_before_sweep: int = 30
    fvg_max_age: int = 60
    atr_length: int = 14
    sl_buffer_mode: str = "atr"  # atr | percent
    sl_buffer_atr: float = 0.10
    sl_buffer_pct: float = 0.05
    max_sl_pct: float = 3.0
    tp_mode: str = "nearest"  # nearest | equal_first
    equal_tolerance_atr: float = 0.10
    tp_offset_atr: float = 0.0
    min_rr: float = 1.8

    def validate(self) -> None:
        if self.trend_mode not in ("structure", "ema", "structure_ema"):
            raise ValueError(f"trend_mode: недопустимое значение {self.trend_mode!r}")
        if self.sl_buffer_mode not in ("atr", "percent"):
            raise ValueError(f"sl_buffer_mode: недопустимое значение {self.sl_buffer_mode!r}")
        if self.tp_mode not in ("nearest", "equal_first"):
            raise ValueError(f"tp_mode: недопустимое значение {self.tp_mode!r}")
        if self.swing_length < 1 or self.htf_swing_length < 1:
            raise ValueError("swing_length должен быть >= 1")
        if self.min_rr <= 0:
            raise ValueError("min_rr должен быть > 0")


@dataclass
class RiskParams:
    risk_per_trade_pct: float = 0.5
    max_leverage: float = 5
    max_open_positions: int = 3
    max_daily_loss_pct: float = 3.0
    max_position_notional_usdt: float = 0
    one_position_per_symbol: bool = True

    def validate(self) -> None:
        if not 0 < self.risk_per_trade_pct <= 5:
            raise ValueError("risk_per_trade_pct должен быть в (0, 5] % — защита от опечаток")
        if not 1 <= self.max_leverage <= 50:
            raise ValueError("max_leverage должен быть в [1, 50]")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions должен быть >= 1")
        if not 0 < self.max_daily_loss_pct <= 50:
            raise ValueError("max_daily_loss_pct должен быть в (0, 50]")


def _build(cls, data: dict | None):
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Неизвестные ключи в секции {cls.__name__}: {sorted(unknown)}")
    obj = cls(**data)
    obj.validate()
    return obj


@dataclass
class Config:
    raw: dict
    strategy: StrategyParams
    risk: RiskParams
    path: Path = field(default=PROJECT_ROOT / "config" / "config.yaml")

    def section(self, name: str) -> dict:
        return self.raw.get(name, {}) or {}

    @property
    def ltf(self) -> str:
        return self.section("timeframes").get("ltf", "15m")

    @property
    def htf(self) -> str:
        return self.section("timeframes").get("htf", "4h")

    @property
    def live_trading(self) -> bool:
        return bool(self.section("mode").get("live_trading", False))

    @property
    def symbols(self) -> list[str]:
        return list(self.section("symbols").get("list", []))


def load_config(path: str | os.PathLike | None = None) -> Config:
    p = Path(path) if path else PROJECT_ROOT / "config" / "config.yaml"
    with open(p, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    tf = raw.get("timeframes", {})
    if tf.get("ltf") not in ("1m", "3m", "5m", "15m", "30m"):
        raise ValueError("timeframes.ltf: ожидается 5m или 15m (допустимы 1m..30m)")
    if tf.get("htf") not in ("30m", "1h", "2h", "4h", "6h", "12h", "1d"):
        raise ValueError("timeframes.htf: ожидается 1h или 4h")
    return Config(raw=raw, strategy=_build(StrategyParams, raw.get("strategy")),
                  risk=_build(RiskParams, raw.get("risk")), path=p)


def load_secrets(demo: bool = False) -> tuple[str | None, str | None]:
    """Читает ключи из окружения (.env подхватывается автоматически).

    Значения никогда не логируются и не печатаются.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass
    if demo:
        key = os.getenv("BINGX_DEMO_API_KEY") or os.getenv("BINGX_API_KEY")
        sec = os.getenv("BINGX_DEMO_API_SECRET") or os.getenv("BINGX_API_SECRET")
    else:
        key, sec = os.getenv("BINGX_API_KEY"), os.getenv("BINGX_API_SECRET")
    if key and key.startswith("your_"):
        key = None
    if sec and sec.startswith("your_"):
        sec = None
    return key or None, sec or None
