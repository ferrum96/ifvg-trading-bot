"""Логирование с фильтром, вымарывающим секреты (API-ключи) из любых сообщений."""
from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_ENV = ("BINGX_API_KEY", "BINGX_API_SECRET", "BINGX_DEMO_API_KEY", "BINGX_DEMO_API_SECRET")
_PATTERNS = [
    re.compile(r"(?i)(api[-_]?key|secret|signature|X-BX-APIKEY)(['\"]?\s*[:=]\s*['\"]?)([A-Za-z0-9\-_]{8,})"),
]


class SecretRedactingFilter(logging.Filter):
    """Заменяет значения ключей из окружения и похожие на ключи подстроки на ***."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for name in _SECRET_ENV:
            val = os.getenv(name)
            if val and len(val) >= 6 and val in msg:
                msg = msg.replace(val, "***")
        for pat in _PATTERNS:
            msg = pat.sub(lambda m: m.group(1) + m.group(2) + "***", msg)
        record.msg, record.args = msg, ()
        return True


def setup_logging(level: str = "INFO", log_dir: str | Path = "logs", name: str = "bot") -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    redact = SecretRedactingFilter()
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.addFilter(redact)
    root.addHandler(sh)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(Path(log_dir) / f"{name}.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.addFilter(redact)
    root.addHandler(fh)
    # ccxt в DEBUG может печатать заголовки запросов — держим его на WARNING
    logging.getLogger("ccxt").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger(name)
