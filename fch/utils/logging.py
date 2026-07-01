"""Simple structured logging for FCH project."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Module-level logger — configured once at import
_logger = logging.getLogger("fch")
_logger.setLevel(logging.INFO)

if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s:%(funcName)s — %(message)s",
        datefmt="%H:%M:%S",
    ))
    _logger.addHandler(_handler)

log = _logger


def setup_logging(level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    """Configure logging. Call at application startup."""
    _logger.setLevel(getattr(logging, level.upper()))

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s:%(funcName)s — %(message)s",
        ))
        _logger.addHandler(fh)

    return _logger
