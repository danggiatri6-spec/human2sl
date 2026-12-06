"""Centralized logging and error hierarchy for human2sl."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


class Human2SLError(Exception):
    """Base exception for all human2sl domain errors."""


class AssetLoadError(Human2SLError):
    """Raised when an input asset cannot be parsed or is malformed."""


class ValidationError(Human2SLError):
    """Raised when mesh, UV, texture, skeleton, or export data fails validation."""


class ExportError(Human2SLError):
    """Raised when exporting Second Life assets fails."""


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure root logger for human2sl with console and optional file output."""
    logger = logging.getLogger("human2sl")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            logger.warning("Log file not writable (%s); using console logging only.", log_file)

    return logger
