"""Entry point for the standalone human2sl Windows desktop application."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from human2sl.app.main_window import MainWindow
from human2sl.logging_config import setup_logging


def _resolve_log_dir() -> Path:
    """Store logs alongside the executable/project rather than on C:\\Users."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "logs"
    return Path(__file__).resolve().parents[3] / "logs"


def main(argv: list[str] | None = None) -> int:
    """Launch the human2sl desktop application."""
    log_dir = _resolve_log_dir()
    setup_logging(log_file=log_dir / "human2sl.log")

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("human2sl")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
