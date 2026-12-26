"""Entry point for ASTER AI offline desktop assistant."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from aster_ai.config import LOG_PATH, ensure_directories
from aster_ai.ui.main_window import AsterMainWindow


def _configure_logging() -> None:
    ensure_directories()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _install_ui_exception_hook() -> None:
    default_hook = sys.excepthook

    def handle_exception(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            default_hook(exc_type, exc, tb)
            return
        # Keep a local stack trace without exception text, which could include user content.
        stack = "\n".join(
            f'File "{frame.filename}", line {frame.lineno}, in {frame.name}'
            for frame in traceback.extract_tb(tb)
        ) if tb else "(no traceback)"
        logging.getLogger("aster_ai.ui").error(
            "Unhandled UI exception (%s)\n%s", exc_type.__name__, stack
        )
        app = QApplication.instance()
        if app is not None:
            QMessageBox.critical(
                None,
                "ASTER AI encountered a UI error",
                f"An unexpected UI error occurred ({exc_type.__name__}).\n\n"
                "A stack trace was written to the local diagnostic log. Please retry the action.",
            )
        else:
            default_hook(exc_type, exc, tb)

    sys.excepthook = handle_exception


def main() -> int:
    _configure_logging()
    _install_ui_exception_hook()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("ASTER AI")
    app.setOrganizationName("ASTER AI Local")

    win = AsterMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
