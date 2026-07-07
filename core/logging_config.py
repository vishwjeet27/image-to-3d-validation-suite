"""
Centralised logging setup.

Call `setup_logging()` once, at process start-up (done in main.py). Every
module in the project then does:

    import logging
    logger = logging.getLogger(__name__)

and logs will show up on the terminal (and optionally in logs/app.log)
with a consistent, readable format including timestamps and module names.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from core.config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


class ColorFormatter(logging.Formatter):
    """Custom formatter to add clean, professional ANSI colors to terminal logs."""
    # ANSI escape color codes
    GREY = "\x1b[38;20m"
    GREEN = "\x1b[32;1m"      # bold green for INFO
    YELLOW = "\x1b[33;1m"     # bold yellow for WARNING
    RED = "\x1b[31;1m"        # bold red for ERROR
    BOLD_RED = "\x1b[31;1m\x1b[4m"  # bold underlined red for CRITICAL
    RESET = "\x1b[0m"
    CYAN = "\x1b[36m"         # cyan for logger/module name

    LEVEL_COLORS = {
        logging.DEBUG: GREY,
        logging.INFO: GREEN,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.LEVEL_COLORS.get(record.levelno, self.RESET)

        # Pad levelname to 8 chars to preserve alignment
        padded_level = f"{record.levelname:<8}"
        record.levelname = f"{color}{padded_level}{self.RESET}"

        # Color the logger/module name
        orig_name = record.name
        record.name = f"{self.CYAN}{orig_name}{self.RESET}"

        # Format the record normally
        formatted = super().format(record)

        # Restore fields to prevent side effects on other formatters (e.g. file logs)
        record.levelname = padded_level.strip()
        record.name = orig_name

        return formatted


def setup_logging() -> None:
    """Idempotent logging configuration. Safe to call multiple times."""
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler - use ColorFormatter if running in an interactive terminal (TTY)
    console_handler = logging.StreamHandler(sys.stdout)
    if sys.stdout.isatty():
        console_handler.setFormatter(ColorFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    else:
        console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    root.addHandler(console_handler)

    # Optional rotating file handler.
    if settings.LOG_TO_FILE:
        try:
            file_handler = RotatingFileHandler(
                settings.LOGS_DIR / "app.log",
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
            root.addHandler(file_handler)
        except OSError:
            # Filesystem might be read-only in some deployments - degrade
            # gracefully to console-only logging instead of crashing.
            root.warning("Could not open log file, continuing with console logging only.")

    # Quiet down extremely chatty third-party loggers a little, but keep
    # warnings/errors visible.
    for noisy in ("urllib3", "PIL", "matplotlib", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    root.info("Logging initialised at level=%s, log_to_file=%s", settings.LOG_LEVEL, settings.LOG_TO_FILE)
