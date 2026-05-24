from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(log_file: str | Path) -> logging.Logger:
    """Configure console and file logging once."""

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("sports_injury")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
