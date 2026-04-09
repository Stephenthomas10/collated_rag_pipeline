"""
Logging configuration for the RAG pipeline.

Call ``setup_logging()`` once at process startup (in the CLI entrypoint).
Use ``get_logger(__name__)`` in every other module — never configure
handlers in library code.
"""

import logging
import sys
from pathlib import Path


def setup_logging(level: str = "INFO", log_file: str = "") -> None:
    """
    Configure the root logger.

    Sets up a console handler and, if ``log_file`` is non-empty, a rotating
    file handler.  Safe to call multiple times; duplicate handlers are avoided.
    """
    root = logging.getLogger()

    # Guard: if handlers are already registered, do not add more.
    if root.handlers:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%dT%H:%M:%S"
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger.  Convenience wrapper for ``logging.getLogger``."""
    return logging.getLogger(name)
