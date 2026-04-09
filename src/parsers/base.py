"""
Abstract base for all document parsers.

Every parser must accept a file path and return a ``ParsedDocument``.
New file types are added by subclassing ``BaseParser`` and registering
the extension in ``ParserRouter``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ParsedDocument:
    """Normalized output from any parser."""

    text: str
    source_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    parser_used: str = ""


class BaseParser(ABC):
    """Interface that every concrete parser must implement."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse *file_path* and return a normalized ``ParsedDocument``."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, human-readable parser identifier (used in metadata)."""
        ...
