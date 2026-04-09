"""
File-type router.

``ParserRouter`` inspects the file extension and dispatches to the correct
parser.  To support a new file type, add an entry to ``_EXTENSION_MAP`` and
register a parser instance in ``ParserRouter.__init__``.
"""

import logging
from pathlib import Path

from src.parsers.base import BaseParser, ParsedDocument
from src.parsers.csv_parser import CSVParser
from src.parsers.html_parser import HTMLParser
from src.parsers.pdf_parser import build_pdf_parser
from src.parsers.text_parser import DocxParser, MarkdownParser, PlainTextParser

logger = logging.getLogger(__name__)

# Maps lowercase file extensions → internal type keys.
_EXTENSION_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".csv": "csv",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
}


class ParserRouter:
    """Routes a file to the correct ``BaseParser`` based on its extension."""

    def __init__(self, pdf_strategy: str = "pymupdf4llm") -> None:
        self._pdf_strategy = pdf_strategy
        # Non-PDF parsers are stateless singletons; PDF parser is built on demand
        # so we can honour the configured strategy.
        self._parsers: dict[str, BaseParser] = {
            "csv": CSVParser(),
            "txt": PlainTextParser(),
            "md": MarkdownParser(),
            "docx": DocxParser(),
            "html": HTMLParser(),
        }

    def get_parser(self, file_path: Path) -> BaseParser:
        """Return the ``BaseParser`` appropriate for *file_path*'s extension."""
        ext = file_path.suffix.lower()
        file_type = _EXTENSION_MAP.get(ext)

        if file_type is None:
            raise ValueError(
                f"Unsupported file extension '{ext}' for: {file_path}. "
                f"Supported: {sorted(_EXTENSION_MAP)}"
            )

        if file_type == "pdf":
            return build_pdf_parser(self._pdf_strategy)

        return self._parsers[file_type]

    def parse(self, file_path: Path) -> ParsedDocument:
        """Select the parser and parse *file_path* in one call."""
        parser = self.get_parser(file_path)
        logger.info("Parser selected: '%s' for file '%s'", parser.name, file_path.name)
        return parser.parse(file_path)

    @staticmethod
    def supported_extensions() -> list[str]:
        """Return the list of file extensions this router can handle."""
        return sorted(_EXTENSION_MAP.keys())
