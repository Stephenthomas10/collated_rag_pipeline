"""
Plain-text, Markdown, and DOCX parsers.

All three are thin wrappers — the heavy lifting (chunking, embedding)
happens downstream.
"""

import logging
from pathlib import Path

from src.parsers.base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)


class PlainTextParser(BaseParser):
    """Parse ``.txt`` files as-is."""

    @property
    def name(self) -> str:
        return "plaintext"

    def parse(self, file_path: Path) -> ParsedDocument:
        logger.info("Parsing plain text: %s", file_path.name)
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return ParsedDocument(
            text=text,
            source_path=file_path,
            metadata={"format": "text", "original_type": "txt"},
            parser_used=self.name,
        )


class MarkdownParser(BaseParser):
    """Parse ``.md`` / ``.markdown`` files as-is (Markdown text)."""

    @property
    def name(self) -> str:
        return "markdown"

    def parse(self, file_path: Path) -> ParsedDocument:
        logger.info("Parsing Markdown: %s", file_path.name)
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return ParsedDocument(
            text=text,
            source_path=file_path,
            metadata={"format": "markdown", "original_type": "md"},
            parser_used=self.name,
        )


class DocxParser(BaseParser):
    """
    Parse ``.docx`` files using python-docx.

    Extracts non-empty paragraphs joined by blank lines.
    Requires: ``uv add python-docx``
    """

    @property
    def name(self) -> str:
        return "docx"

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "python-docx is not installed. Run: uv add python-docx"
            ) from exc

        logger.info("Parsing DOCX: %s", file_path.name)
        doc = Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        return ParsedDocument(
            text="\n\n".join(paragraphs),
            source_path=file_path,
            metadata={"format": "text", "original_type": "docx"},
            parser_used=self.name,
        )
