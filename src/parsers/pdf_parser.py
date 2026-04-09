"""
PDF parsing strategies.

Two concrete implementations are provided:

- ``PyMuPDF4LLMParser``  — primary strategy; converts PDF pages to Markdown
  using pymupdf4llm (PyMuPDF + LLM-friendly post-processing).
- ``PyPDFParser``        — fallback strategy; plain text extraction via pypdf.

The active strategy is selected at runtime via ``PDF_PARSER`` in the env/config.
Add new strategies by subclassing ``BaseParser`` and registering them in
``build_pdf_parser``.
"""

import logging
from pathlib import Path

from src.parsers.base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)


class PyMuPDF4LLMParser(BaseParser):
    """
    PDF → Markdown parser backed by pymupdf4llm.

    Preserves headings, tables, and code blocks where possible.
    Requires: ``uv add pymupdf4llm``
    """

    @property
    def name(self) -> str:
        return "pymupdf4llm"

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            import pymupdf4llm
        except ImportError as exc:
            raise RuntimeError(
                "pymupdf4llm is not installed. Run: uv add pymupdf4llm"
            ) from exc

        logger.info("Parsing PDF with pymupdf4llm: %s", file_path.name)
        md_text: str = pymupdf4llm.to_markdown(str(file_path))

        return ParsedDocument(
            text=md_text,
            source_path=file_path,
            metadata={"format": "markdown", "original_type": "pdf"},
            parser_used=self.name,
        )


class PyPDFParser(BaseParser):
    """
    Fallback PDF parser using pypdf.

    Extracts plain text page-by-page.  Less structure-aware than
    PyMuPDF4LLMParser but has no native library dependencies.
    Requires: ``uv add pypdf``
    """

    @property
    def name(self) -> str:
        return "pypdf"

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf is not installed. Run: uv add pypdf") from exc

        logger.info("Parsing PDF with pypdf: %s", file_path.name)
        reader = PdfReader(str(file_path))
        pages: list[str] = []

        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            pages.append(f"<!-- Page {i + 1} -->\n{page_text}")

        return ParsedDocument(
            text="\n\n".join(pages),
            source_path=file_path,
            metadata={
                "format": "text",
                "original_type": "pdf",
                "page_count": len(reader.pages),
            },
            parser_used=self.name,
        )


# Registry ─── add new strategies here ────────────────────────────────────────
_STRATEGIES: dict[str, type[BaseParser]] = {
    "pymupdf4llm": PyMuPDF4LLMParser,
    "pypdf": PyPDFParser,
}


def build_pdf_parser(strategy: str) -> BaseParser:
    """Instantiate and return the PDF parser for the given *strategy* name."""
    if strategy not in _STRATEGIES:
        raise ValueError(
            f"Unknown PDF parser strategy '{strategy}'. "
            f"Available: {sorted(_STRATEGIES)}"
        )
    return _STRATEGIES[strategy]()
