"""CSV parser — converts rows into human-readable text records."""

import logging
from pathlib import Path

from src.parsers.base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)


class CSVParser(BaseParser):
    """
    Parse a CSV file into a single text document.

    Each row is rendered as ``[Row N] col1: val1 | col2: val2 | ...``
    so that the resulting text is semantically meaningful for embedding.
    Requires: ``uv add pandas``
    """

    @property
    def name(self) -> str:
        return "csv"

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas is not installed. Run: uv add pandas") from exc

        logger.info("Parsing CSV: %s", file_path.name)
        df = pd.read_csv(file_path)

        records: list[str] = []
        for idx, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items()]
            records.append(f"[Row {idx}] " + " | ".join(parts))

        return ParsedDocument(
            text="\n".join(records),
            source_path=file_path,
            metadata={
                "format": "text",
                "original_type": "csv",
                "row_count": len(df),
                "columns": list(df.columns),
            },
            parser_used=self.name,
        )
