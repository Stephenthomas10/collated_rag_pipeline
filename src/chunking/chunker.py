"""
Text chunking with provenance metadata.

Strategy
--------
1. Split on paragraph boundaries (``\\n\\n``) to prefer semantically coherent
   units.
2. If a paragraph itself exceeds *chunk_size*, fall back to character-level
   sliding-window slicing with *chunk_overlap* characters of context carry-over.
3. Each ``Chunk`` receives a UUID so it can be safely upserted into a vector
   store without collision.
"""

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.parsers.base import ParsedDocument

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A retrievable text unit with full provenance."""

    chunk_id: str
    text: str
    source_path: Path
    parser_used: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split *text* into overlapping chunks.

    Tries paragraph-level splits first; oversized paragraphs are further
    sliced at the character level with *chunk_overlap* carry-over.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Paragraph itself may exceed chunk_size — slice it.
            while len(para) > chunk_size:
                chunks.append(para[:chunk_size])
                para = para[chunk_size - chunk_overlap :]
            current = para

    if current:
        chunks.append(current)

    return chunks


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """
    Convert a ``ParsedDocument`` into a list of ``Chunk`` objects.

    Parameters
    ----------
    doc:
        The normalized parsed document.
    chunk_size:
        Maximum number of characters per chunk.
    chunk_overlap:
        Number of characters repeated at the start of the next chunk.

    Returns
    -------
    list[Chunk]:
        Non-empty chunks with unique IDs and inherited metadata.
    """
    raw_chunks = _split_text(doc.text, chunk_size, chunk_overlap)

    chunks: list[Chunk] = []
    for i, text in enumerate(raw_chunks):
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=text,
                source_path=doc.source_path,
                parser_used=doc.parser_used,
                chunk_index=i,
                metadata={**doc.metadata, "chunk_index": i},
            )
        )

    logger.debug(
        "Chunked '%s' → %d chunks (size=%d, overlap=%d)",
        doc.source_path.name,
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
