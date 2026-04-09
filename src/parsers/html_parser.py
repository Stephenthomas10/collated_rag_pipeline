"""
HTML parser using BeautifulSoup.

Extraction strategy
-------------------
1. Decompose noisy / non-content tags (script, style, noscript, svg, iframe).
2. Pull ``<title>`` and ``<meta name="description">`` into both the text body
   and the ``ParsedDocument.metadata`` dict.
3. Walk all remaining block-level elements in document order, skipping any
   element that is already a descendant of a previously processed element
   (the "mark-visited" check).  This prevents double-extraction when, for
   example, a ``<p>`` is nested inside a ``<li>``.
4. Normalise output to Markdown-like plain text:
   - ``<h1>`` → ``# heading``
   - ``<h2>`` → ``## heading``  (up to h6)
   - ``<p>``  → paragraph text
   - ``<li>`` → ``- item``
   - ``<tr>`` → ``cell1 | cell2``
5. Sections are joined with blank lines so the downstream chunker can split
   on paragraph boundaries.

Parser selection
----------------
``lxml`` is tried first (fast, robust against malformed HTML).  If lxml is not
installed the stdlib ``html.parser`` is used as a transparent fallback — no
error is raised either way.

Requires: ``uv add beautifulsoup4 lxml``
"""

import logging
from pathlib import Path

from src.parsers.base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)

# Tags whose entire subtree carries no useful readable content.
_NOISE_TAGS: frozenset[str] = frozenset(
    {"script", "style", "noscript", "svg", "iframe"}
)

# Block-level semantic tags we extract in document order.
_CONTENT_TAGS: tuple[str, ...] = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "tr",
)


def _heading_prefix(tag_name: str) -> str:
    """Return the Markdown heading prefix for an ``<hN>`` tag name."""
    return "#" * int(tag_name[1])


def _extract_parts(soup) -> list[str]:
    """
    Walk *soup*'s body in document order and build a list of text parts.

    The mark-visited set ensures that elements nested inside an already-
    processed ancestor are skipped rather than emitting their text twice.
    """
    body = soup.find("body") or soup
    parts: list[str] = []
    visited: set = set()

    for el in body.find_all(_CONTENT_TAGS):
        # Skip if any ancestor has already been processed.
        if any(parent in visited for parent in el.parents):
            continue
        visited.add(el)

        tag = el.name.lower()
        text = el.get_text(separator=" ", strip=True)
        if not text:
            continue

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            parts.append(f"{_heading_prefix(tag)} {text}")
        elif tag == "p":
            parts.append(text)
        elif tag == "li":
            parts.append(f"- {text}")
        elif tag == "tr":
            cells = [
                td.get_text(separator=" ", strip=True)
                for td in el.find_all(["td", "th"])
            ]
            row = " | ".join(c for c in cells if c)
            if row:
                parts.append(row)

    return parts


class HTMLParser(BaseParser):
    """
    Parse ``.html`` / ``.htm`` files into clean, chunk-ready text.

    Requires: ``uv add beautifulsoup4 lxml``
    """

    @property
    def name(self) -> str:
        return "html"

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise RuntimeError(
                "beautifulsoup4 is not installed. Run: uv add beautifulsoup4"
            ) from exc

        logger.info("Parsing HTML: %s", file_path.name)
        raw = file_path.read_text(encoding="utf-8", errors="replace")

        # lxml is faster and more forgiving of malformed markup.
        # Fall back to the stdlib parser if lxml is absent.
        try:
            soup = BeautifulSoup(raw, "lxml")
        except Exception:
            logger.debug(
                "lxml unavailable or failed for '%s'; falling back to html.parser.",
                file_path.name,
            )
            soup = BeautifulSoup(raw, "html.parser")

        # ── Strip noise tags ────────────────────────────────────────────────
        for tag in soup.find_all(_NOISE_TAGS):
            tag.decompose()

        # ── Title ───────────────────────────────────────────────────────────
        title = ""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text(strip=True)

        # ── Meta description ─────────────────────────────────────────────────
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": "description"})
        if meta_tag and isinstance(meta_tag.get("content"), str):
            meta_desc = meta_tag["content"].strip()

        # ── Assemble text body ───────────────────────────────────────────────
        lead: list[str] = []
        if title:
            lead.append(f"# {title}")
        if meta_desc:
            lead.append(meta_desc)

        content_parts = _extract_parts(soup)
        all_parts = lead + content_parts

        text = "\n\n".join(p for p in all_parts if p.strip())

        if not text.strip():
            logger.warning("HTMLParser produced empty text for '%s'.", file_path.name)

        logger.debug(
            "Parsed '%s': title=%r, parts=%d, chars=%d",
            file_path.name,
            title,
            len(all_parts),
            len(text),
        )

        return ParsedDocument(
            text=text,
            source_path=file_path,
            metadata={
                "format": "markdown",
                "original_type": "html",
                "title": title,
                "meta_description": meta_desc,
            },
            parser_used=self.name,
        )
