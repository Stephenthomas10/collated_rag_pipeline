"""Tests for parser routing and basic parse behaviour."""

from pathlib import Path

import pytest

from src.parsers.base import ParsedDocument
from src.parsers.router import ParserRouter


@pytest.fixture
def router():
    return ParserRouter()


def test_unsupported_extension_raises(router):
    with pytest.raises(ValueError, match="Unsupported"):
        router.get_parser(Path("file.xyz"))


def test_txt_parser_name(router):
    assert router.get_parser(Path("sample.txt")).name == "plaintext"


def test_md_parser_name(router):
    assert router.get_parser(Path("sample.md")).name == "markdown"


def test_markdown_extension_alias(router):
    assert router.get_parser(Path("sample.markdown")).name == "markdown"


def test_csv_parser_name(router):
    assert router.get_parser(Path("data.csv")).name == "csv"


def test_docx_parser_name(router):
    assert router.get_parser(Path("doc.docx")).name == "docx"


def test_pdf_parser_name_default(router):
    assert router.get_parser(Path("paper.pdf")).name == "pymupdf4llm"


def test_pdf_parser_name_fallback():
    r = ParserRouter(pdf_strategy="pypdf")
    assert r.get_parser(Path("paper.pdf")).name == "pypdf"


def test_txt_parse_returns_document(router, tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world.\nThis is a test.", encoding="utf-8")

    doc = router.parse(f)

    assert isinstance(doc, ParsedDocument)
    assert "Hello world" in doc.text
    assert doc.parser_used == "plaintext"
    assert doc.source_path == f


def test_md_parse_preserves_markdown(router, tmp_path):
    content = "# Heading\n\nParagraph text here."
    f = tmp_path / "doc.md"
    f.write_text(content, encoding="utf-8")

    doc = router.parse(f)
    assert "# Heading" in doc.text
    assert doc.parser_used == "markdown"


def test_csv_parse_rows(router, tmp_path):
    csv_content = "name,age\nAlice,30\nBob,25\n"
    f = tmp_path / "people.csv"
    f.write_text(csv_content, encoding="utf-8")

    doc = router.parse(f)
    assert "Alice" in doc.text
    assert "Bob" in doc.text
    assert doc.metadata["row_count"] == 2


def test_supported_extensions_list():
    exts = ParserRouter.supported_extensions()
    assert ".pdf" in exts
    assert ".csv" in exts
    assert ".txt" in exts
    assert ".md" in exts
    assert ".docx" in exts
    assert ".html" in exts
    assert ".htm" in exts


# ── HTML parser tests ──────────────────────────────────────────────────────────


def test_html_extension_recognized(router):
    assert router.get_parser(Path("page.html")).name == "html"


def test_htm_extension_recognized(router):
    assert router.get_parser(Path("page.htm")).name == "html"


_SAMPLE_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Test Page</title>
  <meta name="description" content="A test page for the RAG parser.">
  <style>body { font-family: sans-serif; }</style>
</head>
<body>
  <script>console.log("noise");</script>
  <h1>Main Heading</h1>
  <p>This is the first paragraph with useful content.</p>
  <h2>Sub Heading</h2>
  <ul>
    <li>First item</li>
    <li>Second item</li>
  </ul>
  <noscript>Enable JavaScript.</noscript>
  <table>
    <tr><th>Name</th><th>Value</th></tr>
    <tr><td>Alpha</td><td>1</td></tr>
  </table>
</body>
</html>
"""


@pytest.fixture
def html_file(tmp_path) -> Path:
    f = tmp_path / "page.html"
    f.write_text(_SAMPLE_HTML, encoding="utf-8")
    return f


def test_html_parse_returns_document(router, html_file):
    doc = router.parse(html_file)
    assert isinstance(doc, ParsedDocument)
    assert doc.parser_used == "html"
    assert doc.source_path == html_file


def test_html_title_in_text(router, html_file):
    doc = router.parse(html_file)
    assert "Test Page" in doc.text


def test_html_title_in_metadata(router, html_file):
    doc = router.parse(html_file)
    assert doc.metadata["title"] == "Test Page"


def test_html_meta_description_in_metadata(router, html_file):
    doc = router.parse(html_file)
    assert doc.metadata["meta_description"] == "A test page for the RAG parser."


def test_html_headings_extracted(router, html_file):
    doc = router.parse(html_file)
    assert "Main Heading" in doc.text
    assert "Sub Heading" in doc.text


def test_html_paragraph_extracted(router, html_file):
    doc = router.parse(html_file)
    assert "first paragraph with useful content" in doc.text


def test_html_list_items_extracted(router, html_file):
    doc = router.parse(html_file)
    assert "First item" in doc.text
    assert "Second item" in doc.text


def test_html_table_row_extracted(router, html_file):
    doc = router.parse(html_file)
    assert "Alpha" in doc.text


def test_html_script_tag_removed(router, html_file):
    doc = router.parse(html_file)
    assert "console.log" not in doc.text


def test_html_style_tag_removed(router, html_file):
    doc = router.parse(html_file)
    assert "font-family" not in doc.text


def test_html_noscript_tag_removed(router, html_file):
    doc = router.parse(html_file)
    assert "Enable JavaScript" not in doc.text


def test_html_non_empty_output(router, html_file):
    doc = router.parse(html_file)
    assert len(doc.text.strip()) > 0


def test_html_malformed_does_not_crash(router, tmp_path):
    """Badly formed HTML must not raise — BeautifulSoup handles it gracefully."""
    bad = tmp_path / "bad.html"
    bad.write_text(
        "<html><body><p>Unclosed paragraph<div>Nested badly</body>",
        encoding="utf-8",
    )
    doc = router.parse(bad)
    assert isinstance(doc, ParsedDocument)
    assert "Unclosed paragraph" in doc.text or "Nested badly" in doc.text


def test_html_empty_file_does_not_crash(router, tmp_path):
    empty = tmp_path / "empty.html"
    empty.write_text("", encoding="utf-8")
    doc = router.parse(empty)
    assert isinstance(doc, ParsedDocument)
    assert doc.text == ""
