import pymupdf
import pytest
from pdf_factory import make_pdf

from lectra.core.errors import DocumentProcessingError
from lectra.domain.ingestion import ParsedPage
from lectra.infrastructure.parsing.pdf import PdfParser
from lectra.infrastructure.parsing.text import TextParser


def test_pdf_pages_keep_number_size_and_text() -> None:
    content = make_pdf([(720, 405, "Paging"), (595, 842, "Memory")])

    assert PdfParser().parse(content, "notes.pdf") == [
        ParsedPage(1, "Paging", 720, 405),
        ParsedPage(2, "Memory", 595, 842),
    ]


def test_pdf_blocks_are_separated_by_blank_lines() -> None:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 100), "First")
        page.insert_text((72, 400), "Second")
        content = document.tobytes()

    assert PdfParser().parse(content, "notes.pdf")[0].text == "First\n\nSecond"


def test_pdf_blank_page_has_empty_text() -> None:
    pages = PdfParser().parse(make_pdf([(595, 842, "")]), "notes.pdf")

    assert [page.text for page in pages] == [""]


def test_rotated_page_reports_displayed_size() -> None:
    with pymupdf.open() as document:
        document.new_page(width=595, height=842).set_rotation(90)
        content = document.tobytes()

    page = PdfParser().parse(content, "notes.pdf")[0]

    assert (page.width, page.height) == (842, 595)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"not a pdf", id="corrupt"),
        pytest.param(b"", id="empty"),
        pytest.param(
            make_pdf([(595, 842, "Notes")]).replace(b"/Kids", b"/Kidz"),
            id="damaged page tree",
        ),
        pytest.param(
            make_pdf([(595, 842, "Notes")]).replace(b"/Count 1", b"/Count 0"),
            id="no pages",
        ),
        pytest.param(
            b"<!DOCTYPE html><html><body><p>Please sign in</p></body></html>",
            id="html named pdf",
        ),
        pytest.param(
            make_pdf(
                [(595, 842, "Secret")],
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="x",
            ),
            id="password-protected",
        ),
    ],
)
def test_pdf_failures_name_the_file(content: bytes) -> None:
    with pytest.raises(DocumentProcessingError, match="notes.pdf"):
        PdfParser().parse(content, "notes.pdf")


def test_text_is_one_unnumbered_page() -> None:
    assert TextParser().parse(b"Hello", "notes.txt") == [
        ParsedPage(None, "Hello", None, None)
    ]


def test_text_drops_bom_and_normalizes_newlines() -> None:
    content = b"\xef\xbb\xbfOne\r\n\r\nTwo"

    assert TextParser().parse(content, "notes.txt")[0].text == "One\n\nTwo"


def test_invalid_utf8_names_the_file() -> None:
    with pytest.raises(DocumentProcessingError, match="notes.txt"):
        TextParser().parse(b"\xff\xfe\xfa", "notes.txt")
