from lectra.domain.ingestion import DocumentKind, ParsedPage
from lectra.services.document_kind import detect_document_kind


def wide(characters: int) -> ParsedPage:
    return ParsedPage(1, "x" * characters, 720, 405)


def portrait(characters: int) -> ParsedPage:
    return ParsedPage(1, "x" * characters, 595, 842)


def test_wide_sparse_pages_are_slides() -> None:
    assert detect_document_kind([wide(300)] * 3) == DocumentKind.SLIDES


def test_portrait_pages_are_prose() -> None:
    assert detect_document_kind([portrait(300)] * 3) == DocumentKind.PROSE


def test_wide_dense_pages_are_prose() -> None:
    assert detect_document_kind([wide(1000)] * 3) == DocumentKind.PROSE


def test_one_dense_slide_does_not_change_the_result() -> None:
    pages = [wide(300)] * 4 + [wide(5000)]

    assert detect_document_kind(pages) == DocumentKind.SLIDES


def test_pages_without_text_are_ignored() -> None:
    pages = [wide(300)] + [portrait(0)] * 3

    assert detect_document_kind(pages) == DocumentKind.SLIDES


def test_unsized_pages_are_prose() -> None:
    pages = [ParsedPage(None, "x" * 300, None, None)]

    assert detect_document_kind(pages) == DocumentKind.PROSE


def test_no_text_is_prose() -> None:
    assert detect_document_kind([]) == DocumentKind.PROSE
