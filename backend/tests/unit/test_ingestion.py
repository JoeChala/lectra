from pathlib import Path

import pytest
from pdf_factory import make_pdf

from lectra.core.errors import DocumentProcessingError
from lectra.domain.ingestion import DocumentKind
from lectra.infrastructure.parsing.pdf import PdfParser
from lectra.infrastructure.parsing.text import TextParser
from lectra.infrastructure.retrieval.bm25 import BM25Retriever
from lectra.services.ingestion import DocumentIngestor

SLIDE = (720, 405, "Paging divides memory into frames.")


@pytest.fixture
def ingestor() -> DocumentIngestor:
    return DocumentIngestor({".pdf": PdfParser(), ".txt": TextParser()})


def write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_detects_kind(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    path = write(tmp_path / "week1.pdf", make_pdf([SLIDE]))

    document = ingestor.ingest(path).document

    assert document.name == "week1.pdf"
    assert document.source_type == "pdf"
    assert document.metadata == {"kind": "slides", "kind_source": "detected"}


def test_override_wins(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    path = write(tmp_path / "week1.pdf", make_pdf([SLIDE]))

    document = ingestor.ingest(path, kind=DocumentKind.PROSE).document

    assert document.metadata == {"kind": "prose", "kind_source": "override"}


def test_renamed_file_keeps_its_id(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    first = ingestor.ingest(write(tmp_path / "a.txt", b"Same notes"))
    second = ingestor.ingest(write(tmp_path / "b.txt", b"Same notes"))

    assert first.document.id == second.document.id
    assert first.chunks == second.chunks


def test_uppercase_extension_is_accepted(
    ingestor: DocumentIngestor, tmp_path: Path
) -> None:
    path = write(tmp_path / "NOTES.PDF", make_pdf([SLIDE]))

    assert ingestor.ingest(path).document.source_type == "pdf"


def test_reports_skipped_pages(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    path = write(tmp_path / "notes.pdf", make_pdf([SLIDE, (720, 405, ""), SLIDE]))

    assert ingestor.ingest(path).skipped_pages == [2]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        pytest.param("missing.pdf", None, id="missing"),
        pytest.param("notes.docx", b"Notes", id="unsupported"),
        pytest.param("scan.pdf", make_pdf([(595, 842, "")]), id="no text"),
        pytest.param("blank.txt", b" \n ", id="blank text"),
    ],
)
def test_failures_name_the_file(
    ingestor: DocumentIngestor,
    tmp_path: Path,
    name: str,
    content: bytes | None,
) -> None:
    path = tmp_path / name

    if content is not None:
        path.write_bytes(content)

    with pytest.raises(DocumentProcessingError, match=name):
        ingestor.ingest(path)


def test_directory_names_the_path(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    path = tmp_path / "dir.pdf"
    path.mkdir()

    with pytest.raises(DocumentProcessingError, match="dir.pdf"):
        ingestor.ingest(path)


def test_chunks_work_with_bm25(ingestor: DocumentIngestor, tmp_path: Path) -> None:
    filler = "Processes share the processor through scheduling. " * 24
    path = write(
        tmp_path / "book.pdf",
        make_pdf(
            [
                (595, 842, filler),
                (595, 842, f"{filler}A semaphore guards a critical section."),
                (595, 842, filler),
            ]
        ),
    )

    chunks = ingestor.ingest(path).chunks
    top = BM25Retriever(chunks).retrieve("semaphore", top_k=1)[0].chunk

    assert "semaphore" in top.content
    assert top.metadata["page_start"] <= 2 <= top.metadata["page_end"]
