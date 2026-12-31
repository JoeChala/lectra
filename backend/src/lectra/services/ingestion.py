import hashlib
from pathlib import Path

from lectra.core.errors import DocumentProcessingError
from lectra.domain.document import Document
from lectra.domain.ingestion import DocumentKind, IngestedDocument
from lectra.services.chunking import chunk_pages
from lectra.services.document_kind import detect_document_kind
from lectra.services.parser import DocumentParser


class DocumentIngestor:
    """Turns a file into retrievable chunks."""

    def __init__(self, parsers: dict[str, DocumentParser]) -> None:
        self._parsers = parsers

    def ingest(
        self,
        path: Path,
        *,
        kind: DocumentKind | None = None,
    ) -> IngestedDocument:
        """Parse and chunk a file, detecting its kind unless one is given."""

        parser = self._parsers.get(path.suffix.lower())

        if parser is None:
            supported = ", ".join(sorted(self._parsers))
            raise DocumentProcessingError(
                f"{path.name} is not a supported file type ({supported})."
            )

        try:
            content = path.read_bytes()
        except OSError as exc:
            raise DocumentProcessingError(
                f"{path.name} could not be read: {exc.strerror}."
            ) from exc

        pages = parser.parse(content, path.name)

        if not any(page.text for page in pages):
            raise DocumentProcessingError(
                f"{path.name} contains no text. Scanned pages are not supported yet."
            )

        document_id = hashlib.sha256(content).hexdigest()
        resolved_kind = kind or detect_document_kind(pages)

        return IngestedDocument(
            document=Document(
                id=document_id,
                name=path.name,
                source_type=parser.source_type,
                metadata={
                    "kind": resolved_kind.value,
                    "kind_source": "override" if kind else "detected",
                },
            ),
            chunks=chunk_pages(document_id, pages, resolved_kind),
            skipped_pages=[
                page.number
                for page in pages
                if not page.text and page.number is not None
            ],
        )
