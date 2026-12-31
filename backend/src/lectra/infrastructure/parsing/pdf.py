import pymupdf

from lectra.core.errors import DocumentProcessingError
from lectra.domain.ingestion import ParsedPage

_TEXT_BLOCK = 0


class PdfParser:
    """Extracts text and page sizes from PDFs using PyMuPDF."""

    source_type = "pdf"

    def parse(self, content: bytes, name: str) -> list[ParsedPage]:
        """Extract every page, including pages without text."""

        try:
            with pymupdf.open(stream=content, filetype="pdf") as document:
                if document.needs_pass:
                    raise DocumentProcessingError(f"{name} is password-protected.")

                if not document.is_pdf or document.page_count == 0:
                    raise DocumentProcessingError(f"{name} is not a readable PDF.")

                return [
                    ParsedPage(
                        number=number,
                        text=self._extract_text(page),
                        width=page.rect.width,
                        height=page.rect.height,
                    )
                    for number, page in enumerate(document, start=1)
                ]
        except (RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:
            raise DocumentProcessingError(f"{name} is not a readable PDF.") from exc

    @staticmethod
    def _extract_text(page: pymupdf.Page) -> str:
        """Join text blocks with blank lines to keep paragraph boundaries."""

        blocks = [
            block[4].strip()
            for block in page.get_text("blocks")
            if block[6] == _TEXT_BLOCK
        ]

        return "\n\n".join(block for block in blocks if block)
