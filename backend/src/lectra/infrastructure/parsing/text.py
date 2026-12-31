from lectra.core.errors import DocumentProcessingError
from lectra.domain.ingestion import ParsedPage


class TextParser:
    """Reads UTF-8 text as a single page without a number or size."""

    source_type = "text"

    def parse(self, content: bytes, name: str) -> list[ParsedPage]:
        """Decode a text file."""

        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(f"{name} is not valid UTF-8 text.") from exc

        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()

        return [ParsedPage(number=None, text=text, width=None, height=None)]
