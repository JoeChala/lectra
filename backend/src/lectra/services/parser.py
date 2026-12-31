from typing import Protocol

from lectra.domain.ingestion import ParsedPage


class DocumentParser(Protocol):
    """Defines the parsing capability required by Lectra."""

    source_type: str

    def parse(self, content: bytes, name: str) -> list[ParsedPage]:
        """Extract every page, including pages without text."""
        ...
