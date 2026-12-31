from dataclasses import dataclass
from enum import StrEnum

from lectra.domain.document import Document
from lectra.domain.retrieval import Chunk


class DocumentKind(StrEnum):
    """Defines the layouts that need different chunking."""

    SLIDES = "slides"
    PROSE = "prose"


@dataclass(frozen=True)
class ParsedPage:
    """Represents the text of one page, numbered and sized when known."""

    number: int | None
    text: str
    width: float | None
    height: float | None


@dataclass(frozen=True)
class IngestedDocument:
    """Represents a document, its chunks, and the pages without text."""

    document: Document
    chunks: list[Chunk]
    skipped_pages: list[int]
