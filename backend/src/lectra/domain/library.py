from dataclasses import dataclass


@dataclass(frozen=True)
class LibraryEntry:
    """Describes one saved file."""

    document_id: str
    name: str
    path: str
    kind: str
    chunk_count: int
