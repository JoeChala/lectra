from dataclasses import dataclass


@dataclass(frozen=True)
class LibraryEntry:
    """Describes one saved file, identified by its path."""

    name: str
    path: str
    kind: str
    chunk_count: int
