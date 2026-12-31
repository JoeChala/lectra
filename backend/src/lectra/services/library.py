from pathlib import Path
from typing import Protocol

from lectra.core.errors import RetrievalError
from lectra.domain.library import LibraryEntry
from lectra.domain.retrieval import Chunk
from lectra.services.retriever import Retriever


class Library(Retriever, Protocol):
    """Defines the saved files that Lectra can search."""

    def chunks(self) -> list[Chunk]:
        """Read every saved chunk."""
        ...

    def entries(self) -> list[LibraryEntry]:
        """List the saved files."""
        ...


def find_entry(entries: list[LibraryEntry], target: str) -> LibraryEntry:
    """Find a saved file by its name or path."""

    matches = [entry for entry in entries if entry.name == target]

    if not matches:
        path = str(Path(target).resolve())
        matches = [entry for entry in entries if entry.path == path]

    if not matches:
        raise RetrievalError(f"{target} has not been added.")

    if len(matches) > 1:
        paths = "\n".join(entry.path for entry in matches)
        raise RetrievalError(
            f"Several files are named {target}. Use the full path:\n{paths}"
        )

    return matches[0]
