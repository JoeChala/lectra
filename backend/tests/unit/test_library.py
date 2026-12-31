from pathlib import Path

import pytest

from lectra.core.errors import RetrievalError
from lectra.domain.library import LibraryEntry
from lectra.domain.retrieval import Chunk, RetrievedChunk
from lectra.domain.retrieval_strategy import RetrievalStrategy
from lectra.infrastructure.retrieval.library_search import build_search
from lectra.services.library import find_entry

PAGING = Chunk("paging", "doc", "paging divides memory", {})
THREADS = Chunk("threads", "doc", "threads share resources", {})
FILES = Chunk("files", "doc", "files live on disk", {})


class FakeLibrary:
    """Holds chunks and always finds the same ones by meaning."""

    def __init__(self, chunks: list[Chunk], dense: list[Chunk]) -> None:
        self._chunks = chunks
        self._dense = dense

    def chunks(self) -> list[Chunk]:
        return self._chunks

    def entries(self) -> list[LibraryEntry]:
        if not self._chunks:
            return []
        return [LibraryEntry("doc", "notes.txt", "/notes.txt", "prose", 3)]

    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]:
        return [RetrievedChunk(chunk, 0.5) for chunk in self._dense[:top_k]]


def search(strategy: RetrievalStrategy, query: str) -> list[str]:
    library = FakeLibrary([PAGING, THREADS, FILES], dense=[THREADS, FILES])
    results = build_search(library, strategy).retrieve(query, top_k=3)
    return [result.chunk.id for result in results]


def test_dense_search_uses_the_library() -> None:
    assert search(RetrievalStrategy.DENSE, "paging") == ["threads", "files"]


def test_bm25_search_matches_words() -> None:
    assert search(RetrievalStrategy.BM25, "paging") == ["paging"]


def test_hybrid_combines_both() -> None:
    assert set(search(RetrievalStrategy.HYBRID, "paging")) == {
        "paging",
        "threads",
        "files",
    }


def test_unknown_words_still_return_dense_results() -> None:
    assert search(RetrievalStrategy.HYBRID, "photosynthesis") == ["threads", "files"]


@pytest.mark.parametrize("strategy", list(RetrievalStrategy))
def test_empty_library_explains_what_to_do(strategy: RetrievalStrategy) -> None:
    with pytest.raises(RetrievalError, match="lectra add"):
        build_search(FakeLibrary([], []), strategy)


def test_hybrid_can_return_many_results() -> None:
    chunks = [Chunk(str(index), "doc", "paging", {}) for index in range(30)]
    library = FakeLibrary(chunks, dense=chunks)

    search = build_search(library, RetrievalStrategy.HYBRID, top_k=25)

    assert len(search.retrieve("paging", top_k=25)) == 25


def make_entry(path: Path) -> LibraryEntry:
    return LibraryEntry(str(path), path.name, str(path), "prose", 1)


def test_find_by_name(tmp_path: Path) -> None:
    entry = make_entry(tmp_path / "a.txt")

    assert find_entry([entry, make_entry(tmp_path / "b.txt")], "a.txt") == entry


def test_find_by_path(tmp_path: Path) -> None:
    first = make_entry(tmp_path / "one" / "notes.txt")
    second = make_entry(tmp_path / "two" / "notes.txt")

    assert find_entry([first, second], second.path) == second


def test_find_by_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = make_entry(tmp_path / "one" / "notes.txt")
    second = make_entry(tmp_path / "two" / "notes.txt")
    monkeypatch.chdir(tmp_path)

    assert find_entry([first, second], "two/notes.txt") == second


def test_unknown_file() -> None:
    with pytest.raises(RetrievalError, match="missing.txt has not been added"):
        find_entry([], "missing.txt")


def test_ambiguous_name_lists_paths(tmp_path: Path) -> None:
    first = make_entry(tmp_path / "one" / "notes.txt")
    second = make_entry(tmp_path / "two" / "notes.txt")

    with pytest.raises(RetrievalError) as caught:
        find_entry([first, second], "notes.txt")

    assert first.path in str(caught.value)
    assert second.path in str(caught.value)
