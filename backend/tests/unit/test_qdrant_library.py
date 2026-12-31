import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fake_embeddings import FailingEmbeddings, WordEmbeddings
from langchain_core.embeddings import Embeddings

from lectra.core.errors import EmbeddingError, VectorStoreError
from lectra.domain.document import Document
from lectra.domain.ingestion import IngestedDocument
from lectra.domain.library import LibraryEntry
from lectra.domain.retrieval import Chunk
from lectra.infrastructure.vector_store.qdrant_library import QdrantLibrary


def make_document(
    document_id: str, *texts: str, name: str = "notes.pdf"
) -> IngestedDocument:
    return IngestedDocument(
        document=Document(
            id=document_id,
            name=name,
            source_type="pdf",
            metadata={"kind": "slides", "kind_source": "detected"},
        ),
        chunks=[
            Chunk(
                id=f"{document_id}:{index}",
                document_id=document_id,
                content=text,
                metadata={"page_start": index + 1, "page_end": index + 1},
            )
            for index, text in enumerate(texts)
        ],
        skipped_pages=[],
    )


def open_library(tmp_path: Path, embeddings: Embeddings | None = None) -> QdrantLibrary:
    return QdrantLibrary(str(tmp_path / "library"), embeddings or WordEmbeddings())


def contents(library: QdrantLibrary) -> list[str]:
    return [chunk.content for chunk in library.chunks()]


def test_chunks_survive_reopening(tmp_path: Path) -> None:
    document = make_document("doc", "paging", "threads")

    with open_library(tmp_path) as library:
        library.add(document, tmp_path / "notes.pdf")

    with open_library(tmp_path) as library:
        chunks = library.chunks()

    assert [(chunk.content, chunk.metadata) for chunk in chunks] == [
        (chunk.content, chunk.metadata) for chunk in document.chunks
    ]


def test_entries_describe_files(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"

    with open_library(tmp_path) as library:
        library.add(make_document("doc", "paging", "threads"), path)

        assert library.entries() == [LibraryEntry("notes.pdf", str(path), "slides", 2)]


def test_retrieve_finds_closest_chunk(tmp_path: Path) -> None:
    document = make_document("doc", "paging divides memory", "threads share a process")

    with open_library(tmp_path) as library:
        library.add(document, tmp_path / "notes.pdf")
        results = library.retrieve("threads in a process", top_k=1)

    assert [result.chunk.content for result in results] == ["threads share a process"]
    assert results[0].chunk.metadata == {"page_start": 2, "page_end": 2}
    assert results[0].chunk.document_id == str(tmp_path / "notes.pdf")


def test_empty_library(tmp_path: Path) -> None:
    with open_library(tmp_path) as library:
        assert library.entries() == []
        assert library.chunks() == []
        assert library.retrieve("paging") == []


def test_same_file_again_replaces_it(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"

    with open_library(tmp_path) as library:
        library.add(make_document("doc", "one", "two", "three"), path)
        library.add(make_document("doc", "all of it"), path)

        assert contents(library) == ["all of it"]


def test_edited_file_replaces_it(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"

    with open_library(tmp_path) as library:
        library.add(make_document("before", "old", "older"), path)
        library.add(make_document("after", "new"), path)

        assert contents(library) == ["new"]
        assert len(library.entries()) == 1


def test_moved_file_replaces_it(tmp_path: Path) -> None:
    document = make_document("doc", "paging")

    with open_library(tmp_path) as library:
        library.add(document, tmp_path / "before.pdf")
        library.add(document, tmp_path / "after.pdf")

        assert [entry.path for entry in library.entries()] == [
            str(tmp_path / "after.pdf")
        ]


def test_copies_are_separate_files(tmp_path: Path) -> None:
    paths = [tmp_path / "week1.pdf", tmp_path / "week2.pdf"]

    with open_library(tmp_path) as library:
        for path in paths:
            path.write_bytes(b"same")
            library.add(make_document("same", "paging", name=path.name), path)

        assert [entry.name for entry in library.entries()] == ["week1.pdf", "week2.pdf"]
        assert len({chunk.id for chunk in library.chunks()}) == 2

        library.add(make_document("edited", "threads", name="week2.pdf"), paths[1])

        assert contents(library) == ["paging", "threads"]


def test_same_name_in_another_folder_is_kept(tmp_path: Path) -> None:
    with open_library(tmp_path) as library:
        library.add(make_document("b", "threads"), tmp_path / "b" / "notes.pdf")
        library.add(make_document("a", "paging"), tmp_path / "a" / "notes.pdf")

        assert contents(library) == ["paging", "threads"]
        assert len(library.entries()) == 2


def test_relative_and_absolute_paths_are_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with open_library(tmp_path) as library:
        library.add(make_document("before", "old"), Path("notes.pdf"))
        library.add(make_document("after", "new"), tmp_path / "notes.pdf")

        assert contents(library) == ["new"]


def test_failed_embedding_keeps_earlier_version(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"

    with open_library(tmp_path) as library:
        library.add(make_document("before", "old"), path)

    with open_library(tmp_path, FailingEmbeddings()) as library:
        with pytest.raises(EmbeddingError):
            library.add(make_document("after", "new"), path)

        assert contents(library) == ["old"]


def fail_on_call(
    monkeypatch: pytest.MonkeyPatch,
    library: QdrantLibrary,
    method: str,
    number: int,
    error: BaseException,
) -> None:
    """Make one call to the library's client fail."""

    original = getattr(library._client, method)
    calls = 0

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == number:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(library._client, method, wrapper)


@pytest.mark.parametrize("document_id", ["same", "edited"])
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (sqlite3.OperationalError("disk is full"), VectorStoreError),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ],
    ids=["disk full", "stopped"],
)
def test_interrupted_update_keeps_earlier_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document_id: str,
    error: BaseException,
    expected: type[BaseException],
) -> None:
    path = tmp_path / "book.pdf"
    old = [f"old {index}" for index in range(100)]

    with open_library(tmp_path) as library:
        library.add(make_document("same", *old), path)
        fail_on_call(monkeypatch, library, "upsert", 2, error)

        with pytest.raises(expected):
            library.add(make_document(document_id, *["new"] * 100), path)

    with open_library(tmp_path) as library:
        assert contents(library) == old


def test_leftovers_are_one_removable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "book.pdf"

    with open_library(tmp_path) as library:
        library.add(make_document("before", "old"), path)
        fail_on_call(
            monkeypatch, library, "delete", 1, sqlite3.OperationalError("disk is full")
        )

        with pytest.raises(VectorStoreError, match="disk is full"):
            library.add(make_document("after", "new"), path)

        assert len(library.entries()) == 1

        library.remove(str(path))

        assert contents(library) == []


def test_damaged_library(tmp_path: Path) -> None:
    folder = tmp_path / "library"
    folder.mkdir()
    (folder / "meta.json").write_text("")

    with pytest.raises(VectorStoreError, match="could not be opened"):
        open_library(tmp_path)


def test_invalid_server_address() -> None:
    with pytest.raises(VectorStoreError, match="http://localhost:abc"):
        QdrantLibrary("http://localhost:abc", WordEmbeddings())


def test_remove(tmp_path: Path) -> None:
    with open_library(tmp_path) as library:
        library.add(make_document("a", "paging"), tmp_path / "a.pdf")
        library.add(make_document("b", "threads"), tmp_path / "b.pdf")
        library.remove(str(tmp_path / "a.pdf"))

        assert contents(library) == ["threads"]


def test_large_library_is_read_completely(tmp_path: Path) -> None:
    texts = [f"chunk {index}" for index in range(1100)]

    with open_library(tmp_path) as library:
        library.add(make_document("doc", *texts), tmp_path / "book.pdf")

        assert contents(library) == texts


def test_library_in_use(tmp_path: Path) -> None:
    with open_library(tmp_path):
        with pytest.raises(VectorStoreError, match="in use"):
            open_library(tmp_path)


def test_unreachable_server() -> None:
    with pytest.raises(VectorStoreError, match="http://localhost:1"):
        QdrantLibrary("http://localhost:1", WordEmbeddings())
