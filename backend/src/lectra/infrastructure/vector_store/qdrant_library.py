import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from itertools import batched
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from lectra.core.errors import VectorStoreError
from lectra.domain.ingestion import IngestedDocument
from lectra.domain.library import LibraryEntry
from lectra.domain.retrieval import Chunk, RetrievedChunk

_COLLECTION = "lectra_chunks"
_BATCH_SIZE = 64
_PAGE_SIZE = 1000

# Servers raise the first, folders the rest.
_STORAGE_ERRORS = (ApiException, sqlite3.Error, OSError, ValueError)


class QdrantLibrary:
    """Saves files in Qdrant and retrieves their chunks by meaning."""

    def __init__(self, location: str, embeddings: Embeddings) -> None:
        self._location = location
        self._embeddings = embeddings
        self._client = _open_client(location)

        try:
            with self._store_errors():
                self._client.collection_exists(_COLLECTION)
        except VectorStoreError:
            self._client.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._client.close()

    def add(self, ingested: IngestedDocument, path: Path) -> None:
        """Save a file, replacing any earlier version of it."""

        document = ingested.document
        source = str(path.resolve())
        vectors = self._embed([chunk.content for chunk in ingested.chunks])

        # Every save has its own ID, so it never overwrites the earlier version.
        save_id = uuid4().hex

        points = [
            models.PointStruct(
                id=uuid4().hex,
                vector=vector,
                payload={
                    "save_id": save_id,
                    "position": position,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "document_id": document.id,
                    "name": document.name,
                    "path": source,
                    "source_type": document.source_type,
                    "kind": document.metadata["kind"],
                },
            )
            for position, (chunk, vector) in enumerate(
                zip(ingested.chunks, vectors, strict=True)
            )
        ]

        with self._store_errors():
            if not self._client.collection_exists(_COLLECTION):
                self._client.create_collection(
                    _COLLECTION,
                    vectors_config=models.VectorParams(
                        size=len(vectors[0]),
                        distance=models.Distance.COSINE,
                    ),
                )

            try:
                for batch in batched(points, _BATCH_SIZE):
                    self._client.upsert(_COLLECTION, list(batch), wait=True)
            except BaseException:
                # Includes Ctrl-C. The original error matters more than this one.
                with suppress(Exception):
                    self._delete(must=[_matches("save_id", save_id)])
                raise

            # The earlier version goes last, so a failure never leaves nothing.
            self._delete(
                must=[_matches("path", source)],
                must_not=[_matches("save_id", save_id)],
            )

        self._forget_moved_file(document.id, source)

    def remove(self, path: str) -> None:
        """Remove a file's chunks."""

        with self._store_errors():
            if self._client.collection_exists(_COLLECTION):
                self._delete(must=[_matches("path", path)])

    def entries(self) -> list[LibraryEntry]:
        """List the saved files."""

        payloads = self._payloads()
        counts = Counter(payload["path"] for payload in payloads)
        files = {payload["path"]: payload for payload in payloads}

        return sorted(
            (
                LibraryEntry(payload["name"], path, payload["kind"], counts[path])
                for path, payload in files.items()
            ),
            key=lambda entry: (entry.name, entry.path),
        )

    def chunks(self) -> list[Chunk]:
        """Read every saved chunk, file by file."""

        payloads = sorted(
            self._payloads(),
            key=lambda item: (item["path"], item["position"]),
        )

        return [_to_chunk(payload) for payload in payloads]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve the chunks closest in meaning to a query."""

        with self._store_errors():
            if not self._client.collection_exists(_COLLECTION):
                return []

        vector = self._embeddings.embed_query(query)

        with self._store_errors():
            points = self._client.query_points(
                _COLLECTION,
                query=vector,
                limit=top_k,
                with_payload=True,
            ).points

        return [
            RetrievedChunk(chunk=_to_chunk(_with_id(point)), score=point.score)
            for point in points
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [
            vector
            for batch in batched(texts, _BATCH_SIZE)
            for vector in self._embeddings.embed_documents(list(batch))
        ]

    def _forget_moved_file(self, document_id: str, source: str) -> None:
        """Remove entries for the same contents at paths that no longer exist."""

        paths = {
            payload["path"]
            for payload in self._payloads(_matches("document_id", document_id))
        }

        for path in paths - {source}:
            if not Path(path).exists():
                self.remove(path)

    def _delete(
        self,
        *,
        must: list[models.Condition],
        must_not: list[models.Condition] | None = None,
    ) -> None:
        self._client.delete(
            _COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=must, must_not=must_not)
            ),
            wait=True,
        )

    def _payloads(
        self, condition: models.Condition | None = None
    ) -> list[dict[str, Any]]:
        """Read the matching chunks' details, one page at a time."""

        selection = models.Filter(must=[condition]) if condition else None
        payloads: list[dict[str, Any]] = []
        offset = None

        with self._store_errors():
            if not self._client.collection_exists(_COLLECTION):
                return []

            while True:
                points, offset = self._client.scroll(
                    _COLLECTION,
                    scroll_filter=selection,
                    limit=_PAGE_SIZE,
                    offset=offset,
                    with_payload=True,
                )
                payloads.extend(_with_id(point) for point in points)

                if offset is None:
                    return payloads

    @contextmanager
    def _store_errors(self) -> Iterator[None]:
        """Report storage failures as vector store errors."""

        try:
            yield
        except _STORAGE_ERRORS as exc:
            raise VectorStoreError(
                f"The library at {self._location} failed: {exc}"
            ) from exc


def _open_client(location: str) -> QdrantClient:
    try:
        if location.startswith(("http://", "https://")):
            return QdrantClient(url=location, check_compatibility=False)

        return QdrantClient(path=location)
    except RuntimeError as exc:
        raise VectorStoreError(
            f"The library at {location} is in use by another program."
        ) from exc
    except _STORAGE_ERRORS as exc:
        raise VectorStoreError(
            f"The library at {location} could not be opened: {exc}"
        ) from exc


def _matches(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _with_id(point: models.Record | models.ScoredPoint) -> dict[str, Any]:
    return {**(point.payload or {}), "point_id": str(point.id)}


def _to_chunk(payload: dict[str, Any]) -> Chunk:
    """Rebuild a chunk, identified by where its file is.

    Copies of a file have equal contents, so content-based IDs would mix them up.
    """

    return Chunk(
        id=payload["point_id"],
        document_id=payload["path"],
        content=payload["content"],
        metadata=payload["metadata"],
    )
