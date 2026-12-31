from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from uuid import NAMESPACE_URL, uuid5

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

        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, chunk.id)),
                vector=vector,
                payload={
                    "chunk_id": chunk.id,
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

            for batch in batched(points, _BATCH_SIZE):
                self._client.upsert(_COLLECTION, list(batch), wait=True)

            # The earlier version goes last, so a failure never leaves nothing.
            self._delete(
                models.Filter(
                    should=[
                        _matches("document_id", document.id),
                        _matches("path", source),
                    ],
                    must_not=[
                        models.HasIdCondition(has_id=[point.id for point in points])
                    ],
                )
            )

    def remove(self, document_id: str) -> None:
        """Remove a file's chunks."""

        with self._store_errors():
            if self._client.collection_exists(_COLLECTION):
                self._delete(models.Filter(must=[_matches("document_id", document_id)]))

    def entries(self) -> list[LibraryEntry]:
        """List the saved files."""

        counts = Counter(
            (item["document_id"], item["name"], item["path"], item["kind"])
            for item in self._payloads()
        )

        return sorted(
            (LibraryEntry(*details, count) for details, count in counts.items()),
            key=lambda entry: (entry.name, entry.path),
        )

    def chunks(self) -> list[Chunk]:
        """Read every saved chunk in document order."""

        payloads = sorted(
            self._payloads(),
            key=lambda item: (item["document_id"], item["position"]),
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
            RetrievedChunk(chunk=_to_chunk(point.payload or {}), score=point.score)
            for point in points
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [
            vector
            for batch in batched(texts, _BATCH_SIZE)
            for vector in self._embeddings.embed_documents(list(batch))
        ]

    def _delete(self, selection: models.Filter) -> None:
        self._client.delete(
            _COLLECTION,
            points_selector=models.FilterSelector(filter=selection),
            wait=True,
        )

    def _payloads(self) -> list[dict[str, Any]]:
        """Read every point's details, one page at a time."""

        payloads: list[dict[str, Any]] = []
        offset = None

        with self._store_errors():
            if not self._client.collection_exists(_COLLECTION):
                return []

            while True:
                points, offset = self._client.scroll(
                    _COLLECTION,
                    limit=_PAGE_SIZE,
                    offset=offset,
                    with_payload=True,
                )
                payloads.extend(point.payload or {} for point in points)

                if offset is None:
                    return payloads

    @contextmanager
    def _store_errors(self) -> Iterator[None]:
        """Report Qdrant server failures as vector store errors."""

        try:
            yield
        except ApiException as exc:
            raise VectorStoreError(
                f"The Qdrant server at {self._location} failed: {exc}"
            ) from exc


def _open_client(location: str) -> QdrantClient:
    if location.startswith(("http://", "https://")):
        return QdrantClient(url=location, check_compatibility=False)

    try:
        return QdrantClient(path=location)
    except RuntimeError as exc:
        raise VectorStoreError(
            f"The library at {location} is in use by another program."
        ) from exc
    except OSError as exc:
        raise VectorStoreError(
            f"The library at {location} could not be opened: {exc.strerror}."
        ) from exc


def _matches(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _to_chunk(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        id=payload["chunk_id"],
        document_id=payload["document_id"],
        content=payload["content"],
        metadata=payload["metadata"],
    )
