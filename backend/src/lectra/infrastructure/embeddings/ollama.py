from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import ollama
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from lectra.core.errors import EmbeddingError

# nomic-embed-text is trained on text that states its role.
_DOCUMENT_LABEL = "search_document: "
_QUERY_LABEL = "search_query: "


class OllamaEmbeddingProvider(Embeddings):
    """Provides embeddings using a local Ollama model."""

    def __init__(
        self,
        model: str = "nomic-embed-text:latest",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self._embeddings = OllamaEmbeddings(
            model=model,
            base_url=base_url,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for multiple documents."""
        with _embedding_errors():
            return self._embeddings.embed_documents(
                [_DOCUMENT_LABEL + text for text in texts]
            )

    def embed_query(self, text: str) -> list[float]:
        """Create an embedding for a query."""
        with _embedding_errors():
            return self._embeddings.embed_query(_QUERY_LABEL + text)


@contextmanager
def _embedding_errors() -> Iterator[None]:
    """Report Ollama failures as embedding errors."""

    try:
        yield
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as exc:
        raise EmbeddingError(f"Ollama could not create embeddings: {exc}") from exc
