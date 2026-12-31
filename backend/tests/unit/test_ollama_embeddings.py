from collections.abc import Callable
from typing import Any

import httpx
import ollama
import pytest

from lectra.core.errors import EmbeddingError
from lectra.infrastructure.embeddings.ollama import OllamaEmbeddingProvider


class FakeOllama:
    """Records the text it receives, or fails."""

    def __init__(self, error: Exception | None = None) -> None:
        self.received: list[Any] = []
        self.error = error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._receive(texts)
        return [[1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self._receive(text)
        return [1.0]

    def _receive(self, value: Any) -> None:
        if self.error:
            raise self.error
        self.received.append(value)


def make_provider(
    monkeypatch: pytest.MonkeyPatch, fake: FakeOllama
) -> OllamaEmbeddingProvider:
    provider = OllamaEmbeddingProvider()
    monkeypatch.setattr(provider, "_embeddings", fake)
    return provider


def test_documents_are_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOllama()

    make_provider(monkeypatch, fake).embed_documents(["a", "b"])

    assert fake.received == [["search_document: a", "search_document: b"]]


def test_questions_are_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOllama()

    make_provider(monkeypatch, fake).embed_query("a")

    assert fake.received == ["search_query: a"]


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("no answer"),
        ollama.ResponseError("no answer"),
        httpx.ReadTimeout("no answer"),
    ],
    ids=["not running", "missing model", "timeout"],
)
@pytest.mark.parametrize(
    "call",
    [
        lambda provider: provider.embed_documents(["a"]),
        lambda provider: provider.embed_query("a"),
    ],
    ids=["documents", "question"],
)
def test_failures_become_embedding_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    call: Callable[[OllamaEmbeddingProvider], Any],
) -> None:
    provider = make_provider(monkeypatch, FakeOllama(error))

    with pytest.raises(EmbeddingError, match="no answer"):
        call(provider)
