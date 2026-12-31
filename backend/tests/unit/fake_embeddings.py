import hashlib
import re

from langchain_core.embeddings import Embeddings

from lectra.core.errors import EmbeddingError


class WordEmbeddings(Embeddings):
    """Embeds text as word counts, so shared words mean similar vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 64

        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[digest[0] % 64] += 1.0

        return vector


class FailingEmbeddings(Embeddings):
    """Fails as Ollama does when it is not running."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingError("Ollama is not running.")

    def embed_query(self, text: str) -> list[float]:
        raise EmbeddingError("Ollama is not running.")
