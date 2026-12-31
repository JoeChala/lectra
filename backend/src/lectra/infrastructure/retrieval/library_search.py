from lectra.core.errors import RetrievalError
from lectra.domain.retrieval_strategy import RetrievalStrategy
from lectra.infrastructure.retrieval.bm25 import BM25Retriever
from lectra.infrastructure.retrieval.hybrid import HybridRetriever
from lectra.services.library import Library
from lectra.services.retriever import Retriever

_MIN_CANDIDATES = 10


def build_search(
    library: Library,
    strategy: RetrievalStrategy,
    *,
    top_k: int = 5,
) -> Retriever:
    """Build a retriever over the saved files that can return top_k results."""

    if strategy is RetrievalStrategy.DENSE:
        if not library.entries():
            raise _empty_library()

        return library

    chunks = library.chunks()

    if not chunks:
        raise _empty_library()

    keyword = BM25Retriever(chunks)

    if strategy is RetrievalStrategy.BM25:
        return keyword

    return HybridRetriever(
        [library, keyword],
        candidate_k=max(top_k, _MIN_CANDIDATES),
    )


def _empty_library() -> RetrievalError:
    return RetrievalError("No files added yet. Add one with: lectra add <file>")
