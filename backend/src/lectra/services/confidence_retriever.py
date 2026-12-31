from lectra.domain.retrieval import RetrievedChunk
from lectra.services.retriever import Retriever

DEFAULT_MIN_MARGIN = 0.02


class ConfidenceRetriever:
    """Uses keyword results when the best dense results nearly tie."""

    def __init__(
        self,
        dense: Retriever,
        keyword: Retriever,
        *,
        min_margin: float = DEFAULT_MIN_MARGIN,
    ) -> None:
        self._dense = dense
        self._keyword = keyword
        self._min_margin = min_margin

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve densely, switching to keywords when unsure."""

        dense_results = self._dense.retrieve(query, top_k=max(top_k, 2))

        if self._is_confident(dense_results):
            return dense_results[:top_k]

        keyword_results = self._keyword.retrieve(query, top_k=top_k)

        # Keyword search returns zero-score chunks when no words match.
        if not keyword_results or keyword_results[0].score <= 0:
            return dense_results[:top_k]

        return keyword_results

    def _is_confident(self, results: list[RetrievedChunk]) -> bool:
        """Return whether the best result clearly beats the second."""

        if len(results) < 2:
            return True

        return results[0].score - results[1].score >= self._min_margin
