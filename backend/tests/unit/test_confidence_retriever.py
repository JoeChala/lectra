import pytest

from lectra.domain.retrieval import Chunk, RetrievedChunk
from lectra.services.confidence_retriever import ConfidenceRetriever


class FakeRetriever:
    """Returns fixed results and records the requested sizes."""

    def __init__(self, name: str, *scores: float) -> None:
        self.requested: list[int] = []
        self.results = [
            RetrievedChunk(Chunk(f"{name}-{index}", name, "", {}), score)
            for index, score in enumerate(scores)
        ]

    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]:
        self.requested.append(top_k)
        return self.results[:top_k]


def retrieve(
    dense: FakeRetriever,
    keyword: FakeRetriever,
    *,
    top_k: int = 2,
) -> list[RetrievedChunk]:
    retriever = ConfidenceRetriever(dense, keyword, min_margin=0.25)
    return retriever.retrieve("query", top_k=top_k)


def test_clear_margin_keeps_dense() -> None:
    dense = FakeRetriever("dense", 1.0, 0.5)
    keyword = FakeRetriever("keyword", 3.0, 1.0)

    assert retrieve(dense, keyword) == dense.results
    assert keyword.requested == []


def test_near_tie_uses_keyword() -> None:
    dense = FakeRetriever("dense", 0.625, 0.5)
    keyword = FakeRetriever("keyword", 3.0, 1.0)

    assert retrieve(dense, keyword) == keyword.results


def test_margin_at_cutoff_keeps_dense() -> None:
    dense = FakeRetriever("dense", 0.75, 0.5)
    keyword = FakeRetriever("keyword", 3.0, 1.0)

    assert retrieve(dense, keyword) == dense.results


def test_no_matching_words_keeps_dense() -> None:
    dense = FakeRetriever("dense", 0.625, 0.5)
    keyword = FakeRetriever("keyword", 0.0, 0.0)

    assert retrieve(dense, keyword) == dense.results


def test_no_keyword_results_keeps_dense() -> None:
    dense = FakeRetriever("dense", 0.625, 0.5)

    assert retrieve(dense, FakeRetriever("keyword")) == dense.results


@pytest.mark.parametrize("scores", [(1.0,), ()])
def test_fewer_than_two_dense_results_are_returned(scores: tuple[float, ...]) -> None:
    dense = FakeRetriever("dense", *scores)

    assert retrieve(dense, FakeRetriever("keyword", 3.0)) == dense.results


def test_single_result_still_compares_two() -> None:
    dense = FakeRetriever("dense", 0.625, 0.5)
    keyword = FakeRetriever("keyword", 3.0, 1.0)

    assert retrieve(dense, keyword, top_k=1) == keyword.results[:1]


def test_single_result_is_trimmed() -> None:
    dense = FakeRetriever("dense", 1.0, 0.5)
    keyword = FakeRetriever("keyword", 3.0, 1.0)

    assert retrieve(dense, keyword, top_k=1) == dense.results[:1]
