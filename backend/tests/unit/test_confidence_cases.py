from collections import Counter

from lectra.evaluation.confidence_cases import NEW_RETRIEVAL_CASES
from lectra.evaluation.corpus import BENCHMARK_CHUNKS
from lectra.evaluation.retrieval_cases import ALL_RETRIEVAL_CASES, RetrievalCase

QUERY_TYPES = {
    "conceptual",
    "confusable",
    "exact_terminology",
    "paraphrase",
    "terminology_mismatch",
}


def normalize(case: RetrievalCase) -> str:
    return " ".join(case.query.lower().split())


def test_questions_are_new() -> None:
    counts = Counter(normalize(case) for case in NEW_RETRIEVAL_CASES)

    assert [query for query, count in counts.items() if count > 1] == []
    assert counts.keys() & {normalize(case) for case in ALL_RETRIEVAL_CASES} == set()


def test_every_type_is_covered() -> None:
    counts = Counter(case.query_type for case in NEW_RETRIEVAL_CASES)

    assert counts.keys() == QUERY_TYPES
    assert min(counts.values()) >= 6


def test_relevant_chunks_exist() -> None:
    known_ids = {chunk.id for chunk in BENCHMARK_CHUNKS}

    for case in NEW_RETRIEVAL_CASES:
        assert case.relevant_chunk_ids, case.query
        assert set(case.relevant_chunk_ids) <= known_ids, case.query
