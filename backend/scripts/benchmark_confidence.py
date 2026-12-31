import argparse
import sys

from lectra.core.errors import EmbeddingError
from lectra.domain.retrieval_strategy import RetrievalStrategy
from lectra.evaluation.confidence_cases import NEW_RETRIEVAL_CASES
from lectra.evaluation.corpus import BENCHMARK_CHUNKS
from lectra.evaluation.metrics import BenchmarkResult, evaluate
from lectra.evaluation.retrieval_cases import ALL_RETRIEVAL_CASES, RetrievalCase
from lectra.infrastructure.embeddings.ollama import OllamaEmbeddingProvider
from lectra.infrastructure.retrieval.bm25 import BM25Retriever
from lectra.infrastructure.retrieval.hybrid import HybridRetriever
from lectra.infrastructure.vector_store.langchain_memory import LangChainRetriever
from lectra.services.confidence_retriever import ConfidenceRetriever
from lectra.services.retriever import Retriever
from lectra.services.routed_retriever import RoutedRetriever

REQUIRED_NET_GAIN = 3


def build_retrievers(*, include_laya: bool) -> dict[str, Retriever]:
    """Build every retriever being compared."""

    dense = LangChainRetriever(BENCHMARK_CHUNKS, OllamaEmbeddingProvider())
    keyword = BM25Retriever(BENCHMARK_CHUNKS)
    hybrid = HybridRetriever([dense, keyword])

    retrievers: dict[str, Retriever] = {
        "dense": dense,
        "keyword": keyword,
        "hybrid": hybrid,
        "confidence": ConfidenceRetriever(dense, keyword),
    }

    if include_laya:
        # Imported on request because loading the model is slow.
        from lectra.infrastructure.routing.laya import LayaQueryRouter

        retrievers["laya"] = RoutedRetriever(
            LayaQueryRouter(),
            {
                RetrievalStrategy.DENSE: dense,
                RetrievalStrategy.BM25: keyword,
                RetrievalStrategy.HYBRID: hybrid,
            },
        )

    return retrievers


def finds_first(retriever: Retriever, case: RetrievalCase) -> bool:
    """Return whether the first result is relevant."""

    results = retriever.retrieve(case.query, top_k=3)
    return bool(results) and results[0].chunk.id in case.relevant_chunk_ids


def compare(
    title: str,
    retrievers: dict[str, Retriever],
    cases: list[RetrievalCase],
) -> tuple[dict[str, BenchmarkResult], int]:
    """Print a comparison and return the scores and net gain over hybrid."""

    print(f"\n=== {title} ({len(cases)}) ===")

    scores = {
        name: evaluate(name, retriever, cases) for name, retriever in retrievers.items()
    }

    for name, score in scores.items():
        print(
            f"{name:<11} top-1 {round(score.top_1_accuracy * len(cases))}/{len(cases)}"
            f"  recall@3 {score.recall_at_3:.3f}"
            f"  MRR {score.mean_reciprocal_rank:.3f}"
        )

    net_gain = 0

    for case in cases:
        rule_hit = finds_first(retrievers["confidence"], case)
        hybrid_hit = finds_first(retrievers["hybrid"], case)

        if rule_hit != hybrid_hit:
            net_gain += 1 if rule_hit else -1
            print(
                f"{'FIXED ' if rule_hit else 'BROKEN'} {' '.join(case.query.split())}"
            )

    print(f"Net gain over hybrid: {net_gain:+d}")

    return scores, net_gain


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare confidence-based retrieval with hybrid."
    )
    parser.add_argument("--laya", action="store_true", help="Also score Laya routing.")
    args = parser.parse_args()

    try:
        retrievers = build_retrievers(include_laya=args.laya)
        compare("Original questions", retrievers, ALL_RETRIEVAL_CASES)
        scores, net_gain = compare("New questions", retrievers, NEW_RETRIEVAL_CASES)
    except EmbeddingError as exc:
        sys.exit(str(exc))

    passed = (
        net_gain >= REQUIRED_NET_GAIN
        and scores["confidence"].recall_at_3 >= scores["hybrid"].recall_at_3
    )

    print(f"\nVerdict on the new questions: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
