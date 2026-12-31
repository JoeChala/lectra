from itertools import pairwise

import pytest

from lectra.domain.ingestion import DocumentKind, ParsedPage
from lectra.domain.retrieval import Chunk
from lectra.services.chunking import chunk_pages

SLIDES = DocumentKind.SLIDES
PROSE = DocumentKind.PROSE


def make_pages(*texts: str) -> list[ParsedPage]:
    return [
        ParsedPage(number, text, 720, 405) for number, text in enumerate(texts, start=1)
    ]


def numbered_words(prefix: str, characters: int) -> str:
    """Build text of unique words, about as long as requested."""

    words = [f"{prefix}{index:04d}" for index in range(characters // 6)]
    return " ".join(words)[:characters].rsplit(" ", 1)[0]


def page_range(chunk: Chunk) -> tuple[int, int]:
    return chunk.metadata["page_start"], chunk.metadata["page_end"]


def test_each_full_slide_is_one_chunk() -> None:
    chunks = chunk_pages("doc", make_pages("a" * 300, "b" * 400), SLIDES)

    assert [chunk.id for chunk in chunks] == ["doc:0", "doc:1"]
    assert [chunk.document_id for chunk in chunks] == ["doc", "doc"]
    assert [page_range(chunk) for chunk in chunks] == [(1, 1), (2, 2)]


def test_sparse_slide_merges_forward() -> None:
    chunks = chunk_pages("doc", make_pages("a" * 50, "b" * 300), SLIDES)

    assert [chunk.content for chunk in chunks] == ["a" * 50 + "\n\n" + "b" * 300]
    assert page_range(chunks[0]) == (1, 2)


def test_sparse_final_slide_merges_backward() -> None:
    chunks = chunk_pages("doc", make_pages("a" * 300, "b" * 50), SLIDES)

    assert [chunk.content for chunk in chunks] == ["a" * 300 + "\n\n" + "b" * 50]
    assert page_range(chunks[0]) == (1, 2)


def test_sparse_slide_stays_alone_when_merge_is_too_long() -> None:
    chunks = chunk_pages("doc", make_pages("a" * 150, "b" * 900), SLIDES)

    assert [len(chunk.content) for chunk in chunks] == [150, 900]


def test_long_slide_is_split() -> None:
    pages = make_pages("", "", numbered_words("s", 2500))

    chunks = chunk_pages("doc", pages, SLIDES)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 1000 for chunk in chunks)
    assert {page_range(chunk) for chunk in chunks} == {(3, 3)}


def test_prose_crosses_page_breaks() -> None:
    chunks = chunk_pages("doc", make_pages("a" * 400, "b" * 400), PROSE)

    assert [page_range(chunk) for chunk in chunks] == [(1, 2)]


def test_prose_chunks_overlap_and_track_pages() -> None:
    prefixes = {1: "a", 2: "b", 3: "c"}
    pages = make_pages(*(numbered_words(p, 1500) for p in prefixes.values()))

    chunks = chunk_pages("doc", pages, PROSE)

    assert all(len(chunk.content) <= 1000 for chunk in chunks)
    assert page_range(chunks[0])[0] == 1
    assert page_range(chunks[-1])[1] == 3

    for chunk in chunks:
        found = {word[0] for word in chunk.content.split()}
        start, end = page_range(chunk)
        assert found == {prefixes[page] for page in range(start, end + 1)}

    assert any(
        set(first.content.split()) & set(second.content.split())
        for first, second in pairwise(chunks)
    )


def test_paragraphs_from_neighbouring_pages_share_a_chunk() -> None:
    pages = make_pages(
        "\n\n".join(["a" * 300] * 5),
        "\n\n".join(["b" * 300] * 5),
    )

    chunks = chunk_pages("doc", pages, PROSE)

    assert (1, 2) in {page_range(chunk) for chunk in chunks}


def test_heading_repeated_from_previous_page_keeps_its_own_page() -> None:
    first = numbered_words("a", 966) + " The next section covers Deadlock"
    second = "Deadlock\n\n" + numbered_words("b", 1500)

    chunks = chunk_pages("doc", make_pages(first, second), PROSE)
    heading = next(chunk for chunk in chunks if chunk.content == "Deadlock")

    assert page_range(heading) == (2, 2)


def test_prose_prefers_sentence_endings() -> None:
    sentence = "word " * 35 + "end."

    chunks = chunk_pages("doc", make_pages(" ".join([sentence] * 10)), PROSE)

    assert len(chunks) > 1
    assert all(chunk.content.endswith(".") for chunk in chunks)


@pytest.mark.parametrize("kind", [SLIDES, PROSE])
def test_unnumbered_page_has_no_page_metadata(kind: DocumentKind) -> None:
    chunks = chunk_pages("doc", [ParsedPage(None, "Hello", None, None)], kind)

    assert [(chunk.content, chunk.metadata) for chunk in chunks] == [("Hello", {})]
