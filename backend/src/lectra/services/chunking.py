from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from lectra.domain.ingestion import DocumentKind, ParsedPage
from lectra.domain.retrieval import Chunk

MAX_CHUNK_CHARACTERS = 1000
CHUNK_OVERLAP_CHARACTERS = 150
SPARSE_SLIDE_CHARACTERS = 200

_PAGE_SEPARATOR = "\n\n"

_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHUNK_CHARACTERS,
    chunk_overlap=CHUNK_OVERLAP_CHARACTERS,
    separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    keep_separator="end",
)


def chunk_pages(
    document_id: str,
    pages: list[ParsedPage],
    kind: DocumentKind,
) -> list[Chunk]:
    """Split pages into chunks that record the pages they came from."""

    pages = [page for page in pages if page.text]

    if not pages:
        return []

    groups = _group_slides(pages) if kind == DocumentKind.SLIDES else [pages]

    pieces = [piece for group in groups for piece in _split_group(group)]

    return [
        Chunk(
            id=f"{document_id}:{index}",
            document_id=document_id,
            content=content,
            metadata=metadata,
        )
        for index, (content, metadata) in enumerate(pieces)
    ]


def _group_slides(slides: list[ParsedPage]) -> list[list[ParsedPage]]:
    """Keep slides separate, merging sparse ones into a neighbour that fits."""

    groups: list[list[ParsedPage]] = []

    for slide in slides:
        if groups and _is_sparse(groups[-1]) and _fits([*groups[-1], slide]):
            groups[-1].append(slide)
        else:
            groups.append([slide])

    if len(groups) > 1 and _is_sparse(groups[-1]) and _fits([*groups[-2], *groups[-1]]):
        groups[-2].extend(groups.pop())

    return groups


def _split_group(pages: list[ParsedPage]) -> list[tuple[str, dict[str, Any]]]:
    """Split the joined pages, mapping each piece back to its page range."""

    page_starts = []
    offset = 0

    for page in pages:
        page_starts.append((offset, page.number))
        offset += len(page.text) + len(_PAGE_SEPARATOR)

    def page_at(position: int) -> int | None:
        return [number for start, number in page_starts if start <= position][-1]

    text = _join(pages)
    pieces = []
    end = 0

    for content in _SPLITTER.split_text(text):
        # Each piece ends after the previous one, so text repeated inside the
        # overlap window cannot be mistaken for this piece.
        search_from = max(
            0,
            end - CHUNK_OVERLAP_CHARACTERS,
            end - len(content) + 1,
        )
        start = text.index(content, search_from)
        end = start + len(content)

        first_page = page_at(start)
        metadata = (
            {}
            if first_page is None
            else {"page_start": first_page, "page_end": page_at(end - 1)}
        )
        pieces.append((content, metadata))

    return pieces


def _join(pages: list[ParsedPage]) -> str:
    return _PAGE_SEPARATOR.join(page.text for page in pages)


def _is_sparse(pages: list[ParsedPage]) -> bool:
    return len(_join(pages)) < SPARSE_SLIDE_CHARACTERS


def _fits(pages: list[ParsedPage]) -> bool:
    return len(_join(pages)) <= MAX_CHUNK_CHARACTERS
