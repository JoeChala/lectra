import argparse
import os
import re
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings

from lectra.core.errors import DocumentProcessingError, LectraRAGError, RetrievalError
from lectra.domain.ingestion import DocumentKind
from lectra.domain.retrieval import Chunk
from lectra.domain.retrieval_strategy import RetrievalStrategy
from lectra.infrastructure.embeddings.ollama import OllamaEmbeddingProvider
from lectra.infrastructure.retrieval.library_search import build_search
from lectra.infrastructure.vector_store.qdrant_library import QdrantLibrary
from lectra.services.library import find_entry

DEFAULT_LOCATION = Path(__file__).resolve().parents[3] / "data" / "qdrant"
PREVIEW_CHARACTERS = 300

_ELLIPSIS = "..."
_LEAD_CHARACTERS = 40


def main() -> None:
    """Run the lectra command."""

    sys.exit(
        run(
            sys.argv[1:],
            location=os.environ.get("LECTRA_QDRANT") or str(DEFAULT_LOCATION),
            embeddings=OllamaEmbeddingProvider(),
        )
    )


def run(argv: list[str], *, location: str, embeddings: Embeddings) -> int:
    """Run one command and return its exit code."""

    args = _build_parser().parse_args(argv)

    try:
        with QdrantLibrary(location, embeddings) as library:
            match args.command:
                case "add":
                    return _add(library, args.files, args.kind)
                case "search":
                    _search(library, args.query, args.strategy, args.top_k)
                case "list":
                    _list(library)
                case "remove":
                    _remove(library, args.file)
    except LectraRAGError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130

    return 0


def preview(text: str, query: str) -> str:
    """Shorten a passage to the part that best covers the query's words."""

    text = " ".join(text.split())

    if len(text) <= PREVIEW_CHARACTERS:
        return text

    size = PREVIEW_CHARACTERS - 2 * len(_ELLIPSIS)
    query_words = set(_words(query))

    def coverage(start: int) -> int:
        found = query_words.intersection(_words(text[start : start + size]))
        return sum(len(word) for word in found)

    # The beginning comes first, so it wins when nothing matches better.
    starts = [0] + [
        max(0, match.start() - _LEAD_CHARACTERS)
        for match in re.finditer(r"\w+", text)
        if match.group().lower() in query_words
    ]
    start = max(starts, key=coverage)

    if start > 0:
        start = text.find(" ", start) + 1

    shown = text[start : start + size]

    if start + size < len(text):
        shown = shown.rsplit(" ", 1)[0] + _ELLIPSIS

    return _ELLIPSIS + shown if start > 0 else shown


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _add(library: QdrantLibrary, files: list[Path], kind: str | None) -> int:
    # Imported here because these are slow to load and only adding needs them.
    from lectra.infrastructure.parsing.pdf import PdfParser
    from lectra.infrastructure.parsing.text import TextParser
    from lectra.services.ingestion import DocumentIngestor

    text_parser = TextParser()
    ingestor = DocumentIngestor(
        {".pdf": PdfParser(), ".txt": text_parser, ".md": text_parser}
    )
    exit_code = 0

    for path in files:
        try:
            ingested = ingestor.ingest(path, kind=DocumentKind(kind) if kind else None)
        except DocumentProcessingError as exc:
            print(exc, file=sys.stderr)
            exit_code = 1
            continue

        library.add(ingested, path)

        document = ingested.document
        size = _count_chunks(len(ingested.chunks))
        message = f"Added {document.name} ({document.metadata['kind']}, {size})."

        if skipped := ingested.skipped_pages:
            label = "page" if len(skipped) == 1 else "pages"
            message += f" No text on {label} {', '.join(map(str, skipped))}."

        print(message)

    return exit_code


def _search(library: QdrantLibrary, query: str, strategy: str, top_k: int) -> None:
    if not query.strip():
        raise RetrievalError("Enter something to search for.")

    search = build_search(library, RetrievalStrategy(strategy), top_k=top_k)
    results = search.retrieve(query, top_k=top_k)
    names = {entry.path: entry.name for entry in library.entries()}

    if not results:
        print("No matches.")

    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"{number}. {names[chunk.document_id]}{_describe_pages(chunk)}")
        print(f"   {preview(chunk.content, query)}")


def _list(library: QdrantLibrary) -> None:
    entries = library.entries()

    if not entries:
        print("No files added yet. Add one with: lectra add <file>")

    for entry in entries:
        print(f"{entry.name} ({entry.kind}, {_count_chunks(entry.chunk_count)})")
        print(f"   {entry.path}")


def _remove(library: QdrantLibrary, target: str) -> None:
    entry = find_entry(library.entries(), target)
    library.remove(entry.path)
    print(f"Removed {entry.name} from Lectra. The file itself was not deleted.")


def _describe_pages(chunk: Chunk) -> str:
    if "page_start" not in chunk.metadata:
        return ""

    start, end = chunk.metadata["page_start"], chunk.metadata["page_end"]
    return f", page {start}" if start == end else f", pages {start}-{end}"


def _count_chunks(count: int) -> str:
    return f"{count} chunk" if count == 1 else f"{count} chunks"


def _positive_int(value: str) -> int:
    number = int(value)

    if number < 1:
        raise ValueError(value)

    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lectra", description="Search your own course material."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="Add or update files.")
    add.add_argument("files", nargs="+", type=Path, metavar="file")
    add.add_argument(
        "--kind",
        choices=[kind.value for kind in DocumentKind],
        help="Override the detected kind.",
    )

    search = commands.add_parser("search", help="Find matching passages.")
    search.add_argument("query")
    search.add_argument("--top-k", type=_positive_int, default=5)
    search.add_argument(
        "--strategy",
        choices=[strategy.value for strategy in RetrievalStrategy],
        default=RetrievalStrategy.HYBRID.value,
    )

    commands.add_parser("list", help="Show the files you have added.")

    remove = commands.add_parser("remove", help="Remove a file from Lectra.")
    remove.add_argument("file", help="The file's name or path.")

    return parser


if __name__ == "__main__":
    main()
