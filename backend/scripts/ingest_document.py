import argparse
import sys
from pathlib import Path

from lectra.core.errors import DocumentProcessingError
from lectra.domain.ingestion import DocumentKind
from lectra.infrastructure.parsing.pdf import PdfParser
from lectra.infrastructure.parsing.text import TextParser
from lectra.services.ingestion import DocumentIngestor


def main() -> None:
    parser = argparse.ArgumentParser(description="Show how a file is chunked.")
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--kind",
        choices=[kind.value for kind in DocumentKind],
        help="Override the detected kind.",
    )
    args = parser.parse_args()

    text_parser = TextParser()
    ingestor = DocumentIngestor(
        {".pdf": PdfParser(), ".txt": text_parser, ".md": text_parser}
    )

    try:
        result = ingestor.ingest(
            args.file,
            kind=DocumentKind(args.kind) if args.kind else None,
        )
    except DocumentProcessingError as exc:
        sys.exit(str(exc))

    metadata = result.document.metadata

    print(f"{result.document.name}: {len(result.chunks)} chunks")
    print(f"Kind: {metadata['kind']} ({metadata['kind_source']})")
    print(f"Pages without text: {result.skipped_pages or 'none'}")

    for chunk in result.chunks:
        pages = (
            f"pages {chunk.metadata['page_start']}-{chunk.metadata['page_end']}"
            if chunk.metadata
            else "no page numbers"
        )
        print(f"\n--- {chunk.id} ({pages}, {len(chunk.content)} characters)")
        print(chunk.content)


if __name__ == "__main__":
    main()
