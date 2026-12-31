# Document ingestion design

Status: approved 2026-12-31

## Intent

Turn text files and PDFs of real course material into `Chunk`s that the existing
retrievers accept, with page numbers kept so answers can later cite their source.
The material is an even mix of lecture slides and textbook-style prose.

## Goals

- Ingest `.txt`, `.md` and `.pdf` files, one file at a time.
- Chunk slides and prose differently, detecting which is which.
- Let the user override a wrong guess.
- Record the page range of every PDF chunk.
- Report pages that produced no text.

## Non-goals

- Images, OCR, handwriting, tables and equations as structured content.
- An API, a UI, or ingesting a whole folder.
- Saving chunks between runs. `QdrantRetriever` still rebuilds its collection.
- Removing repeated headers and footers.

It must never report a scanned PDF as successfully ingested when no text was found.

## Approaches

1. **Detect, with override (chosen).** Least effort per file. It sometimes guesses
   wrong, which the override covers.
2. **User labels each file.** Predictable, but tedious for a semester of files.
3. **One shared chunker.** Nothing to misclassify, but it blends unrelated slides
   and the two styles cannot be tuned separately.

## Flow

    file -> parser -> pages -> detect kind (or override) -> chunker -> chunks

Parsing and chunking are separate, so the chunkers never know about PDFs.

### Data

- `DocumentKind`: `slides` or `prose`.
- `ParsedPage`: page number (from 1), text, width, height. Text files produce one
  page with no number or size.
- `IngestedDocument`: the `Document`, its chunks, and the skipped page numbers.
- `Document.source_type` is `pdf` or `text`. `Document.metadata` records `kind` and
  `kind_source` (`detected` or `override`).
- Document IDs are a hash of the file's bytes, so the same file always gets the same
  ID. Chunk IDs are `<document id>:<chunk index>`.
- PDF chunk metadata holds `page_start` and `page_end`. Text chunks omit both.

### Parsing

- PDFs use PyMuPDF, a new dependency. Its text blocks are joined with blank lines so
  that paragraph boundaries survive.
- PyMuPDF is AGPL-licensed. If Lectra is ever distributed as closed source, replace
  the parser with one based on `pypdf`.
- Text files are read as UTF-8.

### Detecting the kind

A PDF is `slides` when both are true, measured over pages that have text:

- median width / height is above 1.2
- median text length is below 1,000 characters

Everything else is `prose`, including all text files. An override skips detection.

### Chunking

Both styles have a maximum of 1,000 characters per chunk.

- **Slides:** one chunk per slide. A slide under 200 characters merges into the next
  one if the result fits the maximum. A sparse final slide merges backwards under the
  same rule. A slide over the maximum is split like prose.
- **Prose:** pages are joined, then split with `RecursiveCharacterTextSplitter` using
  150 characters of overlap where a long paragraph is split. It prefers paragraph, line, then word boundaries, with
  sentence endings tried before words. Character offsets map each chunk back to its
  pages.

The numbers are starting points to tune against real files, not measured optima.

### Errors

Raise `DocumentProcessingError`, naming the file, when it is missing, unsupported,
corrupt, password-protected, not valid UTF-8, or has no text at all. If only some
pages have no text, continue and list them as skipped.

## Trying it out

`scripts/ingest_document.py <file> [--kind slides|prose]` prints the kind and how it
was chosen, the skipped pages, and each chunk with its page range.

## Testing

Unit tests build small PDFs in memory, so no course files enter the repository:

- detection for slides, prose, and wide pages with dense text
- the override
- sparse slides merging forwards and backwards, and long slides splitting
- prose chunks that cross a page break, with the correct page range
- skipped pages, and each error case
- chunks from ingestion being retrievable through `BM25Retriever`

## Roadmap after this piece

Each item gets its own design. The order after ingestion is proposed, not agreed.

1. **Maths before models** (a stated priority): make decisions with deterministic
   formulas and rules where they work, instead of sending a request to an LLM.
2. **Telemetry**: learn from real use to improve the app. What is recorded, and
   whether it ever leaves the machine, is undecided.
3. **OCR and images**: scans, handwriting and diagrams.

Ingestion follows the first item already: it makes no model calls. It supports the
others by keeping parsing separate from chunking, so a parser that
understands scans can be swapped in, and by reporting pages without text,
which are the ones OCR will need.

## Left to the builder

File layout within the existing `domain`, `services` and `infrastructure` packages,
and names not given above.
