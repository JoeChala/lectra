# Document Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a text file or PDF into `Chunk`s that the existing retrievers accept, with page ranges.

**Architecture:** Parsers in `infrastructure` turn a file into pages. Functions in `services` detect slides or prose and chunk the pages. `DocumentIngestor` connects them and receives its parsers by injection, as `RoutedRetriever` does with retrievers, so services never import infrastructure.

**Tech Stack:** Python 3.12, PyMuPDF (new), langchain-text-splitters, pytest

**Spec:** `docs/superpowers/specs/2026-12-31-document-ingestion-design.md`

## Global Constraints

- Work on branch `feature/document-ingestion`. Leave the existing uncommitted edit to `backend/scripts/benchmark_routing_oracle.py` out of every commit.
- Run commands from `backend/`. Before each commit, run `uv run ruff format`, `uv run ruff check` and `uv run pyrefly check` on the changed files.
- File types: `.txt`, `.md`, `.pdf`.
- Every chunk is at most 1,000 characters. Prose overlap is 150. A sparse slide is under 200.
- Slides: median width / height above 1.2 **and** median text length below 1,000, over pages with text.
- Every ingestion failure is a `DocumentProcessingError` whose message includes the file name.
- Tests build PDFs in memory or `tmp_path`. No course files enter the repository.

## Review Focus

- An uppercase extension (`NOTES.PDF`) is accepted (Task 4).
- A UTF-8 file with a byte-order mark has no stray first character (Task 1).
- Windows line endings still give paragraph breaks (Task 1).
- A directory path raises `DocumentProcessingError`, not a raw OS error (Task 4).
- A portrait page rotated to landscape reports its displayed size (Task 1).

---

### Task 1: Parse files into pages

**Files:**
- Create: `src/lectra/domain/ingestion.py`
- Create: `src/lectra/services/parser.py`
- Create: `src/lectra/infrastructure/parsing/__init__.py` (empty), `pdf.py`, `text.py`
- Modify: `pyproject.toml`, `uv.lock` via `uv add pymupdf`
- Test: `tests/unit/test_parsers.py`

**Interfaces:**
- Produces, in `domain/ingestion.py`:
  - `DocumentKind(StrEnum)`: `SLIDES = "slides"`, `PROSE = "prose"`
  - frozen dataclass `ParsedPage(number: int | None, text: str, width: float | None, height: float | None)`
  - frozen dataclass `IngestedDocument(document: Document, chunks: list[Chunk], skipped_pages: list[int])`
- Produces, in `services/parser.py`: `DocumentParser(Protocol)` with `source_type: str` and `parse(self, content: bytes, name: str) -> list[ParsedPage]`
- Produces: `PdfParser` (`source_type = "pdf"`) and `TextParser` (`source_type = "text"`)

Parsers return pages without text too, with `text=""`. Taking bytes means the file is read once for both hashing and parsing.

- [ ] **Step 1: Create the branch and add the dependency**

Run: `git switch -c feature/document-ingestion && uv add pymupdf`

- [ ] **Step 2: Write the failing tests**

Use a helper `make_pdf(pages: list[tuple[float, float, str]], **save_options) -> bytes` built on `pymupdf.open()`, `new_page(width=, height=)` and `insert_textbox`. Put it in `tests/unit/pdf_factory.py`; later tasks reuse it.

- `test_pdf_pages_keep_number_size_and_text`: a 720x405 page "Paging" and a 595x842 page "Memory" give numbers `1, 2`, those sizes, and stripped text `"Paging"`, `"Memory"`.
- `test_pdf_blocks_are_separated_by_blank_lines`: two text boxes far apart give `"First\n\nSecond"`.
- `test_pdf_blank_page_has_empty_text`: text is `""`.
- `test_rotated_page_reports_displayed_size`: a 595x842 page with `set_rotation(90)` has `width > height`.
- `test_pdf_failures_name_the_file`: parametrized over `b"not a pdf"`, `b""` and a PDF saved with `encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x"`; each raises `DocumentProcessingError` matching `"notes.pdf"`.
- `test_text_is_one_unnumbered_page`: `b"Hello"` gives `[ParsedPage(None, "Hello", None, None)]`.
- `test_text_drops_bom_and_normalizes_newlines`: `b"\xef\xbb\xbfOne\r\n\r\nTwo"` gives `"One\n\nTwo"`.
- `test_invalid_utf8_names_the_file`: `b"\xff\xfe\xfa"` raises `DocumentProcessingError` matching `"notes.txt"`.

- [ ] **Step 3: Verify they fail**

Run: `uv run pytest tests/unit/test_parsers.py -v`
Expected: import errors for `lectra.domain.ingestion`

- [ ] **Step 4: Implement the types and both parsers**

PDF: `pymupdf.open(stream=content, filetype="pdf")`; catch `pymupdf.FileDataError`; check `needs_pass`. Use `page.rect` for size. Join the stripped text of `get_text("blocks")` entries whose type is `0` with `"\n\n"`. Text: decode as `utf-8-sig`.

- [ ] **Step 5: Verify they pass**, using the Step 3 command

- [ ] **Step 6: Commit** as `add pdf and text parsers`

---

### Task 2: Detect slides or prose

**Files:**
- Create: `src/lectra/services/document_kind.py`
- Test: `tests/unit/test_document_kind.py`

**Interfaces:**
- Consumes: `DocumentKind`, `ParsedPage`
- Produces: `detect_document_kind(pages: list[ParsedPage]) -> DocumentKind`

- [ ] **Step 1: Write the failing tests**, building `ParsedPage`s directly

| Test | Pages | Expected |
|---|---|---|
| `test_wide_sparse_pages_are_slides` | 3 of 720x405, 300 chars | `SLIDES` |
| `test_portrait_pages_are_prose` | 3 of 595x842, 300 chars | `PROSE` |
| `test_wide_dense_pages_are_prose` | 3 of 720x405, 1,000 chars | `PROSE` |
| `test_one_dense_slide_does_not_change_the_result` | 4 of 720x405 at 300 chars, 1 at 5,000 | `SLIDES` |
| `test_pages_without_text_are_ignored` | 1 of 720x405 at 300 chars, 3 of 595x842 empty | `SLIDES` |
| `test_unsized_pages_are_prose` | 1 with no size, 300 chars | `PROSE` |
| `test_no_text_is_prose` | none | `PROSE` |

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_document_kind.py -v`
Expected: import error

- [ ] **Step 3: Human contribution**

Create the function with its docstring, the constants `MIN_SLIDE_ASPECT_RATIO = 1.2` and `MAX_SLIDE_MEDIAN_CHARACTERS = 1000`, and a `TODO(human)` body. Stop and ask the user to write the 5-10 line rule with `statistics.median`. Continue when they have.

- [ ] **Step 4: Verify they pass**, using the Step 2 command

- [ ] **Step 5: Commit** as `detect slides and prose`

---

### Task 3: Chunk slides and prose

**Files:**
- Create: `src/lectra/services/chunking.py`
- Test: `tests/unit/test_chunking.py`

**Interfaces:**
- Consumes: `DocumentKind`, `ParsedPage`
- Produces: `chunk_pages(document_id: str, pages: list[ParsedPage], kind: DocumentKind) -> list[Chunk]`

Pages with empty text are ignored. Chunk IDs are `f"{document_id}:{index}"` from 0. Numbered pages give metadata `{"page_start": int, "page_end": int}`; unnumbered pages give `{}`.

- [ ] **Step 1: Write the failing tests**

- `test_each_full_slide_is_one_chunk`: slides of 300 and 400 chars give 2 chunks, IDs `doc:0`, `doc:1`, pages `1-1`, `2-2`.
- `test_sparse_slide_merges_forward`: 50 then 300 chars give 1 chunk, pages `1-2`, joined by `"\n\n"`.
- `test_sparse_final_slide_merges_backward`: 300 then 50 give 1 chunk, pages `1-2`.
- `test_sparse_slide_stays_alone_when_merge_is_too_long`: 150 then 900 give 2 chunks.
- `test_long_slide_is_split`: 2,500 chars of words on page 3 give several chunks, all at most 1,000 chars and all pages `3-3`.
- `test_prose_crosses_page_breaks`: two 400-char pages give 1 chunk, pages `1-2`.
- `test_prose_chunks_overlap_and_track_pages`: three pages, each 1,500 chars of unique numbered words, give chunks of at most 1,000 chars; the first starts on page 1, the last ends on page 3; every word of each chunk belongs to a page inside its range; consecutive chunks share at least one word.
- `test_prose_prefers_sentence_endings`: ten 180-char sentences in one paragraph give chunks that all end with `"."`.
- `test_unnumbered_page_has_no_page_metadata`: metadata is `{}` for both kinds.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_chunking.py -v`
Expected: import error

- [ ] **Step 3: Implement `chunk_pages`**

Prose: join pages with `"\n\n"`, remembering each page's start offset. Use `RecursiveCharacterTextSplitter` with `add_start_index=True`, `keep_separator="end"` and separators `["\n\n", "\n", ". ", "? ", "! ", " ", ""]`. A chunk's range covers the pages containing its first and last characters.

Slides, in order:

```text
pending = none
for each slide:
    if pending and pending + slide fits 1000: current = pending + slide
    else: emit pending if any; current = slide
    if current is under 200: pending = current
    else: emit current, splitting it like prose if over 1000; pending = none
at the end, if pending: merge into the last emitted chunk if it fits, else emit it
```

- [ ] **Step 4: Verify they pass**, using the Step 2 command

- [ ] **Step 5: Commit** as `chunk slides and prose`

---

### Task 4: Ingest a file

**Files:**
- Create: `src/lectra/services/ingestion.py`
- Create: `scripts/ingest_document.py`
- Test: `tests/unit/test_ingestion.py`

**Interfaces:**
- Consumes: everything above
- Produces: `DocumentIngestor(parsers: dict[str, DocumentParser])`, keyed by lowercase suffix such as `".pdf"`, with `ingest(self, path: Path, *, kind: DocumentKind | None = None) -> IngestedDocument`

`Document.id` is the SHA-256 hex digest of the file's bytes, `name` is `path.name`, `source_type` comes from the parser, and `metadata` is `{"kind": ..., "kind_source": "detected" | "override"}`.

- [ ] **Step 1: Write the failing tests** using real parsers and `tmp_path`

- `test_detects_kind`: a wide sparse PDF has metadata `{"kind": "slides", "kind_source": "detected"}`.
- `test_override_wins`: the same PDF with `kind=DocumentKind.PROSE` has `{"kind": "prose", "kind_source": "override"}`.
- `test_renamed_file_keeps_its_id`: identical bytes under two names give equal document and chunk IDs.
- `test_uppercase_extension_is_accepted`: `NOTES.PDF` has `source_type == "pdf"`.
- `test_reports_skipped_pages`: text, blank, text gives `skipped_pages == [2]`.
- `test_failures_name_the_file`: parametrized over a missing file, a directory named `dir.pdf`, `notes.docx`, an all-blank PDF and a whitespace-only `.txt`; each raises `DocumentProcessingError` matching the file name.
- `test_chunks_work_with_bm25`: ingest a three-page prose PDF of over 1,000 characters per page, with "semaphore" only on page 2; the top `BM25Retriever` result for "semaphore" contains that word and its page range includes 2.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_ingestion.py -v`
Expected: import error

- [ ] **Step 3: Implement `DocumentIngestor`**

Convert `OSError` from reading the file into `DocumentProcessingError`, chained with `from`.

- [ ] **Step 4: Verify they pass**, using the Step 2 command

- [ ] **Step 5: Add the script**

`scripts/ingest_document.py <file> [--kind slides|prose]` uses `argparse`, registers `.pdf`, `.txt` and `.md`, and prints the kind and its source, skipped pages, then each chunk's ID, page range and text. On `DocumentProcessingError` it prints the message to stderr and exits with 1.

- [ ] **Step 6: Check it by hand**

Run: `uv run python scripts/ingest_document.py ../README.md`
Expected: kind `prose` (detected) and at least one chunk

Run: `uv run python scripts/ingest_document.py missing.pdf; echo $?`
Expected: a message naming `missing.pdf`, no traceback, then `1`

- [ ] **Step 7: Run the whole suite**

Run: `uv run pytest`
Expected: all pass, including the 16 existing tests

- [ ] **Step 8: Commit** as `add document ingestion`

---

After Task 4, run the script on a few real slide decks and textbook chapters with the user, and tune the thresholds if the guesses or chunks look wrong.
