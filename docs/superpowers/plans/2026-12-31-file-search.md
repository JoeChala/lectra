# File Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `lectra` command that saves ingested files in a local Qdrant folder and searches them by meaning, keywords or both.

**Architecture:** `QdrantLibrary` stores chunks with their document details and is itself the dense `Retriever`. A small service builds the requested search from it, reusing `BM25Retriever` and `HybridRetriever`. The command line only parses arguments and prints.

**Tech Stack:** Python 3.12, qdrant-client in file mode, Ollama with `nomic-embed-text`, argparse, pytest

**Spec:** `docs/superpowers/specs/2026-12-31-file-search-design.md`

## Global Constraints

- Work on branch `feature/file-search`. Leave the uncommitted edit to `backend/scripts/benchmark_routing_oracle.py` out of every commit.
- Run commands from `backend/`. Before each commit, run `uv run ruff format` and `uv run ruff check` on the changed files, and `uv run pyrefly check`.
- Default location is `data/qdrant` in the project root; `LECTRA_QDRANT` overrides it. The collection is `lectra_chunks`, with cosine distance. Embedding batches are 64 chunks.
- Every expected failure is a `LectraRAGError`, shown as one line with exit code 1.
- Never modify or delete the user's own files.
- Tests use `tmp_path` and fake embeddings. They need neither Ollama nor a server, and never touch `data/`.

## Review Focus

- A library of more than one page of stored chunks (over 1,000) is read completely (Task 2).
- The same file added through a relative and an absolute path is one entry (Task 2).
- Adding a file again with another `--kind` leaves no chunks from the earlier version (Task 2).
- Searching for words that appear nowhere still returns the closest passages (Task 3).
- The command exits without leftover errors from Qdrant closing (Task 4).

---

### Task 1: Fix the two search inputs

**Files:**
- Modify: `src/lectra/infrastructure/embeddings/ollama.py`
- Modify: `src/lectra/infrastructure/retrieval/bm25.py`
- Modify: `scripts/benchmark_confidence.py` (catch `EmbeddingError` instead of `ConnectionError`)
- Test: `tests/unit/test_ollama_embeddings.py`, `tests/unit/test_bm25_retriever.py`

**Interfaces:**
- Produces: `OllamaEmbeddingProvider`, unchanged signature, raising `EmbeddingError`
- Produces: `BM25Retriever.retrieve`, returning only chunks that score above zero, and accepting an empty chunk list

- [ ] **Step 1: Create the branch and commit the spec and plan**

Run: `git switch -c feature/file-search`, then commit `docs` as `add file search design and plan`.

- [ ] **Step 2: Write the failing tests**

Replace the provider's inner `OllamaEmbeddings` with a fake that records its input.

- `test_documents_are_labelled`: `["a", "b"]` is sent as `["search_document: a", "search_document: b"]`.
- `test_questions_are_labelled`: `"a"` is sent as `"search_query: a"`.
- `test_failures_become_embedding_errors`: parametrized over `ConnectionError("down")`, `ollama.ResponseError("missing")` and `httpx.ReadTimeout("slow")`, for both methods; each raises `EmbeddingError` containing the original message.
- `test_bm25_drops_chunks_without_matches`: two chunks, only one containing the query word, `top_k=2`: one result.
- `test_bm25_without_chunks_returns_nothing`: `BM25Retriever([]).retrieve("x") == []`.

- [ ] **Step 3: Verify they fail**

Run: `uv run pytest tests/unit/test_ollama_embeddings.py tests/unit/test_bm25_retriever.py -v`
Expected: the new tests fail; the existing BM25 tests pass

- [ ] **Step 4: Implement both changes**

- [ ] **Step 5: Verify they pass**, using the Step 3 command

- [ ] **Step 6: Check the benchmark**

Run: `uv run python scripts/benchmark_confidence.py`
Expected first results: dense 55/60 and 29/31, hybrid 54/60 and 27/31

- [ ] **Step 7: Commit** as `label embeddings and drop empty keyword matches`

---

### Task 2: Save files

**Files:**
- Create: `src/lectra/domain/library.py`
- Create: `src/lectra/infrastructure/vector_store/qdrant_library.py`
- Test: `tests/unit/fake_embeddings.py`, `tests/unit/test_qdrant_library.py`

**Interfaces:**
- Consumes: `IngestedDocument`, `Chunk`, `RetrievedChunk`
- Produces: frozen dataclass `LibraryEntry(document_id: str, name: str, path: str, kind: str, chunk_count: int)`
- Produces: `QdrantLibrary(location: str, embeddings: Embeddings)`, a context manager that closes its client, with:
  - `add(self, ingested: IngestedDocument, path: Path) -> None`
  - `entries(self) -> list[LibraryEntry]`, sorted by name then path
  - `remove(self, document_id: str) -> None`
  - `chunks(self) -> list[Chunk]`, sorted by document ID then chunk position
  - `retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]`
- Produces, for tests: `WordEmbeddings`, giving 64 numbers from counts of hashed words (use `hashlib`, since `hash()` changes between runs), and `FailingEmbeddings`, which raises `EmbeddingError`

- [ ] **Step 1: Write the failing tests**

- `test_chunks_survive_reopening`: add a two-chunk document, close, reopen; `chunks()` equals the originals, metadata included.
- `test_entries_describe_files`: name, absolute path, kind and chunk count.
- `test_retrieve_finds_closest_chunk`: the best result shares the query's words and is a full `Chunk`.
- `test_empty_library`: `entries()`, `chunks()` and `retrieve("x")` are all `[]`.
- `test_same_file_again_replaces_it`: three chunks, then the same document ID with one chunk: one chunk remains.
- `test_edited_file_replaces_it`: new document ID, same path: only the new version remains.
- `test_moved_file_replaces_it`: same document ID, new path: one entry, with the new path.
- `test_same_name_in_another_folder_is_kept`: two entries.
- `test_relative_and_absolute_paths_are_one_file`: use `monkeypatch.chdir`.
- `test_failed_embedding_keeps_earlier_version`: reopen with `FailingEmbeddings`, add an edited version, expect `EmbeddingError`; the first version's chunks remain.
- `test_remove`: only the given document goes.
- `test_large_library_is_read_completely`: one document of 1,100 chunks; `chunks()` has 1,100 in order.
- `test_library_in_use`: a second `QdrantLibrary` on an open folder raises `VectorStoreError` matching `in use`.
- `test_unreachable_server`: `http://localhost:1` raises `VectorStoreError` matching the address.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_qdrant_library.py -v`
Expected: import error

- [ ] **Step 3: Implement `QdrantLibrary`**

- A location starting with `http://` or `https://` is a server URL; anything else is a folder.
- Call `collection_exists` in the constructor so an unreachable server fails there. Create the collection on the first `add`, sized from the first vector.
- Point IDs are `uuid5(NAMESPACE_URL, chunk.id)`. The payload also stores the chunk's position, for ordering.
- `add`, in this order: embed everything; upsert the new points; then delete points whose document ID or path matches and whose ID is not one of the new ones. A failure at any step leaves a searchable version.
- Read with `scroll`, following its offset until it is `None`.

- [ ] **Step 4: Verify they pass**, using the Step 2 command

- [ ] **Step 5: Commit** as `save ingested files in qdrant`

---

### Task 3: Search and look up files

**Files:**
- Create: `src/lectra/services/library.py`
- Test: `tests/unit/test_library.py`

**Interfaces:**
- Consumes: `Retriever`, `LibraryEntry`, `RetrievalStrategy`, `BM25Retriever`, `HybridRetriever`
- Produces:
  - `Library(Protocol)`: `Retriever` plus `chunks()` and `entries()`, as in Task 2
  - `build_search(library: Library, strategy: RetrievalStrategy) -> Retriever`, raising `RetrievalError` when the library is empty
  - `find_entry(entries: list[LibraryEntry], target: str) -> LibraryEntry`, raising `RetrievalError` when nothing or several match

`RetrievalError` messages: `No files added yet. Add one with: lectra add <file>`; `<target> has not been added.`; and for several matches, `Several files are named <target>. Use the full path:` followed by the paths, one per line.

- [ ] **Step 1: Write the failing tests** using a small in-memory fake `Library`

- `test_dense_search_uses_the_library`, `test_bm25_search_matches_words`, `test_hybrid_combines_both`: hybrid's results include one chunk only dense found and one only BM25 found.
- `test_unknown_words_still_return_dense_results`: hybrid for a word in no chunk gives the dense order.
- `test_empty_library_explains_what_to_do`: every strategy raises, matching `lectra add`.
- `test_find_by_name`, `test_find_by_path`, `test_find_by_relative_path`.
- `test_unknown_file`, and `test_ambiguous_name_lists_paths`: both paths appear in the message.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_library.py -v`
Expected: import error

- [ ] **Step 3: Implement both functions.** Try an exact name first, then the resolved path.

- [ ] **Step 4: Verify they pass**, using the Step 2 command

- [ ] **Step 5: Commit** as `search saved files`

---

### Task 4: The `lectra` command

**Files:**
- Create: `src/lectra/cli.py`
- Modify: `pyproject.toml`: add `[project.scripts]` with `lectra = "lectra.cli:main"`
- Modify: `README.md`: a short usage section
- Test: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: everything above, `DocumentIngestor` and both parsers
- Produces: `run(argv: list[str], *, location: str, embeddings: Embeddings) -> int`, returning the exit code; `main() -> None`, which supplies the real location and `OllamaEmbeddingProvider`; and `preview(text: str, query: str) -> str`

Output follows the spec's example. Pages read `page 14` or `pages 3-4`, and are left out for text files. Errors go to stderr.

- [ ] **Step 1: Write the failing tests** using `capsys`, `tmp_path` and `WordEmbeddings`

- `test_add_then_search`: add a slide PDF and a text file in one `run`, search in another; the output has the file name, `page 1` and the passage.
- `test_add_reports_pages_without_text`: `No text on pages 2.`
- `test_add_continues_after_a_bad_file`: a missing file, then a good one: exit 1, the message is on stderr, and the good file is listed.
- `test_kind_override`: `--kind prose` on a slide PDF is listed as `prose`.
- `test_list`, and `test_list_when_empty`: exit 0 and the `lectra add` hint.
- `test_remove_keeps_the_file_on_disk`.
- `test_search_strategy`: with `--strategy bm25`, a word in no file prints `No matches.` and exits 0.
- `test_errors_are_one_line`: searching an empty library, removing an unknown file, and `FailingEmbeddings`: exit 1, one stderr line, no traceback.
- `test_preview_is_short_and_on_one_line`: at most 300 characters, no newlines, and unchanged when the text is short.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_cli.py -v`
Expected: import error

- [ ] **Step 3: Implement everything except `preview`**

- [ ] **Step 4: Human contribution**

Leave `TODO(human)` in `preview` and ask the user to choose which part of a long passage to show: its start, or the part around the words they searched for. Continue when they have written it or asked for it to be written.

- [ ] **Step 5: Verify they pass**, using the Step 2 command

- [ ] **Step 6: Install the command and check it for real**

Run `uv sync`. Then, with `LECTRA_QDRANT` set to a temporary folder and Ollama running, add `../README.md` and one generated slide PDF, search them, list them, and remove one, each as a separate `uv run lectra` command.
Expected: correct file and page, exit code 0, nothing on stderr

- [ ] **Step 7: Run the whole suite**

Run: `uv run pytest`
Expected: all pass

- [ ] **Step 8: Commit** as `add lectra command`
