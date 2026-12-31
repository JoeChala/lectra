# File search design

Status: approved 2026-12-31

## Intent

Add your own files once, then search them from the terminal and see the matching
passages with their file and page. This connects ingestion to retrieval and gives
Lectra its first usable form. It writes no answers.

## What it looks like

    $ lectra add week3-memory.pdf notes.txt
    Added week3-memory.pdf (slides, 24 chunks). No text on pages 7, 12.
    Added notes.txt (prose, 3 chunks).

    $ lectra search "what happens when RAM is full?"
    1. week3-memory.pdf, page 14
       Page replacement determines which page in physical memory...

    $ lectra list
    $ lectra remove week3-memory.pdf

- `add` takes one or more files and `--kind slides|prose`. If one file fails, it says
  why, continues with the rest, and exits with 1.
- `search` takes `--top-k` (default 5) and `--strategy hybrid|dense|bm25` (default
  `hybrid`).
- `list` shows each file's name, kind, chunk count and path.
- `remove` takes a name, or a path when several files share the name. It removes the
  file from Lectra only, never from disk.

## Storage

- Qdrant's file mode, in `data/qdrant` in the project, which Git ignores. No server.
- The `LECTRA_QDRANT` environment variable replaces it with another folder, or with a
  server when it starts with `http://` or `https://`.
- One collection, `lectra_chunks`, with cosine distance. Each point holds the chunk's
  text and metadata, and its document's ID, name, path, source type and kind.
- Every save uses new point IDs, so it never overwrites the earlier version.
- Chunks are embedded in batches of 64.

### Adding a file again

A saved file is identified by its full path, so adding a path again replaces what was
saved for it. If the same contents are saved under a path that no longer exists, that
entry is removed too, which covers moved and renamed files. Copies that both exist are
kept separately, as are files that only share a name.

Every chunk is embedded before anything is written, and the new version is saved before
the old one is removed. A save that fails or is stopped removes what it had written, so
the earlier version stays searchable.

## Searching

The dense retriever queries Qdrant. `BM25Retriever` is rebuilt from the saved chunks when
a search needs it. Both feed the existing `HybridRetriever`.

Two changes to existing code:

- **Embedding labels.** `nomic-embed-text` expects `search_document: ` before stored
  text and `search_query: ` before questions. `OllamaEmbeddingProvider` will add them.
  On the 91 benchmark questions this moved dense from 79 to 84 correct first results,
  and hybrid from 79 to 81. Benchmark results recorded before this change, including the
  confidence routing ones, were measured without labels.
- **No empty keyword matches.** `BM25Retriever` will stop returning chunks that score
  zero. They currently influence hybrid results when few or no words match. Dropping
  them does not change the benchmark scores.

## Errors

Each gives one clear line and exit code 1, with no traceback:

- Ollama is not running, or the embedding model is missing
- the library is already open in another process, or the server cannot be reached
- a search with nothing added yet
- a file that cannot be ingested, or a name that is unknown or ambiguous

## Limits

- One process at a time in file mode. A server removes this limit.
- Qdrant advises against file mode above 20,000 chunks.
- Changing the embedding model means deleting the folder and adding files again.

## Not included

Written answers, course or file filters, adding a whole folder, watching for changes, an
API or UI, OCR, and changing the default from hybrid. `QdrantRetriever`, which rebuilds
its collection for benchmarks, stays as it is.

It must never delete or change the user's own files.

## Approaches

1. **Local folder (chosen).** Nothing to run, and it can move to a server by changing a
   setting. One process at a time.
2. **Docker server.** Better for several processes, but must be running every time.
3. **Qdrant for keywords too.** No index to rebuild, but it replaces tested BM25 code.

## Testing

Automated tests use a temporary folder and fake embeddings, so they need neither Ollama
nor a server:

- chunks and page numbers survive closing and reopening
- adding again replaces: same file, edited file, moved file; same name elsewhere does not
- an embedding failure keeps the earlier version
- removing by name and by path, and an ambiguous name
- search with each strategy, and each error above
- embedding labels are added, and zero-score keyword results are dropped

One manual check adds a real file with Ollama and searches it from a new process.

## Left to the builder

File layout and names not given above.
