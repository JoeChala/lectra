# Confidence Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic rule that switches from dense to keyword search on near-ties, and test it fairly against always using hybrid.

**Architecture:** `ConfidenceRetriever` wraps two `Retriever`s and is one itself, so the existing `evaluate()` scores it unchanged. New questions are committed before the rule is run on them, and a separate script does the comparison.

**Tech Stack:** Python 3.12, pytest, Ollama with `nomic-embed-text` for the comparison

**Spec:** `docs/superpowers/specs/2026-12-31-confidence-routing-design.md`

## Global Constraints

- Work on branch `feature/confidence-routing`. Leave the uncommitted edit to `backend/scripts/benchmark_routing_oracle.py` out of every commit.
- Run commands from `backend/`. Before each commit, run `uv run ruff format` and `uv run ruff check` on the changed files, and `uv run pyrefly check`.
- The cutoff is 0.02 and does not change after the new questions are run.
- Never describe the rule as an improvement based on the original 60 questions.
- Unit tests use fake retrievers and need neither Ollama nor Laya.

## Review Focus

- Keyword search finds no matching words: dense results are kept (Task 1).
- The caller asks for one result: the rule still compares two (Task 1).
- The dense retriever returns one or no results: they are returned without an error (Task 1).
- A new question names a chunk ID that does not exist: a test catches it (Task 2).
- Ollama is not running: the script says so, without a traceback (Task 3).

---

### Task 1: The confidence rule

**Files:**
- Create: `src/lectra/services/confidence_retriever.py`
- Test: `tests/unit/test_confidence_retriever.py`

**Interfaces:**
- Consumes: the `Retriever` protocol
- Produces: `DEFAULT_MIN_MARGIN = 0.02` and `ConfidenceRetriever(dense: Retriever, keyword: Retriever, *, min_margin: float = DEFAULT_MIN_MARGIN)` with `retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]`

- [ ] **Step 1: Create the branch and commit the spec and plan**

Run: `git switch -c feature/confidence-routing`, then commit `docs` as `add confidence routing design and plan`.

- [ ] **Step 2: Write the failing tests**

The fake retriever returns `results[:top_k]` and records each `top_k` it receives. Use `min_margin=0.25` with scores that floats hold exactly.

| Test | Dense scores | Keyword scores | `top_k` | Expected |
|---|---|---|---|---|
| `test_clear_margin_keeps_dense` | 1.0, 0.5 | 3.0, 1.0 | 2 | dense; keyword never called |
| `test_near_tie_uses_keyword` | 0.625, 0.5 | 3.0, 1.0 | 2 | keyword |
| `test_margin_at_cutoff_keeps_dense` | 0.75, 0.5 | 3.0, 1.0 | 2 | dense |
| `test_no_matching_words_keeps_dense` | 0.625, 0.5 | 0.0, 0.0 | 2 | dense |
| `test_no_keyword_results_keeps_dense` | 0.625, 0.5 | none | 2 | dense |
| `test_fewer_than_two_dense_results_are_returned` | 1.0, then none | 3.0 | 2 | dense, both cases |
| `test_single_result_still_compares_two` | 0.625, 0.5 | 3.0, 1.0 | 1 | first keyword result only |
| `test_single_result_is_trimmed` | 1.0, 0.5 | 3.0, 1.0 | 1 | first dense result only |

- [ ] **Step 3: Verify they fail**

Run: `uv run pytest tests/unit/test_confidence_retriever.py -v`
Expected: import error

- [ ] **Step 4: Implement `ConfidenceRetriever`**

Ask dense for `max(top_k, 2)` results and trim to `top_k` when returning them.

- [ ] **Step 5: Verify they pass**, using the Step 3 command

- [ ] **Step 6: Commit** as `add confidence retriever`

---

### Task 2: New questions

**Files:**
- Create: `src/lectra/evaluation/confidence_cases.py`
- Test: `tests/unit/test_confidence_cases.py`

**Interfaces:**
- Consumes: `RetrievalCase`, `ALL_RETRIEVAL_CASES`, `BENCHMARK_CHUNKS`
- Produces: `NEW_RETRIEVAL_CASES: list[RetrievalCase]`

- [ ] **Step 1: Write the failing tests**

- `test_questions_are_new`: no query, compared in lowercase with whitespace collapsed, repeats another new one or appears in `ALL_RETRIEVAL_CASES`.
- `test_every_type_is_covered`: each of `conceptual`, `confusable`, `exact_terminology`, `paraphrase` and `terminology_mismatch` has at least 6.
- `test_relevant_chunks_exist`: every case names at least one chunk, and all of them are in `BENCHMARK_CHUNKS`.

- [ ] **Step 2: Verify they fail**

Run: `uv run pytest tests/unit/test_confidence_cases.py -v`
Expected: import error

- [ ] **Step 3: Write 30 questions**, six per type, covering all 10 chunks

Judge relevance from the chunk text alone. Do not run any retriever on them.

- [ ] **Step 4: Human contribution**

Add a `TODO(human)` at the end of the list and ask the user for two or three questions in their own words. Continue when they have added some or chosen to skip.

- [ ] **Step 5: Verify they pass**, using the Step 2 command

- [ ] **Step 6: Commit** as `add unseen retrieval questions`

This commit must come before Task 3 runs anything.

---

### Task 3: The comparison

**Files:**
- Create: `scripts/benchmark_confidence.py`

**Interfaces:**
- Consumes: `ConfidenceRetriever`, `NEW_RETRIEVAL_CASES`, `ALL_RETRIEVAL_CASES`, `evaluate`

- [ ] **Step 1: Write the script**

For the original questions, then the new ones, print top-1, recall@3 and MRR for dense, keyword, hybrid and confidence. Then list each question the rule fixes or breaks against hybrid on top-1. `--laya` adds Laya routing, imported only when requested. `ConnectionError` from Ollama exits with a one-line message.

Finish with the verdict on the new questions: `PASS` when fixed minus broken is at least 3 and confidence recall@3 is not below hybrid's, otherwise `FAIL`.

- [ ] **Step 2: Check it against the known results**

Run: `uv run python scripts/benchmark_confidence.py --laya`
Expected on the original 60: dense 52, keyword 46, hybrid 53, confidence 56, Laya 50

If these match, the new-question result from the same run stands. If they do not, fix the script, not the rule.

- [ ] **Step 3: Record the outcome**

Add a `## Result` section to the spec with both tables, the fixed and broken counts, and the verdict, whichever way it went.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest`
Expected: all pass

- [ ] **Step 5: Commit** as `compare confidence retrieval with hybrid`
