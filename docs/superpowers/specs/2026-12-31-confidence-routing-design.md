# Confidence-based retrieval design

Status: approved 2026-12-31

## Intent

Choose between meaning-based (dense) and keyword (BM25) search with a formula instead
of a model. It is the first step of the "maths before models" priority.

## What we measured

On the 60 benchmark questions and 10 chunks, with `nomic-embed-text`:

| Method | Top-1 | Recall@3 | MRR |
|---|---|---|---|
| Laya routing | 50/60 | 0.975 | 0.900 |
| Always hybrid | 53/60 | 0.975 | 0.931 |
| Confidence check, cutoff 0.02 | 56/60 | 0.983 | 0.958 |
| Best strategy per question | 57/60 | | |

The 56 is optimistic, because the pattern was found on these questions. Tuning on part
of them and scoring on the rest gave about 54.7. That came from a one-off analysis
(repeated 5-fold splits) whose script was not kept. The gain over hybrid is one to three
questions, which is too few to be proof.

## The rule

1. Run dense search. The margin is its best score minus its second-best score.
2. If the margin is at least the cutoff, return the dense results.
3. Otherwise run keyword search and return its results, unless its best score is zero.
   Zero means no words matched, so return the dense results.

With fewer than two dense results there is no margin, so return the dense results.
The rule compares two results even when the caller asks for one.

The cutoff defaults to 0.02 and can be changed. It is specific to the embedding model
and probably to the number of chunks: more chunks mean more near-ties.

## Shape

`ConfidenceRetriever` takes a dense retriever, a keyword retriever and a cutoff, and is
itself a `Retriever`. It is not a `QueryRouter`, because a router sees only the question
and this rule needs search scores.

## Fair test

- Add 30 new questions as a separate list, six for each existing question type. They are
  written and committed before the rule is run on them, and the cutoff stays at 0.02.
- `scripts/benchmark_confidence.py` compares dense, keyword, hybrid and the confidence
  check on the old and new questions separately. It lists every question the rule fixes
  or breaks against hybrid. Laya is included only with `--laya`, since it is slow to load.
- The rule passes if, on the new questions, it fixes at least three more than it breaks
  against hybrid and its recall@3 is no lower.

Passing means it is worth testing on real notes, not that it is proven. Hybrid stays the
recommended choice until the rule also wins there. If it fails, we keep the result and
use hybrid.

## Goals and non-goals

- Goal: a deterministic rule, judged fairly against always using hybrid.
- Not included: telemetry, removing Laya, tuning the cutoff automatically, or a corpus
  built from real notes.
- It must not be called an improvement on the strength of the original 60 questions.

## Approaches

1. **Confidence check (chosen).** Uses how the search went. Needs a cutoff.
2. **Question-only formula.** About 54.4 on held-back questions using the share of known
   words. Three similar formulas scored below hybrid.
3. **Always hybrid.** 53 with nothing to tune. Kept as the score to beat.

After switching, returning the keyword list scored the same as blending it with hybrid
results, so the simpler version was chosen.

## Testing

Unit tests with fake retrievers: clear margin, near-tie, margin exactly at the cutoff,
no matching keywords, one or no dense results, and a caller asking for one result.

## Left to the builder

File layout and names not given above.

## Result

**Verdict: FAIL.** Hybrid stays the recommended choice. The cutoff was not changed after
the new questions were run.

Original 60 questions, where the pattern was found:

| Method | Top-1 | Recall@3 | MRR |
|---|---|---|---|
| Dense | 52/60 | 0.967 | 0.911 |
| Keyword | 46/60 | 0.942 | 0.847 |
| Hybrid | 53/60 | 0.975 | 0.931 |
| Confidence | 56/60 | 0.983 | 0.958 |
| Laya | 50/60 | 0.975 | 0.900 |

31 new questions, 30 written by Claude and one by the user:

| Method | Top-1 | Recall@3 | MRR |
|---|---|---|---|
| Dense | 27/31 | 0.968 | 0.919 |
| Keyword | 18/31 | 0.839 | 0.710 |
| Hybrid | 26/31 | 0.935 | 0.887 |
| Confidence | 26/31 | 0.968 | 0.898 |
| Laya | 23/31 | 0.903 | 0.812 |

Against hybrid, the rule fixed 4 and broke 1 of the original questions, and fixed 1 and
broke 1 of the new ones. The required net gain on the new questions was 3.

Compared with dense alone, switching to keywords fixed 4 and broke none of the original
questions, but fixed 1 and broke 2 of the new ones. Dense and hybrid are too close to
separate: each gets 79 of all 91 questions. Hybrid stays the default because that was
agreed beforehand, not because it was shown to be better than dense.

Laya scored below always using hybrid on both sets. These questions have now been seen,
so any later rule needs fresh ones.
