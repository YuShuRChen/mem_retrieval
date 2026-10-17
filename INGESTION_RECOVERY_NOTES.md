# Ingestion Recovery Notes

This file records general recovery behavior added while completing the
four-pass v6 ingestion corpora. These rules correct representation and
transport artifacts; they do not relax semantic validation or special-case
benchmark answers.

## Implemented without prompt changes

### Token-truncated empty extractions

When a provider reports an output-token limit, extraction may retain completed
non-memory labels only if the `concepts` array was fully decoded and explicitly
empty. Every retained label must still pass normal evidence grounding. Partial
concepts and incomplete labels are never reconstructed.

### LongMemEval export suffixes

LongMemEval turns are explicitly marked with the source format
`longmemeval_export_v1`. Within that scope only, evidence matching ignores a
documented suffix at the end of a turn:

- `1 / 1`
- `지금 번역하기`
- the observed `CopyCopy HTMLRead Aloud ... Stop ... chars | ... words`
  controls following that marker

The generic matcher remains strict. In ordinary text, `vitamin B` does not
ground in `vitamin B12 / 100`, `H` does not ground in `H0 / 10`, and
`transaction` does not ground in `transaction1 / 1`.

### Rendered Markdown evidence

Evidence matching also builds a lossless display view that removes backslashes
used solely to escape Markdown punctuation and collapses whitespace. A match is
mapped back to one contiguous span in the original source, and that original
span is stored as canonical evidence. No words or punctuation may be skipped.

### Literal ellipses

Whitespace-normalized matching preserves literal `...` and `…` characters.
They match only when the same ellipsis occurs in the source; they never act as
wildcards for omitted text.

### Fill-in-the-blank placeholders

Runs of underscores used as blanks may differ in width between the source and
the model's evidence quote. Evidence matching treats recognized blank runs as
equivalent only when all surrounding rendered text remains contiguous and
exact. Single underscores stay strict, and underscore runs inside identifiers
such as `foo__bar` are not placeholders.

If a grounded non-memory label and a concept cover the exact same source span,
the non-memory classification controls that span. Concepts grounded to other
spans in the same turn remain eligible. This prevents a one-off grammar prompt
from becoming a memory merely because the model also described the exercise.

### Structured assistant-list aggregates

Pass 2 still rejects evidence that joins nonadjacent list items with an
ellipsis. If ordinary evidence-only repair reports that such an aggregate is
unsupported, and the current assistant source contains at least three
explicitly marked list-item lines, one recovery call may replace the aggregate
with separate retrieval anchors. Every replacement is revalidated as one
exact contiguous span inside a single marked list item.

Recovery follows the normal Pass 2 compactness policy: it asks for only
independently useful or distinctive entries rather than an exhaustive outline.
There is no new numerical candidate cap, and Python does not truncate valid
replacements. The original type and 5W+Extra category are inherited; content
is derived from the exact grounded entry with only its structural list marker
removed, so recovery cannot invent an abstraction. This behavior is generic
and is not keyed to benchmark cases or list content.

## Synthetic no-response placeholder

One observed Qwen interaction contains an explicit synthetic placeholder such
as `(I did not generate a response here...)`. Earlier attempts extracted the
preceding real message, which the validator correctly rejected as previous
context leakage. A later generic recovery attempt completed the interaction as
empty, and that successful empty result remains reusable. No placeholder text
or benchmark case is special-cased in the implementation.

## Money-range correction

Case `b759caee` exposed an upstream deterministic parsing error rather than a
true Pass 4 conflict. In a range such as `$4,500 - $5,500`, the separator was
previously interpreted as a unary negative sign on the second endpoint. Money
extraction now treats a same-line hyphen directly between two monetary amounts
as range punctuation while preserving genuine negatives such as `-$500` and
`$500 and -$300`. Pass 4 remains closed-set strict.

## Gemma continuation status

The latest Gemma scan reported 89 terminal cases largely from cached failure
envelopes created under the preceding extraction-recovery policy. Those are
real historical failures, but they were not freshly regenerated in that scan.
Completed successes remain reusable; failed and partial envelopes are
invalidated by the new matcher/recovery policy and will receive a fresh attempt
on the next launch. Their success is not assumed until that continuation runs.
