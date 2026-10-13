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

## Deferred case class

One observed Qwen interaction contains an explicit synthetic placeholder such
as `(I did not generate a response here...)`. The model repeatedly extracts
the preceding real message, and the validator correctly rejects it as previous
context leakage. No placeholder-specific recovery has been added yet.

## Closed-set conflict

Case `b759caee` remains a documented terminal conflict. Pass 3 proposed the same
path for `$4500` and `-$4500`, while Pass 4 is restricted to its supplied
closed set and therefore cannot preserve the opposing financial directions.
A principled future correction belongs in general structured-fact mapping:
signed quantities or inflow/outflow polarity must produce distinct proposed
paths before Pass 4. Pass 4 should not invent a case-specific path or merge the
two facts merely to force success.

## Gemma continuation status

The latest Gemma scan reported 89 terminal cases largely from cached failure
envelopes created under the preceding extraction-recovery policy. Those are
real historical failures, but they were not freshly regenerated in that scan.
Completed successes remain reusable; failed and partial envelopes are
invalidated by the new matcher/recovery policy and will receive a fresh attempt
on the next launch. Their success is not assumed until that continuation runs.
