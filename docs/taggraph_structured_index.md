# TagGraph structured index and graph construction

This is the maintained description of the representation and the execution boundary used by the ARR October paper revision. It is checked against the source preserved on `codex/taggraph-frozen-qa`, whose algorithm base is `a6f962c`. The frozen reference guide and profile live under `reproducibility/taggraph_frozen_qa/` on that branch.

The stored notes and ontology, the reconstructed memory graph, and the frozen evaluation's direct membership index are related structures with different responsibilities. The existence of graph edges does not mean that the frozen filter traverses or ranks those edges.

## Stored artifacts

- A Markdown note stores its generated tag header separately from its source-rendered body. Source identity maps the note back to its benchmark interaction.
- The five W categories are explicit header facets. Unprefixed tags form Extra.
- `ontology.md` stores canonical slash-separated paths, parent structure, and any recorded surface aliases. Ontology nodes identify paths independently of the header facet.
- The memory graph and evaluation indexes are reconstructed from these artifacts. A separate serialized graph file is not required by the frozen execution contract.

## Reconstructed ontology and memory graph

The implementation is in [graph.py](../src/methods/tag_graph/graph.py), [ontology.py](../src/methods/tag_graph/ontology.py), [canonical.py](../src/methods/tag_graph/canonical.py), [models.py](../src/methods/tag_graph/models.py), and [notes.py](../src/methods/tag_graph/notes.py). Use the frozen branch's copies when auditing the paper configuration.

| Element | Identity and responsibility |
| --- | --- |
| Canonical ontology node | Normalized path; parent edges connect successive prefixes. Adding a path creates missing ancestors. |
| Alias ontology node | Separate surface-form node with an `alias-of` edge to its canonical target. |
| Memory tag node | Resolved canonical path, without a facet prefix in its graph identity. |
| Topic node | Serialized five-W combination; details below. Extra does not determine this identifier. |
| File node | Stored note path, carrying source body, date/turn fields, and Extra-tag metadata. |
| `tag-topic` edge | A resolved non-placeholder attached tag points to its topic. This includes resolvable Extra tags. |
| `topic-file` edge | Topic points to a note with that topic identifier. |
| `similarity` edge | Optional constructor-generated relation between topics meeting the category-overlap rule below. It is not a frozen QA ranking feature. |

Unresolved tags generate warnings and skip the corresponding graph attachment; the note itself remains present. The memory graph is a directed multigraph, so repeated edge attachments and distinct neighbors are different counting units. The graph-statistics runner preserves that distinction.

## Topic lookup key versus serialized identifier

Two implementation identities coexist:

1. `FiveWs.to_key()` produces a tuple of the five stored tag lists. This key retains list order and placeholders and is used by the builder's internal lookup.
2. `get_topic_id()` visits Who, What, When, Where, and Why in fixed category order. It sorts each category's nonempty values, omits `n/a`, joins retained values into the identifier, and uses `topic:none` if nothing remains. It does not explicitly deduplicate repeated nonempty values.

Consequently, reordered lists can have different internal keys but the same graph-node identifier. NetworkX coalesces nodes with the same identifier. Topic counts follow the graph that was actually constructed, not the number of lookup keys. Describing topic identity solely as an ordered tuple, or solely as mathematical tag sets, loses part of this behavior.

Extra is excluded from both five-W identities. Nevertheless, Extra tags participate in the builder's tag-to-topic edge loop and remain file attributes. For two notes with the same topic and different Extra labels, a graph path from one Extra tag through the shared topic can reach both files. The frozen direct membership index does not inherit that reachability: it retains explicit note attachments instead.

All graphs and identifiers are scoped to a case. Equal path/topic strings in separate histories do not merge their notes.

## Topic-similarity construction

`GraphEngine.link_similar_topics(threshold=3)` compares the five W categories of each topic pair. It removes paths containing `system/`, skips empty and placeholder-only categories, and counts categories whose remaining sets intersect. At least three matching categories cause a stored `similarity` edge, with the count and shared values recorded. Edge direction follows the pair's iteration order; stored adjacency is not automatically symmetric.

This describes a graph-construction capability. The frozen native S-cleaned filter/ranker does not traverse these similarity edges, compute PageRank/centrality, or add a global topology score.

## Frozen evaluation index

The executed evaluation path is distinct from `TagGraph.query()` / `GraphEngine.search()`:

1. Load individual notes with their source identities.
2. [build_session_features()](../src/methods/tag_graph/retrieval/features.py) parses only each header for tag paths and keeps body features separate. Its historical name also supports note units; frozen admission here is note-level.
3. [build_tag_nodes()](../src/methods/tag_graph/retrieval/tag_candidates.py) builds faceted path/prefix nodes. `exact_session_ids` records units explicitly carrying that path; `descendant_session_ids` records units carrying that prefix or a descendant. These historical field names hold note IDs in the frozen note-level configuration.
4. Lexical and dense matching produce candidate note IDs from these memberships. Model-specific gates and recovery rules are specified in the [candidate filtering and recovery contract](taggraph_candidate_filtering.md).
5. [Ranking and packing](taggraph_ranking_and_packing.md) consume the saved candidate IDs and note features. They do not call the general graph-search API.

For example, an attached `what:activity/outdoor/hiking` produces prefix entries for `what:activity`, `what:activity/outdoor`, and the full path. A parent prefix may have descendant members and no exact members. Dense independent-level text preserves the facet, yielding `what: activity`, `what: outdoor`, and `what: hiking`. A full-path representation is a separate encoding condition.

These memberships are derived from the literal stored headers and declared matching normalization. The frozen path does not automatically traverse ontology aliases or replace direct note membership with all files reachable through a shared topic. Recording prefixes also does not itself activate an additional parent/child/sibling expansion stage.

## Verification and scientific interpretation

An offline check of the actual frozen constructors on three synthetic notes verifies:

- Different ordered keys can produce one sorted topic identifier.
- Resolvable Extra tags receive graph edges, while direct Extra membership stays note-specific.
- Prefix nodes distinguish exact and descendant membership.
- Ontology aliases are separate from canonical nodes.
- The three-category overlap rule produces a topic-similarity edge.

These are construction checks with no model execution or new benchmark measurement. The existing statistics study already reconstructs the production `GraphEngine`, so this clarification does not alter saved graph counts. The saved hierarchy, ancestor, and flat-filter studies are external research reports in the development checkout. Their numerical evidence and interpretation boundaries are unchanged; they are not new measurements from these construction checks.

The paper's main Method section defines the representation, nodes/edges, and exact-membership relation needed to understand its claims. The appendix expands identifier serialization, aliases, similarity construction, and edge cases. Important mechanisms belong in the main text even when their complete implementation is supplied in the appendix.
