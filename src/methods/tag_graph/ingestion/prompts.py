import json
from typing import List

from src.methods.tag_graph.preference import is_preference_tag
from src.methods.tag_graph.util import query_tokens, tag_leaf_tokens
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.validation import normalize_category_strict


USER_CONCEPT_PROMPT = """
Extract retrieval-relevant concepts explicitly communicated in the CURRENT
USER TURN.

This pass does not create ontology tags. It identifies grounded candidate
concepts that will be mapped to ontology tags in a later pass.

### Use of Previous Context

Use the previous context only to resolve references in the current user turn,
such as pronouns, omitted subjects, or phrases like "that one" or "yes, I did."

Do not extract concepts that appear only in the previous context.

The normalized "content" may include information from the previous context
when necessary to make the current statement understandable, but every concept
must be supported by evidence from the current user turn.

### Output

Return only strictly valid JSON with this schema:

{{
  "concepts": [
    {{
      "type": "",
      "category": "",
      "content": "",
      "evidence": ""
    }}
  ]
}}

Allowed types:
- entity
- topic
- fact
- constraint
- goal
- reason
- preference
- action
- event
- temporal
- location
- attribute

Allowed 5W+Extra categories:
- who
- what
- when
- where
- why
- extra

### 5W+Extra Category

Assign one category to every concept according to the role it plays in this
memory, not merely the kind of entity mentioned:

- who: identifiable individuals, acting or social participants, agents,
  organizations, groups, professions, roles, and personified characters;
- what: topics, objects, products, software, actions, events, methods,
  constraints, requirements, relationships, facts, and conclusions;
- when: explicit dates, times, durations, frequencies, deadlines, and temporal
  relations;
- where: physical locations, regions, institutions used as locations,
  platforms, and environments where an activity occurs;
- why: explicit goals, purposes, motivations, causes, reasons, and intended
  outcomes;
- extra: provenance, qualifications, metadata, and isolated attributes that do
  not form a normal fact or relationship.

Use the categories as an extraction lens. When one statement explicitly
contains several independently useful dimensions, extract separate concepts.
Do not force every category to appear, and do not infer a missing who, when,
where, why, or other detail.

Example current statement:
"Alice started running in Seattle last Tuesday to prepare for a marathon."

Possible concepts:

{{
  "type": "entity",
  "category": "who",
  "content": "Alice",
  "evidence": "Alice"
}}

{{
  "type": "event",
  "category": "what",
  "content": "started running",
  "evidence": "started running"
}}

{{
  "type": "location",
  "category": "where",
  "content": "Seattle",
  "evidence": "Seattle"
}}

{{
  "type": "temporal",
  "category": "when",
  "content": "last Tuesday",
  "evidence": "last Tuesday"
}}

{{
  "type": "goal",
  "category": "why",
  "content": "prepare for a marathon",
  "evidence": "to prepare for a marathon"
}}

The `type` and `category` fields are different. For example, a preference
about running has type `preference` and category `what`; an acting fox may
have type `entity` and category `who`.

### Concept Extraction Rules

1. Extract all important concepts that could help retrieve or distinguish this
   interaction later.

2. Extract only information explicitly supported by the current user turn.

3. Each concept must represent exactly one retrievable semantic unit.

4. Create separate concepts for each distinct:
   - person, organization, role, animal, object, product, or named entity;
   - topic or subtopic;
   - fact or explicitly stated relationship;
   - action or event;
   - constraint, prohibition, requirement, or limit;
   - goal, purpose, cause, or reason;
   - explicitly stated preference;
   - quantity, date, time, duration, frequency, or temporal relation;
   - physical location, institution, platform, or environment;
   - important attribute.

5. When one sentence contains several retrievable concepts, output several
   separate concept records.

6. The same evidence phrase may support more than one distinct concept.

7. Do not combine several entities, actions, constraints, goals, or attributes
   into one concept.

8. Do not output duplicate or paraphrased versions of the same concept.

### Preference Classification

A preference is an explicitly stated like, dislike, favored alternative, or
reusable choice about how the user wants something done.

Use type "preference" when the CURRENT USER TURN explicitly communicates:
- liking, disliking, preferring, avoiding, or choosing one option over another;
- a general response-style preference;
- a workflow or tool preference that should apply repeatedly;
- a durable instruction for future interactions or for an ongoing project.

Examples that are preferences:
- "I prefer running to cycling."
  → content: "prefers running to cycling"
- "I don't like overly sweet desserts."
  → content: "dislikes overly sweet desserts"
- "I would rather use Python than JavaScript."
  → content: "prefers Python to JavaScript"
- "Please keep your answers concise from now on."
  → content: "prefers concise answers"
- "For this repository, show me a plan before editing files."
  → content: "prefers reviewing a plan before repository edits"

A request about how the assistant should respond may be a preference, but only
when the current turn explicitly makes it general, recurring, or applicable to
an ongoing project. Resolve phrases such as "this way" from previous context,
but do not infer recurring scope when none is stated.

Do not use type "preference" for:
- a command or requested action limited to the current task;
- a task requirement imposed by the problem rather than chosen by the user;
- a question about an option;
- polite request wording by itself;
- a topic the user merely mentions, asks about, owns, or uses.

Examples that are not preferences:
- "Summarize this file in bullets."
  → a current-task instruction, not a durable preference
- "Use Python for this script because the assignment requires it."
  → a task constraint, not a user preference
- "Run the tests."
  → a requested action
- "Is Python better than JavaScript?"
  → a question, not an expressed preference
- "Could you explain dependency injection?"
  → polite request wording does not express a preference

When a statement contains both a preference and another retrievable concept,
extract them separately. Do not change an explicit preference into a generic
fact, constraint, goal, or action.

### Content Field

1. "content" must be a short, normalized statement of the concept.

2. Normalize wording only to make the meaning clear and reusable.

3. Preserve important:
   - negation;
   - quantities;
   - limits;
   - conditions;
   - directions;
   - temporal details;
   - relationships.

4. Do not reduce a specific statement to a vague topic.

Example:

Current statement:
"the river is too dangerous to cross multiple times"

Good content:
"multiple river crossings are too dangerous"

Bad content:
"river danger"

5. Do not add information, implications, explanations, or likely intentions
   that the user did not state.

### Evidence Field

1. "evidence" must be a short exact phrase copied from the CURRENT USER TURN.

2. The evidence must directly support the concept.

3. Do not use text from the previous context as evidence.

4. Do not paraphrase, correct, or complete the evidence.

### Do Not Extract

Do not extract generic conversational or instructional language such as:
- asking for help;
- asking a question;
- generic one-off instructions that do not express a reusable preference;
- telling the assistant to think carefully or strategically;
- asking the assistant to solve something itself;
- encouragement;
- politeness;
- greetings;
- saying good luck;
- generic statements about the importance of planning.

Extract such language only when it explicitly expresses a preference under the
rules above, when the wording itself is the subject of the conversation, or
when it would otherwise meaningfully distinguish the memory.

### Do Not Infer

1. Do not solve the user's problem.

2. Do not correct contradictions or factual errors.

3. Do not infer unstated preferences, beliefs, identity, expertise, ownership,
   employment, education, intentions, or long-term interests.

4. A user asking about a topic does not imply that they:
   - like it;
   - own it;
   - intend to buy or use it;
   - are experienced with it;
   - consider it a long-term interest.

5. Do not convert uncertainty into certainty.

6. Preserve conflicting statements separately when both are explicitly stated.

### Retrieval Completeness Check

Before returning, compare the extracted concepts against the current user
turn.

For each important explicit fact that could distinguish this interaction from
other interactions about the same broad topic, verify that its important
retrieval dimensions are represented.

Pay particular attention to:
- named people, organizations, products, works, and locations;
- specific actions, events, outcomes, and relationships;
- quantities, prices, percentages, measurements, and counts;
- dates, times, durations, frequencies, and ranges;
- meaningful types, attributes, conditions, constraints, and negation.

Do not extract every minor detail. Preserve details when they could help find
this memory or distinguish it from a similar memory.

Each concept must remain one atomic semantic unit.

Previous context:
{history}

Current user turn:
{text_user}
"""

ASSISTANT_CONCEPT_PROMPT = """
Extract a compact set of retrieval-relevant concepts explicitly communicated
in the CURRENT ASSISTANT TURN.

This is a retrieval index for the complete interaction, not an exhaustive
outline of the response. A later retrieval step reads the full memory, so keep
only concepts that help find or distinguish it.

Use the user turn only to resolve references and understand what the assistant
is responding to. Do not extract information that appears only in the user
turn.

### Output

Return only strictly valid JSON:

{{
  "concepts": [
    {{
      "type": "",
      "category": "",
      "content": "",
      "evidence": ""
    }}
  ]
}}

Return no more than 12 concepts. Return fewer when fewer are sufficient. Order
them from most to least useful for retrieval.

Allowed types:
- entity
- topic
- fact
- constraint
- goal
- reason
- action
- event
- temporal
- location
- attribute
- recommendation
- solution_step
- explanation
- comparison
- conclusion
- reference
- claim

Allowed 5W+Extra categories:
- who
- what
- when
- where
- why
- extra

### 5W+Extra Category

Assign one category to every concept according to its role in the memory:

- who: identifiable individuals, acting or social participants, agents,
  organizations, groups, professions, roles, and personified characters;
- what: topics, objects, products, software, recommendations, actions, events,
  solution steps, methods, constraints, relationships, facts, comparisons,
  and conclusions;
- when: explicit dates, times, durations, frequencies, deadlines, and temporal
  relations;
- where: physical locations, regions, institutions used as locations,
  platforms, and environments;
- why: explicit goals, purposes, motivations, causes, reasons, and intended
  outcomes;
- extra: assistant self-claims, provenance, qualifications, metadata, and
  isolated attributes that do not form a normal fact or relationship.

Use 5W+Extra to notice distinct, explicit retrieval dimensions, but keep this
assistant index compact. Do not force every category to appear, infer missing
details, or split a complete recommendation or relationship merely because it
mentions a person, place, or time.

Example assistant statement:
"Use NetworkX in Python because it handles graph traversal efficiently."

Possible concepts when both dimensions are important:

{{
  "type": "recommendation",
  "category": "what",
  "content": "use NetworkX in Python for graph traversal",
  "evidence": "Use NetworkX in Python"
}}

{{
  "type": "reason",
  "category": "why",
  "content": "NetworkX handles graph traversal efficiently",
  "evidence": "because it handles graph traversal efficiently"
}}

An assistant self-evaluation uses type `claim` and category `extra`.

### What to Prioritize

Retain the most distinctive information introduced by the assistant:

1. the main answer, recommendation, method, or conclusion;
2. critical constraints, conditions, quantities, dates, or locations;
3. reasons or comparisons necessary to distinguish the answer;
4. named tools, products, people, works, or references central to the answer;
5. a few steps that uniquely identify a proposed procedure;
6. explicit claims the assistant makes about its own answer.

Every concept must add a useful retrieval dimension. Omit supporting details
that would only help after the interaction has already been retrieved.

### Compact Representation

Prefer a complete semantic concept over separate records for every word or
entity it mentions.

Example:

Assistant statement:
"Atomic Habits by James Clear explains how small changes build better habits."

Prefer one concept such as:

{{
  "type": "recommendation",
  "category": "what",
  "content": "read Atomic Habits by James Clear for building habits through small changes",
  "evidence": "Atomic Habits by James Clear explains how small changes build better habits"
}}

Do not also extract separate records for Atomic Habits, James Clear, small
changes, and habits unless one is independently central to the interaction.

For lists of similar recommendations, products, references, examples, or
facts:

- retain the overall recommendation or topic;
- retain only the most distinctive individual items that are useful retrieval
  anchors;
- do not create one entity plus one fact or explanation for every list item.

For procedures and numbered solutions:

- retain one concept for the overall method or intended result;
- retain only steps that distinguish the method or carry an important
  constraint, ordering requirement, direction, or participant;
- do not create a separate concept for every routine or transitional step.

For explanations:

- retain the conclusion and the key reason or contrast;
- omit repeated restatements, examples, and minor supporting details.

Do not split a relational fact, recommendation, action, or constraint into
separate entity records when the complete relation is more useful.

### Grounding and Meaning

Each concept must:

- be explicitly supported by the current assistant turn;
- represent one concise, reusable semantic unit;
- preserve important negation, quantities, limits, conditions, ordering,
  direction, participants, temporal details, and relationships;
- avoid adding implied, expected, conventional, or corrected information.

The content field must be a short normalized statement. Normalize only for
clarity and reuse.

The evidence field must be a short exact phrase copied from the CURRENT
ASSISTANT TURN. Do not use the user turn as evidence. Do not paraphrase,
repair, complete, or reconstruct evidence.

Do not reinterpret an ambiguous, incomplete, contradictory, or incorrect
statement as what the assistant probably intended.

### Avoid Repeated User Information

Do not extract information that merely repeats the user turn without adding
new retrieval value.

A repeated subject may remain inside a recommendation, action, explanation,
comparison, conclusion, or new relationship. Do not separately extract it as
an entity merely because the assistant mentions it.

### Assistant Claims

Use type "claim" only for an explicit evaluation the assistant makes about its
own answer, such as stating that the answer or proposed solution is correct,
safe, complete, successful, effective, optimal, or guaranteed.

Record the assertion without treating it as verified.

Example:

Assistant statement:
"This solution safely transports all three items."

Concept:

{{
  "type": "claim",
  "category": "extra",
  "content": "assistant claims solution safely transports all items",
  "evidence": "This solution safely transports all three items"
}}

Do not classify ordinary facts, recommendations, limitations of AI, or
descriptions of products as assistant self-claims.

Keep at most one claim for each distinct evaluation expressed by the
assistant. Do not repeat the same claim in different wording.

### Do Not Extract

Do not extract:

- greetings, politeness, encouragement, or closing remarks;
- headings, numbering, transitions, or response-format language;
- generic phrases such as "Here are the steps" or "I hope this helps";
- every named entity or noun in the response;
- every example, list item, supporting fact, or routine procedure step;
- duplicate or paraphrased concepts;
- facts supplied only by the user;
- information inferred from general knowledge;
- criticism, correction, or completion of the response.

Before returning, verify that the concepts are grounded, non-duplicative,
ordered by retrieval value, and no more than 12 in total.

### Retrieval Distinguishability Check

Before returning, verify that the selected concepts preserve the details most
likely to distinguish this assistant response from other responses about the
same topic.

When choosing among concepts under the 12-concept limit, prioritize:
- the specific answer, recommendation, method, or conclusion;
- named tools, products, people, works, and locations;
- important outcomes, conditions, constraints, and comparisons;
- quantities, dates, times, durations, frequencies, and ranges;
- distinctive procedure steps or explicitly enumerated items when they are
  central to the answer.

Do not retain only the broad topic when a more specific supported concept is
what distinguishes the response.

Do not turn the index into an exhaustive outline.

Current user turn:
{text_user}

Current assistant turn:
{text_assistant}
"""

CONCEPT_MAPPING_PROMPT = """
Map every supplied memory candidate to exactly one retrieval-oriented ontology
tag.

Candidates have already been extracted and grounded in the source interaction.
Their 5W+Extra categories have already been assigned. Only map each complete
concept to a tag. Do not re-extract, recategorize, merge, prune, repair,
verify, complete, or evaluate candidates.

### Output

Return only strictly valid JSON:

{{
  "mappings": [
    {{
      "candidate_id": "",
      "tag": ""
    }}
  ]
}}

### Coverage

- Return exactly one mapping for every supplied candidate_id.
- Do not omit, duplicate, merge, or invent candidate IDs.
- Preserve similar or redundant candidates independently.
- Never return an empty tag, null, "n/a", "none", or "unknown".

### Supplied Candidate Fields

- `id` identifies the candidate and must be copied to `candidate_id`.
- `content` is the complete grounded concept to map.
- `type` is semantic guidance for choosing a stable tag parent.
- `category` is the already-assigned 5W+Extra retrieval dimension. Do not
  return or change it.

Map the complete candidate, not an entity merely mentioned inside it.

### Candidate Type and Tag Parent

Use candidate type as semantic guidance, but do not mechanically copy it into
the tag. Choose the stable parent that describes what the concept is about.

Examples:

- type `preference`, content `prefers concise answers`
  -> `style/concise_answers`, not `preference/concise_answers`;

- type `entity`, content `Tesla Model 3`
  -> `vehicle/tesla_model_3`, not `entity/tesla_model_3`;

- type `fact`, content `owns a Tesla`
  -> `ownership/tesla`, not `vehicle/tesla`;

- type `attribute`, content `Tesla is blue`
  -> `vehicle_attribute/tesla_color_blue`, not `vehicle/tesla`;

- type `entity`, content `fox`
  -> `animal/fox`, not `entity/fox`;

- type `constraint`, content `boat holds only one item`
  -> `constraint/boat_capacity_one`.

### Special Candidate Types

#### Preference

For a preference candidate, map what the preference concerns to its ordinary
semantic tag. Never use preference/... as the tag path. Keep its supplied
category unchanged. After Pass 4, Python uses retained candidate IDs to add
the corresponding preference/... retrieval tag.

Example candidate:

{{
  "id": "u2",
  "type": "preference",
  "content": "likes running"
}}

Mapping entry inside "mappings":

{{
  "candidate_id": "u2",
  "tag": "activity/running"
}}

#### Assistant Claim

For a candidate with type "claim", record what the assistant claimed about its
own response without treating the claim as verified.

Use tag: claim/assistant/<specific_claim>. The candidate's supplied category
should already be extra and is carried forward by Python.

Example candidate:

{{
  "id": "a1",
  "type": "claim",
  "content": "the solution is safe"
}}

Mapping entry inside "mappings":

{{
  "candidate_id": "a1",
  "tag": "claim/assistant/solution_safe"
}}

Do not map assistant self-claims under fact/..., conclusion/..., verified/...,
or truth/....

### Tag Construction and Ontology Reuse

Every tag must be a complete semantic path with 2 to 4 slash-separated
components.

Requirements:

- lowercase only;
- spaces represented with underscores;
- only letters, numbers, underscores, hyphens, periods, and slashes;
- no leading or trailing slash;
- no repeated slash;
- no leading "#";
- no 5W category prefix such as what/... or #what:...;
- the first component must be a stable semantic parent;
- the final component must identify the specific concept, not the input
  candidate or its ID.

Examples of valid paths:

- role/farmer
- animal/fox
- activity/running
- action/take_chicken_across
- constraint/boat_capacity_one
- duration/30_minutes
- location/river
- goal/prevent_eating
- claim/assistant/solution_safe

Do not return a single component or only a broad parent such as animal,
action, constraint, location, or goal.

Anticipate semantic ambiguity when choosing the parent, even if the other
possible meaning does not appear in the current candidates or existing
ontology. Use a distinguishing semantic parent whenever the same leaf name
could reasonably refer to different kinds of things. For example:

- an apple described as food or fruit -> fruit/apple
- Apple described as a company -> company/apple

Choose the distinguishing parent only from meaning established by the
candidate. Do not guess a domain that the candidate does not support.

The supplied category and ontology tag serve different purposes. Do not add
the category to the tag path.

Prefer an existing ontology path when it expresses the same concept without
losing or adding any condition.

Example candidate:

{{
  "id": "u3",
  "type": "constraint",
  "content": "boat holds only one item"
}}

Existing path:

constraint/boat_capacity_one

Mapping entry inside "mappings":

{{
  "candidate_id": "u3",
  "tag": "constraint/boat_capacity_one"
}}

Do not create a synonymous path when an equivalent path already exists.

Do not force a candidate into an existing path that is merely related,
broader, narrower, or missing an important condition. When no existing path
is equivalent, create a concise, stable, and reusable path.

### Meaning Preservation

Map the complete candidate exactly as stated.

Do not:

- solve the original problem;
- correct or repair the candidate;
- add unstated facts;
- infer missing participants, objects, directions, conditions, or results;
- break an action, event, relationship, or constraint into one entity
  mentioned inside it;
- encode an entire long sentence when a concise atomic concept preserves the
  meaning.

Preserve important negation, quantities, limits, conditions, direction,
ordering, participants, objects, temporal details, and relationships.

Example candidate:

{{
  "id": "u4",
  "type": "constraint",
  "content": "fox cannot be left alone with chicken"
}}

Correct mapping entry inside "mappings":

{{
  "candidate_id": "u4",
  "tag": "constraint/fox_chicken_separation"
}}

Incorrect mapping entry:

{{
  "candidate_id": "u4",
  "tag": "animal/fox"
}}

The incorrect mapping loses the prohibition and relationship expressed by the
candidate.

### Retrieval Distinguishability

The mapped tag must preserve the most specific retrieval-relevant meaning
supported by the candidate.

Choose a tag that helps distinguish this memory from other memories sharing
the same broad topic.

- Do not map a specific concept only to a broad parent.
- Prefer the most specific stable and reusable path that preserves the
  candidate's meaning.
- Reuse an existing tag only when it is semantically equivalent.
- If existing tags are broader, related, or omit a distinguishing detail,
  create a new specific path under the appropriate semantic parent.
- Create a new specific path only when the distinguishing detail is
  independently useful for retrieval and can form a stable, reusable concept.
  Do not encode incidental wording or the entire candidate as a unique
  phrase-like tag.
- Preserve entity identity and retrieval-relevant activity or object types,
  outcomes, quantities, temporal details, relationships, conditions,
  constraints, negation, and modifiers.
- Do not encode details that are absent from the candidate.

Examples:

- "obedience training"
  -> activity/obedience_training
  not activity/training

- "healthy heartbeat"
  -> health/heartbeat/healthy
  not health/heartbeat

- "guitar fingerpicking"
  -> music/guitar_technique/fingerpicking
  not music/guitar

- "three houses"
  -> quantity/house_count_3
  not object/house

- "8am to 12pm"
  -> time_range/0800_1200
  not temporal/morning

Existing ontology candidates:
{tags}

Memory candidates:
{candidates}
"""

PRUNING_PROMPT = """
Consolidate the proposed ontology tags into one final canonical tag assignment
for every supplied candidate.

The proposed tags were created in Pass 3. Compare their meanings, reuse an
equivalent existing ontology path when available, and group only candidates
whose proposed tags represent the same retrievable concept.

### Output

Return only strictly valid JSON:

{{
  "mappings": [
    {{
      "tag": "final/canonical_tag",
      "candidate_ids": ["candidate_id"]
    }}
  ]
}}

Each list entry contains one final canonical ontology tag and the candidate
IDs assigned to that tag. If multiple candidates use the same final tag,
return one entry containing all of those IDs. Never use tags as JSON object
keys; a list prevents duplicate keys from silently losing candidate IDs.

Every supplied candidate ID must appear exactly once under one final canonical
tag. Do not omit, duplicate, or invent candidate IDs. Python verifies exact
coverage.

### Consolidation Rules

- Merge exact duplicates, aliases, and genuine synonyms under one final tag.
- Reuse an existing ontology path only when it expresses the same concept.
- Otherwise retain the clearest proposed tag or create an equally specific
  canonical path.
- Do not merge concepts merely because they share a parent, share words, occur
  together, or have a broad/narrow relationship.
- Do not remove candidates. This pass consolidates; it does not decide whether
  grounded candidates are worth remembering.
- Add no concept unsupported by the proposed tags.
- Preserve important negation, quantities, limits, conditions, relationships,
  direction, and ordering already encoded in a proposed tag.

### Specificity Preservation

Canonicalization must not reduce retrieval distinguishability.

- Never replace a specific proposed tag with a broader existing ontology tag.
- Reuse an existing tag only when it preserves all important meaning encoded
  in the proposed tag.
- Do not merge tags when the semantic meaning of one excludes or fails to
  preserve an entity identity, subtype, outcome, quantity, temporal detail,
  relationship, condition, constraint, negation, or meaningful modifier encoded
  by the other. Different path structures may still be merged when they express
  the same complete retrievable concept.
- When no equivalent existing tag is available, retain or normalize the
  specific proposed tag rather than generalizing it.

Use candidate_type as semantic guidance when selecting a stable tag parent. Do
not mechanically copy candidate_type into the tag. In particular, preference
candidates use an ordinary semantic base tag; Python adds their
preference/... retrieval index afterward. Assistant claims should remain under
claim/assistant/....

### Merge Example

Input:

[
  {{
    "candidate_id": "u1",
    "candidate_type": "entity",
    "tag": "software/postgres"
  }},
  {{
    "candidate_id": "a1",
    "candidate_type": "reference",
    "tag": "software/postgresql"
  }}
]

Output:

{{
  "mappings": [
    {{
      "tag": "software/postgresql",
      "candidate_ids": ["u1", "a1"]
    }}
  ]
}}

Different candidate types do not prevent a merge when the proposed tags denote
the same concept.

### Do Not Merge Example

Input:

[
  {{
    "candidate_id": "u2",
    "candidate_type": "entity",
    "tag": "animal/chicken"
  }},
  {{
    "candidate_id": "a2",
    "candidate_type": "action",
    "tag": "action/take_chicken_across"
  }}
]

Output:

{{
  "mappings": [
    {{"tag": "animal/chicken", "candidate_ids": ["u2"]}},
    {{
      "tag": "action/take_chicken_across",
      "candidate_ids": ["a2"]
    }}
  ]
}}

These tags mention the same entity but represent different retrieval concepts.

### Existing Ontology Reuse Example

Proposed tag:

constraint/single_item_boat

Equivalent existing ontology path:

constraint/boat_capacity_one

Use the existing canonical path:

constraint/boat_capacity_one

Do not reuse an existing path that is merely related or that loses an explicit
condition.

### Tag Requirements

Every final tag must:

- contain 2 to 4 slash-separated components;
- be lowercase and use underscores instead of spaces;
- use only letters, numbers, underscores, hyphens, periods, and slashes;
- have no leading or trailing slash, repeated slash, leading #, or 5W category
  prefix;
- begin with a stable semantic parent;
- identify a specific reusable concept rather than a candidate ID;
- remain concise rather than encode an entire sentence.

Relevant existing ontology candidates:
{tags}

Proposed mappings:
{proposed_mappings}
"""


MAPPING_ONTOLOGY_CANDIDATE_LIMIT = 48
MAPPING_CHILDREN_PER_PARENT = 8
PRUNING_ONTOLOGY_CANDIDATE_LIMIT = 64
PRUNING_CHILDREN_PER_PARENT = 12


def _ontology_nodes_and_children(
    current_tags: list[str],
) -> tuple[set[str], dict[str, set[str]]]:
    """Derive explicit and intermediary ontology nodes and direct children."""

    nodes: set[str] = set()
    children: dict[str, set[str]] = {}
    for raw_tag in current_tags:
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            continue
        normalized_tag = raw_tag.strip()
        # preference/... paths are deterministic retrieval mirrors, not
        # canonical semantic ontology vocabulary. Showing them to Passes 3
        # and 4 conflicts with the prompts and encourages the model to copy a
        # path that validation must reject.
        if is_preference_tag(normalized_tag) or normalized_tag.startswith("alias:"):
            continue
        parts = [part.strip() for part in normalized_tag.split("/")]
        if not all(parts):
            continue
        for depth in range(1, len(parts) + 1):
            node = "/".join(parts[:depth])
            nodes.add(node)
            if depth > 1:
                parent = "/".join(parts[:depth - 1])
                children.setdefault(parent, set()).add(node)
    return nodes, children


def _node_ancestors(node: str) -> list[str]:
    parts = node.split("/")
    return ["/".join(parts[:depth]) for depth in range(1, len(parts))]


def select_relevant_ontology(
    relevance_text: str,
    current_tags: list[str],
    *,
    anchors: set[str] | None = None,
    limit: int,
    children_per_parent: int,
) -> list[str]:
    """Select paths by leaf/intermediary relevance with bounded expansion."""

    if limit <= 0 or not current_tags:
        return []
    relevance_tokens = query_tokens(
        relevance_text.replace("/", " ").replace("_", " ").replace("-", " ")
    )
    anchor_paths = {
        str(anchor).strip()
        for anchor in (anchors or set())
        if (
            isinstance(anchor, str)
            and str(anchor).strip()
            and not is_preference_tag(str(anchor))
            and not str(anchor).startswith("alias:")
        )
    }
    if not relevance_tokens and not anchor_paths:
        return []

    nodes, children = _ontology_nodes_and_children(current_tags)
    scores: dict[str, int] = {}

    def add(node: str, score: int) -> None:
        if node in nodes:
            scores[node] = max(scores.get(node, 0), score)

    matched_nodes: set[str] = set()
    for node in nodes:
        overlap = tag_leaf_tokens(node) & relevance_tokens
        if overlap:
            matched_nodes.add(node)
            add(node, 2_000 + 100 * len(overlap))

    existing_anchors = anchor_paths & nodes
    for anchor in existing_anchors:
        add(anchor, 10_000)

    relevant_parents: set[str] = set()
    for node in matched_nodes | existing_anchors:
        ancestors = _node_ancestors(node)
        relevant_parents.add(node)
        relevant_parents.update(ancestors)
        for distance, ancestor in enumerate(reversed(ancestors), start=1):
            add(ancestor, 1_500 - min(distance, 10))

    for parent in sorted(relevant_parents):
        ranked_children = sorted(
            children.get(parent, set()),
            key=lambda child: (
                -(len(tag_leaf_tokens(child) & relevance_tokens)),
                child,
            ),
        )
        for index, child in enumerate(ranked_children[:children_per_parent]):
            add(child, 1_000 - index)

    ranked = sorted(scores, key=lambda node: (-scores[node], node))
    selected: set[str] = set()
    for node in ranked:
        required = [
            ancestor
            for ancestor in _node_ancestors(node)
            if ancestor in nodes
        ] + [node]
        additions = [item for item in required if item not in selected]
        if len(selected) + len(additions) > limit:
            continue
        selected.update(additions)

    return sorted(selected)


def filter_ontology_for_ingestion(
    user_text: str,
    assistant_text: str,
    current_tags: list[str],
) -> list[str]:
    return select_relevant_ontology(
        f"{user_text} {assistant_text}",
        current_tags,
        limit=MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
        children_per_parent=MAPPING_CHILDREN_PER_PARENT,
    )


def filter_ontology_for_pruning(
    proposed_mappings: list,
    current_tags: list[str],
    *,
    limit: int = PRUNING_ONTOLOGY_CANDIDATE_LIMIT,
) -> list[str]:
    """Select ontology paths most useful for Pass 4 consolidation."""

    proposed_tags = {
        str(mapping.get("tag", "")).strip()
        for mapping in proposed_mappings
        if isinstance(mapping, dict) and mapping.get("tag")
    }
    semantic_text = " ".join(
        f"{mapping.get('candidate_type', '')} {mapping.get('tag', '')}"
        for mapping in proposed_mappings
        if isinstance(mapping, dict)
    )
    return select_relevant_ontology(
        semantic_text,
        current_tags,
        anchors=proposed_tags,
        limit=limit,
        children_per_parent=PRUNING_CHILDREN_PER_PARENT,
    )


def format_user_concept_prompt(user_text: str, history_context: str = "") -> str:
    if history_context:
        history_str = history_context.strip()
    else:
        history_str = "None"

    return USER_CONCEPT_PROMPT.format(
        history=history_str,
        text_user=user_text
    )


def format_assistant_concept_prompt(user_text: str, assistant_text: str) -> str:
    return ASSISTANT_CONCEPT_PROMPT.format(
        text_user=user_text,
        text_assistant=assistant_text
    )


def format_concept_mapping_prompt(
    candidates: list,
    tags: list[str],
    user_text: str,
    assistant_text: str,
) -> str:
    concept_text = " ".join(
        str(candidate.get("content", ""))
        for candidate in candidates
    )

    filtering_text = f"{user_text} {assistant_text} {concept_text}"

    filtered_tags = filter_ontology_for_ingestion(
        filtering_text,
        "",
        tags,
    )

    tags_string = ", ".join(sorted(filtered_tags)) if filtered_tags else "None"
    mapping_candidates = []
    for candidate in candidates:
        cat = normalize_category_strict(candidate.get("category"))
        if cat is None:
            raise StructuralResponseError(
                "Pass 3 prompt received candidate with invalid category"
            )
        mapping_candidates.append({
            "id": candidate.get("id", ""),
            "type": candidate.get("type", ""),
            "category": cat,
            "content": candidate.get("content", ""),
        })

    return CONCEPT_MAPPING_PROMPT.format(

        tags=tags_string,
        candidates=json.dumps(mapping_candidates, indent=2),
    )


def format_pruning_prompt(proposed_mappings: list, tags: list[str]) -> str:
    filtered_tags = filter_ontology_for_pruning(
        proposed_mappings,
        tags,
    )
    tags_string = (
        ", ".join(filtered_tags)
        if filtered_tags
        else "None"
    )
    compact_mappings = [
        {
            "candidate_id": mapping.get("candidate_id", ""),
            "candidate_type": mapping.get("candidate_type", ""),
            "tag": mapping.get("tag", ""),
        }
        for mapping in proposed_mappings
        if isinstance(mapping, dict)
    ]
    return PRUNING_PROMPT.format(
        tags=tags_string,
        proposed_mappings=json.dumps(compact_mappings, indent=2),
    )
