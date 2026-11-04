from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Sequence, Mapping, Tuple, Set, Dict, Any, Optional

from src.methods.tag_graph.preference import is_preference_tag
from src.methods.tag_graph.util import query_tokens, tag_leaf_tokens
from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionCapacityError,
    GroupResolutionError,
    IngestionInvariantError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.validation import normalize_category_strict
from src.methods.tag_graph.ingestion.canonical_reuse import (
    ExistingTagMatch,
    rank_existing_tag_matches,
    canonicalize_tag_root,
    _is_valid_tag_syntax,
)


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
  ],
  "non_memory_tags": [
    {{
      "tag": "",
      "evidence": ""
    }}
  ]
}}

Always return both arrays. At least one array must be non-empty.
`non_memory_tags` are temporary classification labels, not ontology tags.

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

3. Each concept must represent exactly one retrievable semantic unit. For a
   proposition, this normally means one predicate-argument relationship.
   Split multiple independently retrievable relationships. Do not split
   merely because one relationship contains coordinated objects, attributes,
   outcomes, or modifiers.

   Example:
   "Flowers represent growth and remind me to appreciate small moments."
   -> two concepts: flowers represent growth; flowers remind the speaker to
   appreciate small moments (two independent relationships).

   But: "Flowers represent growth and beauty." -> one concept (one
   relationship with two coordinated objects).

4. Create separate concepts for each independently retrievable:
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

7. Do not combine multiple independently retrievable semantic units into one
   concept, including distinct entities, actions, constraints, goals, or
   attributes. Do not split solely because the wording contains a
   conjunction. Coordinated arguments, values, outcomes, or modifiers may
   remain together when they express one independently retrievable
   relationship.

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

### Non-memory Classification Tags

Classify generic conversational or task-management spans in
`non_memory_tags`. Each tag needs a short exact evidence phrase copied from the
CURRENT USER TURN. Allowed tags are:

- `generic_greeting`;
- `request_or_question_only`;
- `politeness_or_acknowledgement`;
- `generic_encouragement`;
- `closing_or_filler`;
- `one_off_task_instruction`;
- `format_or_navigation_language`.

Use these positive classifications for the applicable source spans. They may
appear alongside real concepts when a turn contains both. A specific
sentiment, judgment, advice, support, or expectation about an identifiable
person, decision, event, work, goal, or outcome is a real concept rather than a
generic non-memory classification. Preserve what the speaker thinks or
recommends and what it concerns.

Examples:
- "Hello!" -> `generic_greeting`;
- "Could you explain this?" -> `request_or_question_only`;
- "Thanks for helping me." -> `politeness_or_acknowledgement`;
- "Good luck!" -> `generic_encouragement`;
- "Great job!" -> `generic_encouragement`;
- "You will be an awesome mom for adopting those children"
  -> belief that the person will be a good mother;
- "I am proud of you for joining the mental-health charity race"
  -> pride about joining the identified event;
- "Your worth is not defined by your weight"
  -> specific supportive belief or advice, preserving the negation.

An associated image caption is part of the current source. Extract distinctive
depicted activities, objects, people, or locations when they can help retrieve
the interaction. Do not infer that the speaker is the depicted person, owns an
object, visited a place, or performed an activity unless the current source
explicitly establishes that relationship.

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
  ],
  "non_memory_tags": [
    {{
      "tag": "",
      "evidence": ""
    }}
  ]
}}

Always return both arrays. At least one array must be non-empty. Return every
independently useful retrieval concept supported by the current turn, ordered
from most to least useful for retrieval. `non_memory_tags` are temporary
classification labels, not ontology tags.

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
  "content": "use NetworkX in Python",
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
  "type": "explanation",
  "category": "what",
  "content": "Atomic Habits by James Clear explains how small changes build better habits",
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

### Non-memory Classification Tags

Classify generic conversational or response-management spans in
`non_memory_tags`, with exact evidence copied from the CURRENT ASSISTANT TURN.
Use the same allowed tags defined for the user pass:
`generic_greeting`, `request_or_question_only`,
`politeness_or_acknowledgement`, `generic_encouragement`,
`closing_or_filler`, `one_off_task_instruction`, and
`format_or_navigation_language`.

For example, classify "Hello!" as `generic_greeting`, "I hope this helps" as
`closing_or_filler`, and "Here are the steps" as
`format_or_navigation_language`. These tags may accompany real concepts from
the same response.

Assistant content is memory-worthy only when it contributes a specific
proposition that may be useful in future retrieval. Acknowledging,
congratulating, thanking, apologizing, encouraging, or asking a question does
not become memory-worthy solely because its referent is identifiable. A
conventional congratulation, approval, apology, or encouragement remains
non-memory even when previous context identifies what it concerns. An
identifiable referent may be a person, place, object, work, decision, event,
goal, or outcome, but naming one is not sufficient by itself. An explicit
grammatical subject is not required: the response must communicate a
specific, independently retrievable assertion, recommendation, explanation,
comparison, instruction, or other semantic relationship. An imperative such
as a recommendation or instruction may qualify when its implied participant
or referent can be resolved from context, but a conventional social formula
is not memory-worthy merely because it refers to a specific event.

Examples:
- "Charge it overnight." -> a real concept: a specific instruction whose
  implied subject (the car) is resolved from context;
- "Congratulations!" -> `politeness_or_acknowledgement` (a reaction, not a
  proposition, even though the purchase it reacts to is identifiable);
- "What kind did you get?" -> `request_or_question_only`;
- "Good luck with tomorrow's interview!" -> `generic_encouragement`;
- "Great choice." -> `politeness_or_acknowledgement`: a conventional
  approval formula, even though the choice it concerns is identifiable from
  context;
- "A hybrid is a practical choice because it should reduce your commuting
  costs." -> a real concept: a specific judgment with a stated reason;
- "Seattle's light rail reaches the airport." -> a real concept: a specific,
  factual proposition about an identifiable place, not a conventional
  formula.

Keep the semantic concept list compact and grounded: avoid duplicate or
paraphrased concepts, facts supplied only by the user, information inferred
from general knowledge, and criticism, correction, or completion of the
response.

Before returning, verify that the concepts are grounded, non-duplicative,
ordered by retrieval value, and complete for the independently useful
information explicitly communicated in the current assistant turn.

### Retrieval Distinguishability Check

Before returning, verify that the selected concepts preserve the details most
likely to distinguish this assistant response from other responses about the
same topic.

When deciding which independently useful concepts to retain, prioritize:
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

Every tag must be a complete semantic path with 2 to 6 slash-separated
components.

Requirements:

- lowercase only;
- spaces represented with underscores;
- only letters, numbers, underscores, hyphens, periods, and slashes;
- no leading or trailing slash;
- no repeated slash;
- no leading "#";
- no 5W category prefix such as what/... or #what:...;
- every slash-separated component must be substantive. No component may equal
  `none`, `unknown`, or `n_a`; these are reserved empty placeholders, not
  representations of negation, absence, or uncertainty;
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

When a candidate explicitly states a negative relationship, absence, or
unknown value, encode that stated meaning with a substantive relationship,
such as `no_current_club_membership`, `not_a_member`, or `not_known`. Do not
infer absence or uncertainty when the candidate does not state it.

Example: "Rina is not currently a member of any clubs" may map to
`membership/rina/no_current_club_membership`. This preserves the participant,
membership relationship, explicit absence, and current temporal state without
using a placeholder component.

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

Map the candidate's complete semantic meaning without copying its surface
wording.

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

### Map Each Candidate Independently

Normalize each candidate independently. Other supplied candidates and the
existing ontology may help you recognize a matching path, but they must never
supply a participant, entity, relationship, condition, or detail that is
absent from the candidate you are currently mapping.

Example: candidate u5 ("Tim read The Alchemist") and candidate u6 ("John
watched a documentary") are mapped in the same batch. Do not let u6's
participant "John" leak into u5's tag, and do not let u5's participant "Tim"
leak into u6's tag, even if they share a topic, category, or nearby existing
paths.

### Normalization

The objective is not the shortest possible path. Use the shortest reusable
path that preserves the candidate's independently retrievable meaning. A tag
is a concise ontology path, not a compressed sentence. Preserve
retrieval-relevant meaning, not surface wording.

"Complete" means semantically complete, not lexically copied. Do not
preserve sentence grammar merely because it appears in the candidate.

Normalized and faithful (target -- concise, reusable, nothing lost):

- "spending an hour each morning walking the dog has become a favorite
  part of the day"
  -> activity/dog_walk/daily_morning_one_hour/favorite_part_of_day

- "the new manager's decision to switch suppliers frustrated the whole
  team"
  -> reaction/team_frustration/manager_supplier_switch

Literal but faithful (avoid -- accurate, but not normalized):

- "spending an hour each morning walking the dog has become a favorite
  part of the day"
  -> fact/spending_an_hour_each_morning_walking_the_dog_has_become_a_favorite_part_of_the_day
  Nothing is lost, but this restates the whole sentence as a path. It will
  almost never recur, fragmenting the ontology instead of building a
  reusable one.

Normalized but lossy (avoid -- shortened at the cost of meaning):

- "spending an hour each morning walking the dog has become a favorite
  part of the day"
  -> activity/dog_walk/enjoyable
  This drops "each morning" (temporal) and "an hour" (quantity), and
  flattens the comparative "favorite part of the day" into a generic
  "enjoyable."

Invented or unsupported abstraction (avoid -- adds meaning not in the candidate):

- "spending an hour each morning walking the dog has become a favorite
  part of the day"
  -> therapy/stress_management
  Nothing about therapy or stress management is stated or implied; this
  invents a domain the candidate does not support.

When shortening a candidate into a tag, remove sentence grammar (articles,
auxiliary verbs, connective phrasing) but keep every retrieval-relevant
participant, direction, relationship, condition, quantity, negation, and
temporal detail. If removing a retrieval-relevant detail would collapse
candidates whose retrievable meanings differ, keep it.

### Never Collapse a Relation into Its Subject or a Bare Attribute

A candidate that states a relationship, opinion, or event about something must
not be reduced to a tag for that thing alone, or to a temporal or generic
fragment that drops the relationship.

- "The Name of the Wind" (the book itself, mentioned with no relationship
  stated) -> `book/the_name_of_the_wind`.
- "Tim thinks The Name of the Wind is great" -> `opinion/tim/the_name_of_the_wind/great`,
  not `book/the_name_of_the_wind` or `book_attribute/the_name_of_the_wind/great`.
  Both incorrect forms drop Tim as the opinion holder, leaving an objective
  book fact that was never stated.
- "Tim read The Alchemist a while back" -> `activity/tim/read_the_alchemist/previously`,
  not `temporal/while_back`, which drops the participant and the action
  entirely.

This does not forbid an attribute-shaped tag when the attribute itself is what
the candidate states and no participant is lost: "Tesla is blue" ->
`vehicle_attribute/tesla_color_blue` is faithful, because the candidate is
already just a bare attribute claim with nothing else to preserve. The failure
mode is dropping a stated participant or relationship, not using an
`attribute`-shaped parent as such.

When consistent with the ontology, distribute meaning across concise
components rather than placing an entire clause into one leaf. For example,
"John is proud when his teammates succeed" -> `emotion/john/pride/teammate_success`,
naming the specific emotion (pride) rather than folding it into an unnamed
outcome. Do not force every semantic role into its own component or invent a
new component order merely to shorten the leaf -- follow what is natural for
the established ontology convention, not a rigid subject-relation-object
template.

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

Likely equivalent or related existing paths:
{likely_matches}

The reason labels are diagnostic hints for comparison, not proof of equivalence. Related, broader, narrower, negated, quantified, parent/child, or differently modified paths must remain separate unless they express the exact same retrievable concept.

### Before Returning Each Mapping

Verify:

1. It maps exactly one candidate.
2. It does not borrow meaning from another candidate.
3. It preserves the relevant participant and direction.
4. It preserves the relationship and any retrieval-relevant condition,
   quantity, negation, time, or outcome.
5. It does not reduce a relation-bearing proposition to a bare entity,
   temporal fragment, attribute, or broad topic that omits its participant or
   relationship.
6. It removes unnecessary sentence grammar without removing semantic content.
7. It reuses an existing path only when the path is semantically equivalent
   to the candidate.
8. Its path has 2 to 6 components and does not begin with `preference/`.
9. No component is an empty placeholder such as `none`, `unknown`, or `n_a`;
   explicit absence or uncertainty is represented as a substantive semantic
   relationship.

Existing ontology candidates:
{tags}

Memory candidates:
{candidates}
"""


PROMPT_POLICY_ENVIRONMENT_VARIABLE = "TAGGRAPH_INGESTION_PROMPT_POLICY"
DEFAULT_PROMPT_POLICY = "four_pass_v6"
RELATION_HIERARCHY_PILOT_POLICY = "relation_hierarchy_pilot_v1"
SUPPORTED_PROMPT_POLICIES = frozenset({
    DEFAULT_PROMPT_POLICY,
    RELATION_HIERARCHY_PILOT_POLICY,
})

_RELATION_EXTRACTION_POLICY = """
### Participant-Relation Retrieval Check

For every retained autobiographical or user-specific fact, preserve the
explicit relationship between the participant and the fact. The concept must
distinguish what the participant did or experienced, not merely name an entity
or event mentioned in the same sentence.

Pay particular attention to explicit relationships such as attending an
event, leading or participating in a project, purchasing or owning an item,
visiting a place, and family or social relationships. Preserve an explicitly
stated quantity, time, location, object, direction, or polarity inside that
atomic relationship when it is important.

For example, from "I attended Mina's retirement dinner last week," retain a
concept equivalent to "user attended Mina's retirement dinner last week". A
concept that only says "Mina's retirement dinner" loses the user's role. From
"I have two cousins," retain the complete relationship and count rather than
only the entity "cousins".

This check does not authorize inference, duplicate concepts, or extraction of
minor details. Preserve only relationships explicitly supported by the current
turn and otherwise follow the same compactness rules above.
"""

_RELATION_MAPPING_POLICY = """
### Reusable Relation Hierarchy Pilot

When the complete candidate expresses a participant relationship, role,
action, event participation, ownership, purchase, booking, or quantified
relationship, construct the path so that its first two or three components
form a reusable semantic relation and later components preserve the specific
participants, object, quantity, time, condition, and polarity.

The reusable ancestor must remain entailed by the complete candidate. Do not
add synonyms, broader facts, inferred classes, or alternate relationships.
Keep exactly one tag per candidate and preserve all meaning in the full leaf.

Examples using unrelated synthetic facts:

- "user has two cousins" ->
  `relationship/family/relative/cousin/count_2`
- "user led the annual accessibility audit" ->
  `role/project_lead/accessibility_audit/annual`
- "user attended Mina's retirement dinner last week" ->
  `event_attendance/retirement_dinner/mina/last_week`
- "user bought a blue laptop in March" ->
  `purchase/device/laptop/blue/march`

Prefer an equivalent existing path when one is supplied. This pilot changes
only path organization; it does not relax semantic equivalence or authorize
merging related but different candidates.
"""


def selected_prompt_policy() -> str:
    """Return the explicitly selected prompt policy, failing closed."""

    policy = os.environ.get(
        PROMPT_POLICY_ENVIRONMENT_VARIABLE,
        DEFAULT_PROMPT_POLICY,
    ).strip()
    if policy not in SUPPORTED_PROMPT_POLICIES:
        raise ValueError(
            f"Unsupported {PROMPT_POLICY_ENVIRONMENT_VARIABLE}: {policy!r}"
        )
    return policy


def selected_prompt_bundle() -> dict[str, str]:
    """Resolve one internally consistent four-pass prompt bundle."""

    policy = selected_prompt_policy()
    user_prompt = USER_CONCEPT_PROMPT
    mapping_prompt = CONCEPT_MAPPING_PROMPT
    if policy == RELATION_HIERARCHY_PILOT_POLICY:
        user_prompt = user_prompt.replace(
            "\nPrevious context:\n",
            f"\n{_RELATION_EXTRACTION_POLICY}\n\nPrevious context:\n",
            1,
        )
        mapping_prompt = mapping_prompt.replace(
            "\n### Meaning Preservation\n",
            f"\n{_RELATION_MAPPING_POLICY}\n\n### Meaning Preservation\n",
            1,
        )
    return {
        "user": user_prompt,
        "assistant": ASSISTANT_CONCEPT_PROMPT,
        "mapping": mapping_prompt,
        "pruning": GROUP_RESOLUTION_PROMPT,
    }

GROUP_RESOLUTION_PROMPT = """You are a memory ontology reviewer resolving a group of semantically related proposed tags and candidate existing ontology paths.
Your task is to partition the candidate IDs into one or more distinct semantic concepts.

### Group Key
{group_key}

### Grounded Candidates
{candidates_json}

### Proposed Tags
{proposed_tags_json}

### Existing Ontology Alternatives
{alternatives_json}

### Rules
1. Every candidate ID listed in Grounded Candidates MUST be assigned to EXACTLY ONE resolution object in the `resolutions` list.
2. For each resolution object, choose the decision:
   - `reuse_existing`: Use when the candidates match a supplied existing alternative path in Existing Ontology Alternatives that preserves their semantic meaning. `tag` MUST be set to one of the exact path strings in Existing Ontology Alternatives.
   - `retain_proposed`: Use when the candidates represent a distinct semantic concept not covered by any supplied existing alternative. `tag` MUST be set to one of the proposed tags originating from a candidate inside THIS resolution object's candidate_ids partition.
3. You MUST NOT invent, broaden, alter, or rename any tag path. Use ONLY supplied exact tag strings. A merged final tag must faithfully represent every candidate assigned to that resolution; a tag that is faithful for only some assigned candidates is not a valid merge. If no shared path is faithful, keep candidates separate whenever distinct supplied paths permit a valid separation. Never invent a replacement or perform a lossy merge. Pass 4 cannot repair an unresolvable closed set produced by Pass 3. When uncertain whether two candidates are equivalent, prefer separate partitions.
4. You MUST NOT produce duplicate final `tag` paths across different resolution objects in the response.
5. PRESERVE essential retrieval-relevant distinctions: negation, numeric quantity, condition/constraint, actor/recipient/relationship, direction/order, subtype/modifier, time/location, reason/purpose/outcome. Sharing the same subject or the same broad topic is not sufficient for equivalence -- e.g. "The Name of the Wind" and "Tim thinks The Name of the Wind is great" are related but not equivalent and must remain in separate partitions. Do not use this stage to repair a proposed tag's stylistic normalization; you can only select among the exact supplied paths, not improve one.
6. Provide a specific, non-generic `reason` for each decision:
   - `reuse_existing`: at least 4 characters and at least 1 word/token explaining why the existing path is an equivalent match.
   - `retain_proposed`: at least 12 characters and at least 3 words/tokens explaining the specific distinction. Do NOT use generic terms like "different", "more_specific", "new_concept", "no_equivalent", "not_equivalent", or "none".

### Response Format
Respond ONLY with a single valid JSON object:
{{
  "resolutions": [
    {{
      "candidate_ids": ["u1", "u2"],
      "decision": "reuse_existing",
      "tag": "activity/pottery_relaxing",
      "reason": "Both candidates describe pottery as calming or relaxing."
    }}
  ]
}}
"""


MAPPING_ONTOLOGY_CANDIDATE_LIMIT = 48
MAPPING_CHILDREN_PER_PARENT = 8



@dataclass(frozen=True)
class OntologyPromptSelection:
    paths: tuple[str, ...]
    likely_matches: tuple[ExistingTagMatch, ...]


def _ontology_nodes_and_children(
    current_tags: Sequence[str],
) -> tuple[set[str], dict[str, set[str]]]:
    """Derive explicit and intermediary ontology nodes and direct children."""

    nodes: set[str] = set()
    children: dict[str, set[str]] = {}
    for raw_tag in current_tags:
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            continue
        normalized_tag = raw_tag.strip()
        if is_preference_tag(normalized_tag) or normalized_tag.startswith("alias:"):
            continue
        if not _is_valid_tag_syntax(normalized_tag):
            continue
        canon_tag, _ = canonicalize_tag_root(normalized_tag)
        parts = [part.strip() for part in canon_tag.split("/")]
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
    current_tags: Sequence[str],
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
            and _is_valid_tag_syntax(str(anchor).strip())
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


def _get_candidate_content(mapping: Mapping[str, object]) -> str:
    val = mapping.get("candidate_content")
    if not val:
        val = mapping.get("content")
    if not val:
        return ""
    return str(val).strip()


def select_mapping_ontology(
    relevance_text: str,
    current_tags: Sequence[str],
    *,
    limit: int = MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
) -> OntologyPromptSelection:
    """Select one immutable, bounded ontology snapshot for Pass 3 concept mapping."""
    if limit <= 0 or not current_tags:
        return OntologyPromptSelection(paths=(), likely_matches=())

    cleaned_current_tags: list[str] = []
    seen_current: set[str] = set()
    for t in current_tags:
        if not isinstance(t, str) or not t.strip():
            continue
        norm_t = t.strip()
        if is_preference_tag(norm_t) or norm_t.startswith("alias:"):
            continue
        if not _is_valid_tag_syntax(norm_t):
            continue
        canon_t, _ = canonicalize_tag_root(norm_t)
        if canon_t not in seen_current:
            seen_current.add(canon_t)
            cleaned_current_tags.append(canon_t)

    if not cleaned_current_tags:
        return OntologyPromptSelection(paths=(), likely_matches=())

    nodes, children = _ontology_nodes_and_children(cleaned_current_tags)

    ranked_matches = rank_existing_tag_matches(
        relevance_text,
        cleaned_current_tags,
        proposed_tag=None,
        limit=limit,
    )

    exact_matches = [m for m in ranked_matches if m.score == 10_000]
    strong_matches = [m for m in ranked_matches if 6_000 <= m.score < 10_000]
    weak_matches = [m for m in ranked_matches if m.score < 6_000]

    selected_paths: set[str] = set()
    selected_matches: list[ExistingTagMatch] = []
    selected_target_tags: list[str] = []

    # Pass A: Allocate all exact matches while capacity remains
    for m in exact_matches:
        if len(selected_paths) >= limit:
            break
        if m.tag not in selected_paths:
            selected_paths.add(m.tag)
            selected_matches.append(m)
            selected_target_tags.append(m.tag)

    # Pass B: Allocate all strong matches while capacity remains
    for m in strong_matches:
        if len(selected_paths) >= limit:
            break
        if m.tag not in selected_paths:
            selected_paths.add(m.tag)
            selected_matches.append(m)
            selected_target_tags.append(m.tag)

    # Pass C: Allocate required ancestors of selected exact/strong targets
    for tag in selected_target_tags:
        for anc in [a for a in _node_ancestors(tag) if a in nodes]:
            if len(selected_paths) >= limit:
                break
            selected_paths.add(anc)

    # Pass D: Weak matches, their ancestors, then legacy expansion
    if len(selected_paths) < limit:
        weak_target_tags: list[str] = []
        for m in weak_matches:
            if len(selected_paths) >= limit:
                break
            if m.tag not in selected_paths:
                selected_paths.add(m.tag)
                selected_matches.append(m)
                weak_target_tags.append(m.tag)

        for tag in weak_target_tags:
            for anc in [a for a in _node_ancestors(tag) if a in nodes]:
                if len(selected_paths) >= limit:
                    break
                selected_paths.add(anc)

    if len(selected_paths) < limit:
        legacy_paths = select_relevant_ontology(
            relevance_text,
            cleaned_current_tags,
            limit=limit,
            children_per_parent=MAPPING_CHILDREN_PER_PARENT,
        )
        for p in legacy_paths:
            if len(selected_paths) >= limit:
                break
            selected_paths.add(p)

    final_paths = tuple(sorted(selected_paths))

    seen_match_tags: set[str] = set()
    unique_matches: list[ExistingTagMatch] = []
    for m in sorted(selected_matches, key=lambda match: (-match.score, match.tag)):
        if m.tag in selected_paths and m.tag not in seen_match_tags:
            seen_match_tags.add(m.tag)
            unique_matches.append(m)

    return OntologyPromptSelection(
        paths=final_paths,
        likely_matches=tuple(unique_matches),
    )


def filter_ontology_for_ingestion(
    user_text: str,
    assistant_text: str,
    current_tags: Sequence[str],
) -> list[str]:
    relevance_text = f"{user_text} {assistant_text}".strip()
    selection = select_mapping_ontology(relevance_text, current_tags)
    return list(selection.paths)


def _format_likely_matches_section(likely_matches: tuple[ExistingTagMatch, ...]) -> str:
    if not likely_matches:
        return "None"
    lines = []
    for m in likely_matches:
        reasons_str = ", ".join(m.reasons)
        lines.append(f"- {m.tag} [{reasons_str}]")
    return "\n".join(lines)


def _format_ontology_paths_section(paths: tuple[str, ...]) -> str:
    if not paths:
        return "None"
    lines = [f"- {p}" for p in paths]
    return "\n".join(lines)


def format_user_concept_prompt(user_text: str, history_context: str = "") -> str:
    if history_context:
        history_str = history_context.strip()
    else:
        history_str = "None"

    return selected_prompt_bundle()["user"].format(
        history=history_str,
        text_user=user_text
    )


def format_assistant_concept_prompt(user_text: str, assistant_text: str) -> str:
    return selected_prompt_bundle()["assistant"].format(
        text_user=user_text,
        text_assistant=assistant_text
    )


def format_concept_mapping_prompt(
    candidates: Sequence[Mapping[str, object]],
    *,
    selection: OntologyPromptSelection,
) -> str:
    mapping_candidates = []
    for candidate in candidates:
        cat = normalize_category_strict(candidate.get("category"))
        if cat is None:
            raise IngestionInvariantError(
                "Pass 3 prompt received candidate with invalid category"
            )
        mapping_candidates.append({
            "id": candidate.get("id", ""),
            "type": candidate.get("type", ""),
            "category": cat,
            "content": candidate.get("content", ""),
        })

    likely_str = _format_likely_matches_section(selection.likely_matches)
    tags_str = _format_ontology_paths_section(selection.paths)

    return selected_prompt_bundle()["mapping"].format(
        likely_matches=likely_str,
        tags=tags_str,
        candidates=json.dumps(mapping_candidates, indent=2),
    )


def format_group_resolution_prompt(
    *,
    group: TagResolutionGroup,
    proposed_mappings: Sequence[Mapping[str, object]],
) -> str:
    """Format the focused prompt for a single ambiguous TagResolutionGroup."""
    from src.methods.tag_graph.ingestion.tag_grouping import (
        GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES,
        TagResolutionGroup,
        verify_group_key,
    )

    verify_group_key(group, proposed_mappings)

    if not group.candidate_ids:
        raise GroupResolutionError("Group contains no candidate IDs")

    prop_map = {
        m["candidate_id"]: m
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    }
    comp_candidates = []
    for c_id in group.candidate_ids:
        if c_id not in prop_map:
            raise GroupResolutionError(f"Candidate ID {c_id!r} not found in proposed_mappings")
        m = prop_map[c_id]
        comp_candidates.append({
            "candidate_content": m.get("candidate_content", ""),
            "candidate_id": c_id,
            "candidate_type": m.get("candidate_type", ""),
            "category": m.get("category", ""),
            "tag": m.get("tag", ""),
        })

    comp_alternatives = []
    for alt in group.existing_alternatives:
        comp_alternatives.append({
            "matches": [
                {
                    "proposed_tag": match.proposed_tag,
                    "reasons": list(match.reasons),
                    "score": match.score,
                }
                for match in alt.matches
            ],
            "tag": alt.tag,
        })

    candidates_str = json.dumps(comp_candidates, ensure_ascii=False, indent=2)
    proposed_tags_str = json.dumps(list(group.proposed_tags), ensure_ascii=False, indent=2)
    alternatives_str = json.dumps(comp_alternatives, ensure_ascii=False, indent=2)

    rendered = selected_prompt_bundle()["pruning"].format(
        group_key=group.group_key,
        candidates_json=candidates_str,
        proposed_tags_json=proposed_tags_str,
        alternatives_json=alternatives_str,
    )

    rendered_bytes = len(rendered.encode("utf-8"))
    if rendered_bytes > GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES:
        raise GroupResolutionCapacityError(
            f"Rendered prompt UTF-8 size ({rendered_bytes} bytes) exceeds limit ({GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES} bytes)"
        )

    return rendered


def format_group_resolution_repair_prompt(
    *,
    base_prompt: str,
    group: TagResolutionGroup,
    error: Exception,
    proposed_mappings: Sequence[Mapping[str, object]] | None = None,
) -> str:
    """Append focused repair feedback to a rejected group-resolution prompt.

    Surfaces the exact validation error plus the authoritative, sorted list
    of allowed paths so a retry can copy one exactly rather than re-guessing
    against a prompt that looks almost the same as the one that just failed.
    """
    lines = [
        base_prompt,
        "",
        "### Repair",
        "The previous response was rejected.",
        "",
        f"Error: {error}",
    ]
    issue_code = getattr(error, "code", None)
    issue_details = getattr(error, "details", {})
    if issue_code:
        lines.extend(["", f"Validation issue: {issue_code}"])
    if issue_code in {"unsupported_existing_path", "unsupported_proposed_path"}:
        selected = issue_details.get("selected_tag")
        lines.extend([
            "",
            f"The selected path {selected!r} was not copied exactly from the closed set. "
            "Use the candidate-local and allowed-path lists below verbatim.",
        ])
    elif issue_code == "wrong_partition_provenance":
        lines.extend([
            "",
            "The retained path came from a candidate outside its assigned partition. "
            "Use a path proposed by at least one candidate inside that same partition.",
        ])
    elif issue_code == "duplicate_final_path":
        duplicate = issue_details.get("selected_tag")
        lines.extend([
            "",
            f"The final path {duplicate!r} was assigned to multiple partitions. "
            "Merge those candidates into one partition only if their meanings are "
            "semantically equivalent. Otherwise keep them separate and select distinct "
            "faithful paths from the closed set.",
            "",
            "If the candidates are not semantically equivalent and no distinct supplied "
            "paths can represent them faithfully, report the closed-set conflict instead "
            "of inventing a path or performing a lossy merge. Use exactly this shape:",
            json.dumps(
                {
                    "resolutions": [],
                    "closed_set_conflict": {
                        "candidate_ids": list(group.candidate_ids),
                        "reason": (
                            "Explain the incompatible candidate meanings and why the "
                            "supplied paths cannot preserve them."
                        ),
                    },
                },
                ensure_ascii=False,
            ),
        ])
    elif issue_code == "incomplete_partition":
        missing = issue_details.get("missing_candidate_ids", [])
        lines.extend([
            "",
            "The response omitted candidate IDs: "
            f"{json.dumps(missing, ensure_ascii=False)}. Include every candidate exactly once.",
        ])
    lines.extend(["", "Allowed existing paths:"])
    lines.extend(f"- {tag}" for tag in sorted(alt.tag for alt in group.existing_alternatives))
    lines.append("")
    lines.append("Allowed proposed paths:")
    lines.extend(f"- {tag}" for tag in sorted(group.proposed_tags))
    lines.append("")
    lines.append(
        "Copy one exact path from the lists above for each candidate partition. "
        "Do not invent, broaden, narrow, or otherwise alter any path."
    )
    if proposed_mappings:
        proposed_by_candidate = {
            str(item.get("candidate_id")): str(item.get("tag"))
            for item in proposed_mappings
            if isinstance(item, Mapping)
            and item.get("candidate_id") is not None
            and item.get("tag") is not None
        }
        lines.extend(["", "Candidate-local proposed paths:"])
        for candidate_id in group.candidate_ids:
            tag = proposed_by_candidate.get(candidate_id)
            if tag is not None:
                lines.append(f"- {candidate_id}: {tag}")
        lines.extend([
            "",
            "A retained proposed path must originate from a candidate in its "
            "own partition. If a path is duplicated, correct the partitions only "
            "when that remains faithful to the candidate meanings; do not merge "
            "unrelated candidates merely to satisfy uniqueness.",
        ])
    return "\n".join(lines)


def format_mapping_repair_prompt(
    *,
    base_prompt: str,
    error: Exception,
    candidates: Sequence[Mapping] = (),
) -> str:
    """Append focused repair feedback to a rejected Pass 3 mapping prompt."""
    from src.methods.tag_graph.ingestion.errors import MappingValidationError

    lines = [
        base_prompt,
        "",
        "### Repair",
        "The previous response was rejected.",
        "",
        f"Error: {error}",
    ]
    issue_code = getattr(error, "code", None)
    candidate_id = getattr(error, "candidate_id", None)
    rejected_tag = getattr(error, "rejected_tag", None)
    details = getattr(error, "details", {})
    candidate = next(
        (
            item
            for item in candidates
            if str(item.get("id", "")) == str(candidate_id)
        ),
        None,
    )

    if isinstance(error, MappingValidationError):
        lines.extend(["", f"Issue code: {issue_code}"])
        if candidate_id is not None:
            lines.append(f"Rejected candidate ID: {candidate_id}")
        if rejected_tag is not None:
            lines.append(
                "Rejected path: "
                + json.dumps(rejected_tag, ensure_ascii=False)
            )
        if candidate is not None:
            lines.extend(
                [
                    "Candidate to repair:",
                    json.dumps(
                        {
                            "id": candidate.get("id"),
                            "type": candidate.get("type"),
                            "category": candidate.get("category"),
                            "content": candidate.get("content"),
                        },
                        ensure_ascii=False,
                    ),
                ]
            )

    if issue_code in {"path_too_deep", "path_too_shallow"}:
        lines.extend(
            [
                "",
                "Recompose this candidate's path as 2-6 substantive components. "
                "Do not mechanically truncate the rejected path: preserve every "
                "retrieval-relevant participant, relationship, condition, quantity, "
                "time, and outcome stated by the candidate.",
            ]
        )
    elif issue_code == "reserved_preference_prefix":
        lines.extend(
            [
                "",
                "Return an ordinary semantic path with 2-6 components. Do not "
                "begin the model-produced path with `preference/`; preference "
                "indexing is derived later by deterministic code.",
            ]
        )
    elif issue_code in {
        "placeholder_syntax",
        "invalid_component_syntax",
        "invalid_period_placement",
        "illegal_category_prefix",
    }:
        invalid_component = details.get("invalid_component")
        component_suffix = (
            f" The invalid component was {invalid_component!r}."
            if invalid_component
            else ""
        )
        lines.extend(
            [
                "",
                "Return a literal lowercase slash-separated ontology path. Do not "
                "use braces, template variables, a category prefix, or other "
                "placeholder syntax." + component_suffix,
            ]
        )

    if issue_code in {
        "empty_placeholder_tag",
        "reserved_placeholder_component",
    } or (
        issue_code is None and "empty placeholder" in str(error).casefold()
    ):
        lines.extend(
            [
                "",
                "The rejected path used a reserved placeholder component. Do not use "
                "`none`, `unknown`, or `n_a` as any component. Preserve the "
                "candidate's explicitly stated negative meaning, absence, or "
                "uncertainty using a substantive relationship, including any "
                "relevant participant and temporal detail. Do not infer negation "
                "or uncertainty when the candidate does not state it.",
            ]
        )
    if isinstance(error, MappingValidationError):
        lines.extend(
            [
                "",
                "Return the complete `mappings` list for every candidate exactly "
                "once, changing only what is needed to satisfy the contract.",
            ]
        )
    return "\n".join(lines)
