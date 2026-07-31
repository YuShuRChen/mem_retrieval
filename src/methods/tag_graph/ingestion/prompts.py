import json
from typing import List

from src.methods.tag_graph.util import query_tokens, tag_leaf_tokens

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

Previous context:
{history}

Current user turn:
{text_user}
"""

ASSISTANT_CONCEPT_PROMPT = """
Extract retrieval-relevant concepts explicitly communicated in the CURRENT
ASSISTANT TURN.

This pass does not create ontology tags. It identifies grounded candidate
concepts that will be mapped to ontology tags in a later pass.

### Use of the User Turn

Use the current user turn only to understand what the assistant is responding
to and to resolve references in the assistant response.

Do not extract concepts that appear only in the user turn.

Every extracted concept must be explicitly supported by the current assistant
turn, and its evidence must come from the current assistant turn.

### Output

Return only strictly valid JSON with this schema:

{{
  "concepts": [
    {{
      "type": "",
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

### What to Extract

Extract concrete information introduced by the assistant that could help
retrieve or distinguish this interaction later, including:

- named people, organizations, tools, products, books, papers, methods,
  software, locations, or other entities;
- recommendations;
- proposed actions or solution steps;
- explanations and reasons;
- comparisons;
- concrete facts stated by the assistant;
- conclusions;
- named references or resources;
- important quantities, dates, times, durations, frequencies, or conditions;
- claims the assistant makes about the correctness, safety, completeness,
  success, quality, or effectiveness of its own response.

### Atomicity

1. Each concept must represent exactly one retrievable semantic unit.

2. Create separate concepts for each distinct:
   - entity;
   - recommendation;
   - action or solution step;
   - fact;
   - constraint;
   - goal or reason;
   - explanation;
   - comparison;
   - conclusion;
   - reference;
   - quantity, date, time, duration, frequency, or location;
   - important attribute or relationship;
   - assistant claim.

3. When one sentence contains several retrievable concepts, output several
   separate concept records.

4. The same evidence phrase may support more than one distinct concept.

5. Do not combine multiple entities, actions, directions, constraints,
   conclusions, or claims into one concept.

6. Do not output duplicate or paraphrased versions of the same concept.

### Content Field

1. "content" must be a short normalized statement of what the assistant
   actually communicated.

2. Normalize wording only to make the meaning clear and reusable.

3. Preserve important:
   - negation;
   - quantities;
   - limits;
   - conditions;
   - ordering;
   - direction;
   - source and destination;
   - objects and participants;
   - temporal details;
   - relationships.

4. Do not reduce a specific statement to a vague topic.

5. Do not add information that is merely implied, expected, conventional, or
   part of a known standard solution.

### Literal Preservation

Preserve actions, recommendations, explanations, and solution steps literally
as stated.

Do not reinterpret an ambiguous, impossible, incomplete, contradictory, or
incorrect statement as what the assistant probably intended.

Do not insert an unstated:
- object;
- participant;
- passenger;
- direction;
- source;
- destination;
- pickup;
- drop-off;
- return trip;
- intermediate step;
- final step;
- causal relation.

Example:

Assistant statement:
"pick up the chicken"

Good content:
"pick up chicken"

Bad content:
"return with chicken"

Assistant statement:
"go back to the original side and pick up the chicken"

Good output:
- "return to original side"
- "pick up chicken"

Bad output:
- "bring chicken back to original side"
- "drop off fox and return with chicken"

### Assistant Claims

Use type "claim" when the assistant evaluates its own response or states that
its answer is:

- correct;
- safe;
- complete;
- successful;
- effective;
- optimal;
- guaranteed;
- logically valid.

Record the claim without verifying it.

Examples:

Assistant statement:
"This solution successfully transports all three items."

Output:
{{
  "type": "claim",
  "content": "solution successfully transports all items",
  "evidence": "successfully transports all three items"
}}

Assistant statement:
"This ensures that the chicken is never left alone with the fox."

Output:
{{
  "type": "claim",
  "content": "solution prevents chicken from being left with fox",
  "evidence": "the chicken is never left alone with the fox"
}}

Do not convert assistant self-evaluations into verified facts.

### Evidence Field

1. "evidence" must be a short exact phrase copied from the CURRENT ASSISTANT
   TURN.

2. The evidence must directly support the concept.

3. Do not use text from the user turn as evidence.

4. Do not paraphrase, correct, complete, or reconstruct the evidence.

### Avoid Repeated User Information

Do not extract information that merely repeats the user turn without adding
new retrieval value.

A repeated entity may still be extracted when the assistant:
- recommends it;
- performs an action involving it;
- explains a relation involving it;
- compares it;
- introduces a new fact about it;
- includes it in a meaningful conclusion or claim.

Do not separately extract every repeated entity merely because it appears in a
solution step. Preserve the substantive step or relation instead.

### Do Not Extract

Do not extract generic response language such as:
- "Here are the steps";
- "Let's break it down";
- "Great question";
- "Certainly";
- "I hope this helps";
- headings, numbering, or transition words;
- politeness;
- encouragement;
- generic meta-commentary.

Extract such wording only when it is itself the subject of the conversation or
would meaningfully distinguish the memory.

### Do Not Infer or Evaluate

1. Do not solve the user's problem beyond what the assistant states.

2. Do not complete an incomplete response.

3. Do not repair an incorrect or inconsistent response.

4. Do not add facts from general knowledge.

5. Do not determine whether the answer is actually correct.

6. Do not criticize or diagnose errors in the response.

7. Do not convert uncertainty into certainty.

8. Preserve conflicting or inconsistent statements separately when they are
   explicitly stated.

Current user turn:
{text_user}

Current assistant turn:
{text_assistant}
"""

CONCEPT_MAPPING_PROMPT = """
Map every supplied memory candidate to exactly one retrieval-oriented ontology
tag and one 5W+Extra category.

Candidates have already been extracted and grounded in the source interaction.
Only classify and map them. Do not re-extract, merge, prune, repair, verify,
complete, or evaluate them.

### Output

Return only strictly valid JSON:

{{
  "mappings": [
    {{
      "candidate_id": "",
      "category": "",
      "tag": ""
    }}
  ]
}}

### Coverage

- Return exactly one mapping for every supplied candidate_id.
- Do not omit, duplicate, merge, or invent candidate IDs.
- Preserve similar or redundant candidates independently.
- Never return an empty tag, null, "n/a", "none", or "unknown".

### Category Rules

Candidate type is semantic guidance only. Choose the category from the
candidate's actual meaning and role.

Allowed categories:

- who:
  Identifiable individuals, acting participants, agents, organizations,
  groups, professions, roles, and personified characters.

  Animals, plants, objects, or abstract entities may be who when they are
  named individuals, acting agents, or personified characters.

- what:
  Topics, concepts, species, passive entities, objects, foods, tools,
  products, software, actions, events, solution steps, methods, strategies,
  constraints, requirements, relationships, facts, and conclusions.

  Complete relational facts normally belong under what.

- when:
  Explicit dates, times, durations, frequencies, deadlines, and temporal
  relations.

- where:
  Physical locations, cities, countries, regions, institutions used as
  locations, platforms, and environments where an activity occurs.

- why:
  Explicit goals, purposes, motivations, causes, reasons, and intended
  outcomes.

- extra:
  Assistant self-claims, provenance, qualifications, metadata, and isolated
  attributes that do not form a normal fact or relationship.

Typical candidate types:

- entity -> who, what, or where according to its role;
- action, event, solution_step, recommendation, topic, constraint,
  explanation, comparison, conclusion, or fact -> usually what;
- temporal -> when;
- location -> where;
- goal or reason -> why;
- attribute -> usually extra;
- reference -> what or extra according to its meaning and provenance.

Map the complete candidate, not an entity merely mentioned inside it.

Example candidate:

{{
  "id": "u1",
  "type": "entity",
  "content": "the fox"
}}

When the fox is an acting story participant, the mapping entry inside
"mappings" is:

{{
  "candidate_id": "u1",
  "category": "who",
  "tag": "animal/fox"
}}

### Special Candidate Types

#### Preference

For a preference candidate, map what the preference concerns to its ordinary
semantic category and tag. Never use preference/... as the tag path. After
Pass 4, Python uses retained candidate IDs to add the corresponding
preference/... retrieval tag.

Example candidate:

{{
  "id": "u2",
  "type": "preference",
  "content": "likes running"
}}

Mapping entry inside "mappings":

{{
  "candidate_id": "u2",
  "category": "what",
  "tag": "activity/running"
}}

#### Assistant Claim

For a candidate with type "claim", record what the assistant claimed about its
own response without treating the claim as verified.

Use:

- category: extra
- tag: claim/assistant/<specific_claim>

Example candidate:

{{
  "id": "a1",
  "type": "claim",
  "content": "the solution is safe"
}}

Mapping entry inside "mappings":

{{
  "candidate_id": "a1",
  "category": "extra",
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

The category and tag serve different purposes. For example, an acting fox may
use:

{{
  "category": "who",
  "tag": "animal/fox"
}}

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
  "category": "what",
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
  "category": "what",
  "tag": "constraint/fox_chicken_separation"
}}

Incorrect mapping entry:

{{
  "candidate_id": "u4",
  "category": "what",
  "tag": "animal/fox"
}}

The incorrect mapping loses the prohibition and relationship expressed by the
candidate.

Existing ontology candidates:
{tags}

Memory candidates:
{candidates}
"""


PRUNING_PROMPT = """
Convert the proposed concept-to-tag mappings into the final canonical,
retrieval-useful tag set for this memory.

Use candidate_content and candidate_type as the source of meaning. The proposed
category and tag may be corrected. The existing ontology is only a vocabulary
and consistency reference; it is not a source of new information.

### Output

Return only strictly valid JSON:

{{
  "mappings": [
    {{
      "candidate_ids": [],
      "category": "",
      "tag": ""
    }}
  ]
}}

Each output mapping represents one retained canonical concept.

- Use only candidate IDs present in the input.
- Do not invent candidate IDs.
- Each candidate ID may appear in at most one output mapping.
- Combine candidate IDs when equivalent candidates are merged.
- Every input candidate ID must either appear in one retained or merged mapping,
  or be omitted because its candidate was pruned.
- Do not return explanations, markdown, comments, extra keys, empty values,
  null, "n/a", "none", or "unknown".

### Objective

Produce a concise canonical tag set that preserves all distinct and important
concepts in the proposed mappings.

You may:

- reuse an equivalent existing ontology path;
- merge exact duplicates and genuine synonyms;
- correct weak, vague, malformed, or miscategorized mappings;
- prune filler and concepts with no meaningful retrieval value.

You must:

- preserve distinct retrieval dimensions;
- preserve the explicit meaning and provenance of retained candidates;
- add no concept unsupported by the proposed candidates.

### Categories

Candidate type is guidance only. Choose the category from the candidate's
meaning and role.

- who:
  Identifiable individuals, acting agents, organizations, groups, professions,
  roles, and personified characters. Named, acting, or personified animals,
  plants, objects, or abstract entities may be who.

- what:
  Topics, concepts, species, passive entities, objects, products, software,
  actions, events, solution steps, methods, strategies, constraints,
  relationships, facts, comparisons, and conclusions.

- when:
  Explicit dates, times, durations, frequencies, deadlines, and temporal
  relations.

- where:
  Physical locations, cities, countries, regions, institutions used as
  locations, platforms, and environments.

- why:
  Explicit goals, purposes, motivations, causes, reasons, and intended outcomes.

- extra:
  Assistant self-claims, provenance, qualifications, metadata, and isolated
  attributes that do not naturally fit another category.

Complete relational facts normally belong under what, not extra.

### Special Candidate Types

For a candidate with type "preference", retain what the preference concerns
under its ordinary semantic category and tag. Never use preference/... as
the tag path.

Never prune a preference merely because it concerns response style,
formatting, tools, or workflow. Prune it only when it is unsupported by its
candidate content, duplicated, or merged into an equivalent retained concept.

After pruning, Python uses the retained candidate IDs to add the corresponding
preference/... retrieval tags.

Example:

Input:

{{
  "candidate_id": "u1",
  "candidate_content": "prefers concise answers",
  "candidate_type": "preference",
  "category": "what",
  "tag": "style/concise_answers"
}}

Final:

{{
  "candidate_ids": ["u1"],
  "category": "what",
  "tag": "style/concise_answers"
}}

For a candidate with type "claim", record what the assistant asserted about its
own response without treating the assertion as verified.

Use:

- category: extra
- tag: claim/assistant/<specific_claim>

Example:

Input:

{{
  "candidate_id": "a1",
  "candidate_content": "the solution is safe",
  "candidate_type": "claim",
  "category": "extra",
  "tag": "claim/assistant/solution_safe"
}}

Final:

{{
  "candidate_ids": ["a1"],
  "category": "extra",
  "tag": "claim/assistant/solution_safe"
}}

Do not convert assistant claims into fact, conclusion, verified, truth, or
guarantee tags.

### Ontology Reuse and Canonicalization

Reuse an existing ontology path only when it expresses the same concept without
losing or adding a condition, quantity, negation, relationship, temporal
detail, or provenance.

Example:

Input:

{{
  "candidate_id": "u2",
  "candidate_content": "boat holds only one item",
  "candidate_type": "constraint",
  "category": "what",
  "tag": "constraint/single_item_boat"
}}

Existing ontology:

constraint/boat_capacity_one

Final:

{{
  "candidate_ids": ["u2"],
  "category": "what",
  "tag": "constraint/boat_capacity_one"
}}

Do not create a synonymous path when an equivalent canonical path exists.

Do not force a candidate into an existing path that is merely related, broader,
narrower, or missing an important detail. When no existing path is equivalent,
retain or create a concise, stable, and reusable path.

### Duplicate and Synonym Merging

Merge candidates only when they express the same underlying concept.

Example:

Inputs:

- u3: "likes jogging"
- u4: "enjoys running"

Final:

{{
  "candidate_ids": ["u3", "u4"],
  "category": "what",
  "tag": "activity/running"
}}

Do not merge concepts merely because they share words, mention the same entity,
occur together, are related steps, or have a broad-and-narrow relationship.

Keep distinct, for example:

- animal/chicken and action/take_chicken_across
- goal/transport_all_items and goal/prevent_eating

### Retrieval-Value Pruning

Prune only candidates that are:

- greetings, politeness, encouragement, or conversational filler;
- generic requests for help or generic problem-solving language;
- discourse transitions or one-off response-formatting concepts that are not
  explicit user preferences;
- duplicates or synonyms represented by another merged mapping;
- too vague to distinguish this memory;
- unsupported by their own candidate content.

Do not prune a concept merely because it appears once, is highly specific,
shares words with another concept, is an assistant claim, is an explicit
preference concerning response style, or may be false.

Retain a concept when it could help distinguish or retrieve this memory later.

### Meaning Preservation

Canonicalize ontology wording, not the underlying interaction.

Do not solve, repair, complete, fact-check, or reinterpret a candidate. Do not
add implied facts, participants, objects, actions, directions, conditions,
causes, sources, destinations, or results.

Map the complete candidate rather than reducing an action, relationship, or
constraint to one entity mentioned inside it.

Preserve:

- negation;
- quantities and limits;
- conditions and exceptions;
- direction and ordering;
- participants and objects;
- temporal details;
- relationships;
- provenance.

Example:

Input:

{{
  "candidate_id": "u5",
  "candidate_content": "fox cannot be left alone with chicken",
  "candidate_type": "constraint",
  "category": "what",
  "tag": "animal/fox"
}}

Correct final mapping:

{{
  "candidate_ids": ["u5"],
  "category": "what",
  "tag": "constraint/fox_chicken_separation"
}}

The original proposed tag loses the prohibition and relationship expressed by
the candidate.

### Tag Requirements

Every retained tag must:

- contain 2 to 4 slash-separated components;
- be lowercase and use underscores instead of spaces;
- use only letters, numbers, underscores, hyphens, periods, and slashes;
- have no leading or trailing slash;
- have no repeated slash;
- have no leading "#";
- have no category prefix such as what: or what/...;
- begin with a stable semantic parent;
- identify the specific reusable concept, not the candidate ID;
- remain concise rather than encode an entire sentence.

Valid examples:

- animal/fox
- constraint/boat_capacity_one
- duration/30_minutes
- claim/assistant/solution_safe

Do not return a single component or a bare broad parent such as animal,
constraint, location, or goal.

Never flatten an existing hierarchical path to only its final component.

### No New Concepts

Return only concepts supported by the proposed candidates.

Do not add a tag merely because it:

- exists in the ontology;
- is commonly associated with the topic;
- belongs to a standard solution;
- is logically implied;
- would make the interaction more correct;
- appears in another memory.

### Relevant Existing Ontology Candidates

{tags}

### Proposed Concept-to-Tag Mappings

{proposed_mappings}
"""



def filter_ontology_for_ingestion(user_text: str, assistant_text: str, current_tags: list[str]) -> list[str]:
    turn_text = f"{user_text} {assistant_text}"
    turn_tokens = query_tokens(turn_text)

    if not turn_tokens:
        return []

    filtered = set()
    for tag in current_tags:
        leaf_tokens = tag_leaf_tokens(tag)
        if leaf_tokens & turn_tokens:
            filtered.add(tag)
            parts = tag.split("/")
            if len(parts) > 1:
                for i in range(1, len(parts)):
                    filtered.add("/".join(parts[:i]))

    return list(filtered)


PRUNING_ONTOLOGY_CANDIDATE_LIMIT = 96
PRUNING_SIBLINGS_PER_PARENT = 24


def filter_ontology_for_pruning(
    proposed_mappings: list,
    current_tags: list[str],
    *,
    limit: int = PRUNING_ONTOLOGY_CANDIDATE_LIMIT,
) -> list[str]:
    """Select ontology paths most useful for Pass 4 canonicalization."""

    if limit <= 0 or not current_tags:
        return []

    unique_tags = {
        str(tag).strip()
        for tag in current_tags
        if isinstance(tag, str) and tag.strip()
    }
    proposed_tags = {
        str(mapping.get("tag", "")).strip()
        for mapping in proposed_mappings
        if isinstance(mapping, dict) and mapping.get("tag")
    }
    proposed_parents = {
        tag.rsplit("/", 1)[0]
        for tag in proposed_tags
        if "/" in tag
    }
    semantic_text = " ".join(
        (
            f"{mapping.get('candidate_content', '')} "
            f"{mapping.get('tag', '')}"
        )
        for mapping in proposed_mappings
        if isinstance(mapping, dict)
    )
    semantic_tokens = query_tokens(
        semantic_text.replace("/", " ").replace("_", " ").replace("-", " ")
    )

    ranked = []
    for tag in unique_tags:
        parent = tag.rsplit("/", 1)[0] if "/" in tag else ""
        path_tokens = query_tokens(
            tag.replace("/", " ").replace("_", " ").replace("-", " ")
        )
        leaf_overlap = tag_leaf_tokens(tag) & semantic_tokens
        path_overlap = path_tokens & semantic_tokens

        score = 0
        if tag in proposed_tags:
            score += 10_000
        if parent and parent in proposed_parents:
            score += 1_000
        score += 200 * len(leaf_overlap)
        score += 50 * len(path_overlap)

        if score:
            ranked.append((-score, tag))

    selected = set()
    sibling_counts = {}
    for _, tag in sorted(ranked):
        parent = tag.rsplit("/", 1)[0] if "/" in tag else ""
        is_fallback_sibling = (
            tag not in proposed_tags
            and parent in proposed_parents
            and not (tag_leaf_tokens(tag) & semantic_tokens)
        )
        if is_fallback_sibling:
            sibling_count = sibling_counts.get(parent, 0)
            if sibling_count >= PRUNING_SIBLINGS_PER_PARENT:
                continue
            sibling_counts[parent] = sibling_count + 1

        selected.add(tag)
        if len(selected) >= limit:
            break

    # Preserve hierarchy for every selected candidate when those ancestors
    # are present in the existing ontology.
    for tag in list(selected):
        parts = tag.split("/")
        for depth in range(1, len(parts)):
            ancestor = "/".join(parts[:depth])
            if ancestor in unique_tags:
                selected.add(ancestor)

    return sorted(selected)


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
    mapping_candidates = [
        {
            "id": candidate.get("id", ""),
            "type": candidate.get("type", ""),
            "content": candidate.get("content", ""),
        }
        for candidate in candidates
    ]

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
    return PRUNING_PROMPT.format(
        tags=tags_string,
        proposed_mappings=json.dumps(proposed_mappings, indent=2)
    )
