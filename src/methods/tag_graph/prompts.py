import json
import re
from typing import Dict, List, Tuple

from .canonical import CATEGORIES
from .models import RetrievalHit
from .util import query_tokens, tag_leaf_tokens

EXTRACTION_PROMPT = """
Extract memory units from the following interaction into a 5W+Extra structure.

Return strictly valid JSON with the following schema:

```json
{{
  "who": [],
  "what": [],
  "when": [],
  "where": [],
  "why": [],
  "extra": [],
  "summary": ""
}}
```

### Purpose

The goal is to generate retrieval-oriented tags for a memory graph. Tags should help future memory retrieval, clustering, and relationship discovery. Tags are not natural language descriptions.

### Extraction Principles

1. Extract only information explicitly supported by the interaction.
2. Prioritize User Prompt: User statements are the primary source for memory extraction. Extract facts, actions, objects, and concepts stated by the User.
3. Assistant Responses as Context & Recommendations: Assistant turns should be used primarily to resolve references and clarify context. However, do extract specific tools, books, concepts, or recommendations introduced by the assistant if they represent concrete information the user might want to recall later. Avoid extracting generic conversational filler or assistant meta-responses.
4. Do not infer user preferences, beliefs, identity, expertise, goals, employment, education, or long-term interests unless explicitly stated.
5. A user asking about a topic does not imply interest, ownership, expertise, intent, or preference.
6. Prioritize precision over recall. If uncertain, omit the tag.

### Tag Rules

1. Use short, atomic tags.
2. Prefer multiple simple tags over one highly specific tag.
3. Use hierarchical paths whenever possible.
4. Prefer existing ontology tags before creating new ones.
5. Use lowercase only.
6. Use underscores instead of spaces.
7. Prefer singular nouns.
8. Keep hierarchy depth between 1 and 4 levels.
9. Do not encode complete facts into tag names.

### Existing Ontology Tags (Filtered Candidate Subset)

{tags}

{history}

### Current Interaction

<current_user_turn>
{text_user}
</current_user_turn>

<current_assistant_turn>
{text_assistant}
</current_assistant_turn>
"""

RETRIEVAL_PROMPT = """
You are an AI assistant equipped with a knowledge graph.
Use the following retrieved context to answer the user's query accurately.
If the answer is not contained within the context, acknowledge that you do not have a record of it.
Do not invent information.

<context>\n{compiled_context}\n</context>
"""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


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


def format_extraction_prompt(user_text: str, assistant_text: str, tags: list[str], history_context: str = "") -> str:
    filtered_tags = filter_ontology_for_ingestion(user_text, assistant_text, tags)
    tags_string = ", ".join(filtered_tags) if filtered_tags else "None"
    
    if history_context:
        history_str = f"### Dialog History (For Context Only)\n\n<dialog_history>\n{history_context.strip()}\n</dialog_history>"
    else:
        history_str = ""
        
    return EXTRACTION_PROMPT.format(
        tags=tags_string,
        history=history_str,
        text_user=user_text,
        text_assistant=assistant_text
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
- telling the assistant to think carefully or strategically;
- asking the assistant to solve something itself;
- encouragement;
- politeness;
- greetings;
- saying good luck;
- generic statements about the importance of planning.

Extract such language only when that wording itself is the subject of the
conversation or would meaningfully distinguish the memory.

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

The candidates have already been extracted and grounded in the source
interaction. Do not re-extract, evaluate, merge, prune, repair, or complete
them in this pass.

### Output

Return only strictly valid JSON with this schema:

{{
  "mappings": [
    {{
      "candidate_id": "",
      "category": "",
      "tag": ""
    }}
  ]
}}

Allowed categories:
- who
- what
- when
- where
- why
- extra

### Coverage Requirements

1. Return exactly one mapping for every supplied candidate_id.

2. Do not omit any candidate.

3. Do not return the same candidate_id more than once.

4. Do not merge multiple candidates into one mapping.

5. Do not invent candidate IDs.

6. Preserve each candidate independently, even when two candidates appear
   similar. Redundancy and synonym merging will be handled in a later pass.

7. Never return:
   - an empty tag;
   - "n/a";
   - "none";
   - "unknown";
   - a null value.

### Category Selection

Choose the category according to the role the candidate plays in the memory.

#### who

Use for:
- named people;
- organizations;
- groups;
- professions;
- roles;
- acting agents.

Examples:
- farmer → who
- professor → who
- OpenAI → who

Do not place animals, objects, foods, tools, products, or locations under
"who" unless the candidate explicitly represents an acting role that should
be treated as an agent.

#### what

Use for:
- topics and concepts;
- animals;
- objects and foods;
- tools, devices, software, and products;
- actions and solution steps;
- methods and strategies;
- constraints and requirements;
- events;
- facts and conclusions that are not assistant self-evaluations.

Examples:
- fox → what
- boat → what
- take chicken across river → what
- boat capacity limited to one item → what

#### when

Use only for explicit temporal information:
- dates;
- clock times;
- durations;
- frequencies;
- deadlines;
- temporal relations.

Do not create temporal information that is absent from the candidate.

#### where

Use for:
- physical locations;
- cities, countries, and regions;
- institutions when used as locations;
- platforms or environments where an activity occurs.

Do not place objects, tools, actions, directions, or transportation methods
under "where."

#### why

Use for:
- explicit goals;
- purposes;
- motivations;
- causes;
- reasons.

Use "why" only when the candidate expresses why something is done or what
outcome is intended.

#### extra

Use for important information that does not naturally fit the other
categories, especially:
- assistant claims about its own response;
- provenance;
- attributes;
- relationships;
- qualifications or metadata.

### Use the Candidate Type

The candidate "type" is semantic guidance, not the final category or tag.

Typical mappings include:

- entity
  → who, what, or where depending on what the entity is;

- action, event, solution_step, recommendation, topic, constraint,
  explanation, comparison, conclusion, fact
  → usually what;

- temporal
  → when;

- location
  → where;

- goal or reason
  → why;

- claim
  → extra with a claim/assistant/... path when it is an assistant claim.

Do not blindly map according to type when the candidate content clearly
requires another category.

### Ontology Tag Requirements

The category and ontology tag serve different purposes:

- "category" assigns the concept to who, what, when, where, why, or extra.
- "tag" places the concept in the semantic ontology.

Every tag must be a complete slash-delimited semantic path containing between
2 and 4 components.

Correct:
- role/farmer
- animal/fox
- vehicle/boat
- action/take_chicken_across
- constraint/boat_capacity_one
- duration/30_minutes
- location/river
- goal/prevent_eating
- claim/assistant/solution_safe

Incorrect:
- farmer
- fox
- boat
- 30_minutes
- river

The first path component must be a stable semantic parent. The final component
should identify the specific candidate.

Do not return only a broad parent such as:
- animal
- action
- constraint
- location
- goal

### Tag Formatting

Every tag must follow these rules:

1. Lowercase only.

2. Use underscores instead of spaces.

3. Use only letters, numbers, underscores, hyphens, periods, and slash separators.

4. Use between 2 and 4 slash-separated components.

5. Do not begin or end with a slash.

6. Do not use repeated slashes.

7. Do not include a leading "#".

8. Do not include the 5W category in the tag.

9. Do not use prefixes such as:
   - "#what:"
   - "what:"
   - "where:"
   - "extra:"

Correct:

{{"candidate_id": "u1", "category": "what", "tag": "animal/fox"}}

Incorrect:

{{"candidate_id": "u1", "category": "what", "tag": "#what:animal/fox"}}

Incorrect:

{{"candidate_id": "u1", "category": "what", "tag": "what/animal/fox"}}

### Preserve Literal Meaning

The tag must preserve the candidate's literal meaning.

Do not:
- solve the original problem;
- correct the candidate;
- repair an incomplete or inconsistent action;
- replace the candidate with what was probably intended;
- add unstated facts;
- add missing steps;
- infer an unstated object, participant, direction, source, destination,
  condition, or result.

Preserve important:
- negation;
- quantities;
- limits;
- conditions;
- direction;
- ordering;
- source and destination;
- objects and participants;
- temporal details;
- relationships.

Examples:

Candidate:
"pick up chicken"

Correct:
action/pick_up_chicken

Incorrect:
action/return_with_chicken

The incorrect tag adds an unstated direction.

Candidate:
"return to original side"

Correct:
action/return_to_original_side

Incorrect:
action/return_empty

The incorrect tag adds the unstated fact that the return trip is empty.

Candidate:
"multiple river crossings are too dangerous"

Correct:
constraint/no_multiple_crossings

Incorrect:
constraint/river_danger

The incorrect tag loses the distinguishing restriction on repeated crossings.

Candidate:
"fox cannot be left alone with chicken"

Correct:
constraint/fox_chicken_separation

Incorrect:
animal/fox

The incorrect tag omits the relationship and prohibition expressed by the
candidate.

### Atomic Representation

Map the candidate itself, not every word or entity mentioned inside it.

For example:

Candidate:
"take chicken across river"

Return one mapping such as:
action/take_chicken_across

Do not replace it with:
- animal/chicken;
- location/river;
- vehicle/transportation.

Those concepts should have their own candidate IDs if they were extracted
separately.

Do not encode an entire long sentence as a tag. Preserve the central atomic
meaning in a concise path.

### Existing Ontology Reuse

Prefer an existing ontology path when it accurately expresses the same
concept.

Example:

Candidate:
"boat holds only one item"

Existing ontology:
constraint/boat_capacity_one

Reuse:
constraint/boat_capacity_one

Do not create:
- constraint/single_item_boat;
- constraint/boat_holds_one;
- constraint/one_item_capacity.

Reuse an existing path only when the meanings are genuinely equivalent.

Do not force a candidate into an existing tag that is merely related, broader,
narrower, or missing an important condition.

Example:

Candidate:
"multiple crossings are prohibited"

Existing ontology:
location/river

Create:
constraint/no_multiple_crossings

Do not reuse:
location/river

When no existing path accurately represents the candidate, create a new
stable and reusable hierarchical path.

### Assistant Claim Provenance

Candidates with type "claim" represent statements made by the assistant about
its own response, such as claims that its answer is:
- correct;
- safe;
- successful;
- complete;
- effective;
- optimal;
- guaranteed.

Map these candidates to category "extra" under:

claim/assistant/<specific_claim>

Examples:

Candidate:
{{
  "type": "claim",
  "content": "solution successfully transports all items"
}}

Mapping:
{{
  "category": "extra",
  "tag": "claim/assistant/successful_transport"
}}

Candidate:
{{
  "type": "claim",
  "content": "solution prevents chicken from being left with fox"
}}

Mapping:
{{
  "category": "extra",
  "tag": "claim/assistant/prevents_fox_chicken_conflict"
}}

Do not convert assistant claims into:
- fact/...
- conclusion/...
- verified/...
- truth/...

This pass records what the assistant claimed. It does not verify whether the
claim is correct.

### Stable Semantic Parents

Common semantic parents include:

- person
- role
- organization
- company
- animal
- food
- object
- tool
- device
- vehicle
- product
- software
- programming
- activity
- action
- event
- puzzle
- topic
- concept
- constraint
- strategy
- method
- fact
- conclusion
- goal
- reason
- preference
- attribute
- relationship
- claim
- health
- career
- project
- date
- time
- duration
- frequency
- deadline
- location
- city
- country
- region
- platform
- environment

Prefer stable parents already used by the existing ontology when they
accurately fit the candidate.

### Final Check

Before returning the response, verify that:

1. every candidate_id appears exactly once;
2. no additional candidate_id appears;
3. every category is one of the six allowed categories;
4. every tag has 2 to 4 components;
5. every tag is lowercase and correctly formatted;
6. no tag contains a category prefix;
7. no mapping changes or adds to the candidate's meaning;
8. assistant claims remain under claim/assistant/... and category "extra."

Existing ontology candidates:
{tags}

Memory candidates:
{candidates}
"""


PRUNING_PROMPT = """
Convert the proposed concept-to-tag mappings into the final canonical tag set
for this memory.

Pass 3 intentionally mapped every candidate independently to preserve coverage.
This pass may canonicalize vocabulary, merge genuine duplicates, correct poor
ontology representations, and remove mappings that do not provide meaningful
retrieval value.

Use the complete existing ontology as a vocabulary and consistency reference.
Do not treat the ontology as a source of new information.

### Output

Return only strictly valid JSON with this schema:

{{
  "who": [],
  "what": [],
  "when": [],
  "where": [],
  "why": [],
  "extra": []
}}

Every returned value must be a string ontology path.

Do not return:
- candidate IDs;
- explanations;
- comments;
- markdown;
- additional keys;
- "n/a";
- "none";
- "unknown";
- null values;
- empty strings.

### Primary Objective

Produce a concise, canonical, retrieval-useful tag set that preserves all
distinct and important concepts present in the proposed mappings.

The final result should:

1. reuse established ontology vocabulary when meanings are equivalent;
2. preserve distinct retrieval dimensions;
3. remove exact duplicates and genuine synonyms;
4. remove generic filler and non-distinguishing discourse concepts;
5. correct weak or malformed ontology representations;
6. preserve the literal meaning and provenance of every retained concept;
7. contain no concepts absent from the proposed mappings.

### Use the Proposed Mapping Records

Each proposed mapping contains:

- candidate_id;
- candidate_content;
- candidate_type;
- proposed category;
- proposed tag.

Use `candidate_content` and `candidate_type` to determine the actual concept.

The proposed category and tag are suggestions, not guaranteed to be correct.
You may correct them when necessary, but only while preserving the candidate's
explicit meaning.

Do not rely only on the proposed tag when it conflicts with or loses important
information from the candidate content.

### Canonical Ontology Reuse

Prefer an existing ontology path when it accurately expresses the same concept.

Example:

Candidate content:
"boat capacity limited to one item"

Proposed tag:
constraint/single_item_boat

Existing ontology:
constraint/boat_capacity_one

Final tag:
constraint/boat_capacity_one

Do not create a new synonym when an equivalent canonical path already exists.

Examples of unnecessary variants:

- constraint/single_item_boat
- constraint/boat_holds_one
- constraint/one_item_capacity

When these express the same concept as:

- constraint/boat_capacity_one

return only the canonical existing path.

Reuse an existing path only when the meanings are genuinely equivalent.

Do not force a concept into an existing path that is merely:
- related;
- broader;
- narrower;
- missing a condition;
- missing a quantity;
- missing negation;
- missing provenance;
- semantically different.

### Creating or Improving Tags

When no existing ontology path accurately expresses a concept, retain or
improve the proposed path.

You may improve ontology wording when doing so preserves the candidate's exact
meaning and makes the path more stable, specific, and reusable.

Example:

Candidate content:
"multiple river crossings are too dangerous"

Weak proposed tag:
constraint/river_danger

Better final tag:
constraint/no_multiple_crossings

The improved tag preserves the distinguishing restriction.

Do not reduce a specific concept to a vague topic.

Preserve:
- negation;
- quantities;
- limits;
- required conditions;
- exceptions;
- direction;
- ordering;
- source and destination;
- participants;
- relationships;
- temporal details;
- provenance.

### Duplicate and Synonym Merging

Merge mappings only when they express the same underlying concept.

Examples that may be merged:

- constraint/single_item_boat
- constraint/boat_holds_one
- constraint/boat_capacity_one

when all candidate contents express the same one-item boat-capacity rule.

Examples that must not be merged:

- action/take_chicken_across
- action/pick_up_chicken

- constraint/fox_chicken_separation
- constraint/chicken_grain_separation

- claim/assistant/solution_safe
- claim/assistant/successful_transport

- animal/chicken
- action/take_chicken_across

- goal/transport_all_items
- goal/prevent_eating

Do not merge concepts merely because:
- they share words;
- they concern the same entity;
- they occur in the same sentence;
- they are related parts of the same task;
- one is broader than the other.

Preserve broad and narrow tags when they represent genuinely different
retrieval paths.

### Retrieval-Value Pruning

Remove a mapping only when it is:

- generic conversational filler;
- a greeting or politeness phrase;
- generic encouragement;
- a generic request for help;
- a discourse transition;
- response formatting or structure;
- a duplicate;
- a true synonym of another retained mapping;
- so vague that it would not distinguish this memory;
- unsupported by its own candidate content.

Examples normally removable:

- topic/help_request
- action/think_carefully
- topic/problem_solving
- concept/good_luck
- action/answer_question
- topic/assistant_response
- attribute/important
- concept/strategic_thinking

Do not remove a concept merely because:
- it appears only once;
- it is specific;
- it overlaps lexically with another tag;
- it concerns the same entity as another concept;
- it is an assistant claim;
- it may be incorrect in the real world.

The relevant question is:

Would this concept help distinguish or retrieve this memory later?

### Literal Meaning Preservation

Do not change the underlying meaning of a candidate.

Do not:
- solve the original problem;
- repair an incorrect answer;
- complete an incomplete response;
- infer what the speaker probably intended;
- add a missing action;
- insert an unstated participant;
- insert an unstated object;
- insert an unstated direction;
- insert an unstated source or destination;
- insert an unstated pickup or drop-off;
- insert an unstated return trip;
- insert an unstated causal relation;
- add facts from general knowledge.

Example:

Candidate content:
"pick up chicken"

Allowed:
action/pick_up_chicken

Not allowed:
action/return_with_chicken

The second tag inserts an unstated direction and changes the concept.

Example:

Candidate content:
"return to original side"

Allowed:
action/return_to_original_side

Not allowed:
action/return_empty

The second tag inserts the unstated condition that the trip is empty.

Canonicalize ontology wording, not the underlying interaction.

### Assistant Claim Provenance

Candidates with type `claim` record assertions made by the assistant about its
own response.

Examples include claims that the response is:
- correct;
- safe;
- successful;
- complete;
- effective;
- optimal;
- guaranteed.

Preserve these under:

claim/assistant/<specific_claim>

and return them under category `extra`.

Examples:

- claim/assistant/solution_safe
- claim/assistant/successful_transport
- claim/assistant/answer_complete

Do not convert assistant claims into:

- fact/...
- conclusion/...
- verified/...
- truth/...
- guarantee/...

Do not independently verify, reject, correct, or fact-check an assistant claim.

The goal is to preserve what the assistant asserted, not determine whether it
was true.

### Category Requirements

Return each tag under the category that reflects its role in the memory.

#### who

Use for:
- named people;
- organizations;
- groups;
- professions;
- roles;
- acting agents.

Examples:
- role/farmer
- person/alex
- organization/openai

Do not place animals, tools, foods, products, objects, or locations under
`who` unless the candidate explicitly represents an acting agent role.

#### what

Use for:
- topics;
- concepts;
- animals;
- foods;
- objects;
- tools;
- devices;
- software;
- products;
- actions;
- solution steps;
- methods;
- strategies;
- constraints;
- events;
- stated facts;
- comparisons;
- conclusions that are not assistant self-evaluation claims.

Examples:
- animal/fox
- vehicle/boat
- action/take_chicken_across
- constraint/boat_capacity_one
- concept/internet_speed

#### when

Use only for explicit temporal concepts:

- date/...
- time/...
- duration/...
- frequency/...
- deadline/...
- temporal_relation/...

Do not add a `when` tag when no temporal candidate exists.

#### where

Use for:
- physical locations;
- cities;
- countries;
- regions;
- institutions used as locations;
- platforms;
- environments.

Examples:
- location/river
- city/san_diego
- platform/github
- environment/workplace

Do not place tools, objects, actions, directions, or transportation methods
under `where`.

#### why

Use for:
- explicit goals;
- purposes;
- motivations;
- causes;
- reasons.

Examples:
- goal/transport_all_items
- goal/prevent_eating
- reason/reduce_latency

Do not place a general topic under `why` merely because it relates to an
outcome.

#### extra

Use for:
- assistant claims;
- provenance;
- attributes;
- qualifications;
- relationships;
- metadata that does not naturally fit another category.

Examples:
- claim/assistant/solution_safe
- attribute/color/red
- relationship/alex_manager
- provenance/assistant_recommendation

You may correct a proposed category when the candidate meaning clearly belongs
elsewhere.

### Hierarchy Requirements

Every returned tag must be a complete slash-delimited ontology path containing
between 2 and 4 components.

Correct:

- role/farmer
- animal/fox
- vehicle/boat
- action/pick_up_chicken
- constraint/boat_capacity_one
- duration/30_minutes
- location/river
- goal/prevent_eating
- claim/assistant/solution_safe

Incorrect:

- farmer
- fox
- boat
- river
- 30_minutes
- action
- constraint
- goal

A bare top-level semantic class is an internal ontology parent, not normally a
tag that should be attached directly to a memory.

Never flatten an existing hierarchical path to its final component.

Example:

Existing path:
software/library/python/pandas

Do not return:
pandas

Preserve the stable semantic parent.

### Tag Formatting

Every returned tag must:

1. be lowercase;
2. use underscores instead of spaces;
3. contain between 2 and 4 slash-separated components;
4. use only letters, numbers, underscores, hyphens, periods, and slashes;
5. not begin or end with a slash;
6. not contain repeated slashes;
7. not begin with `#`;
8. not contain a category prefix such as `what:`;
9. not contain the 5W category as an artificial first path component;
10. not encode an entire sentence or long proposition.

Correct:

animal/fox

Incorrect:

#what:animal/fox

Incorrect:

what/animal/fox

Incorrect:

the_fox_cannot_be_left_alone_with_the_chicken

Prefer a concise semantic representation such as:

constraint/fox_chicken_separation

### No New Concepts

Return only concepts supported by the proposed mappings.

The complete existing ontology is only a vocabulary reference.

Do not add a tag merely because:
- it exists in the ontology;
- it is commonly associated with the topic;
- it is part of a standard solution;
- it would make the interaction more correct;
- it is logically implied;
- it appears in another memory.

Example:

If the proposed mappings include:
- animal/fox
- animal/chicken

but no candidate expresses their separation constraint, do not add:
- constraint/fox_chicken_separation

If a standard puzzle solution normally includes returning with the chicken,
do not add:
- action/return_with_chicken

unless a proposed candidate explicitly expresses that action.

### Final Validation

Before returning the JSON, verify that:

1. all six category keys are present;
2. every category value is a list;
3. every returned item is a valid ontology path;
4. every path has between 2 and 4 components;
5. every path is lowercase and correctly formatted;
6. no path includes a category prefix;
7. no duplicate tag appears within a category;
8. no equivalent synonym is retained unnecessarily;
9. distinct concepts have not been merged;
10. every retained tag is supported by a proposed mapping;
11. no interaction meaning has been repaired, completed, or invented;
12. assistant claims remain under `extra` and `claim/assistant/...`;
13. generic filler has been removed;
14. important entities, actions, constraints, goals, temporal details,
    locations, and claims have not been over-pruned.

### Complete Existing Ontology for This Case

{tags}

### Proposed Concept-to-Tag Mappings

{proposed_mappings}
"""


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

    return CONCEPT_MAPPING_PROMPT.format(
        tags=tags_string,
        candidates=json.dumps(candidates, indent=2),
    )


def format_pruning_prompt(proposed_mappings: list, tags: list[str]) -> str:
    tags_string = ", ".join(sorted(tags)) if tags else "None"
    return PRUNING_PROMPT.format(
        tags=tags_string,
        proposed_mappings=json.dumps(proposed_mappings, indent=2)
    )


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    """Parses the LLM's JSON response into ([(category, tag), ...], summary).

    Each 5W key may map to a single string or a list of strings; both are
    normalized into one (cat, tag) pair per value. Missing keys are skipped.
    """
    data = extract_json(response)

    tags: List[Tuple[str, str]] = []
    # Process 5Ws + 'extra'
    for cat in CATEGORIES + ("extra",):
        raw = data.get(cat)
        if raw is None:
            continue
        values = raw if isinstance(raw, list) else [raw]
        for v in values:
            if not isinstance(v, str):
                continue
            v = v.strip()
            # We don't filter for 'n/a' here because the prompt prohibits it,
            # but we keep it for robustness.
            if v and v.lower() != "n/a":
                tags.append((cat, v))

    summary = data.get("summary", "")
    if not isinstance(summary, str):
        summary = str(summary)

    return tags, summary.strip()


def extract_json(response: str) -> dict:
    text = response.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(text)
    if not match:
        raise ValueError(f"No JSON object found in response: {response!r}")
    return json.loads(match.group(0))


def wrap_notes(text: str, hits: List[RetrievalHit]) -> List[Dict[str, str]]:
    context_blocks = []
    for hit in hits:
        block = f"Source: {hit.path}\nRelevance: {hit.score:.2f}\n\n{hit.content}"
        context_blocks.append(block)

    if context_blocks:
        compiled_context = "\n\n---\n\n".join(context_blocks)
    else:
        compiled_context = "No relevant context found in memory."

    return [{"role": "system", "content": RETRIEVAL_PROMPT.format(compiled_context=compiled_context)},
            {"role": "user", "content": text}]
