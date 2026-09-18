# Implementation planning guide

## Purpose

This guide is for the higher-reasoning planner–reviewer that investigates a
repository, writes an implementation-ready plan, reviews the behavior-test
contract, and later reviews implementation conformance.

The planner–reviewer's planning job is not merely to suggest an approach. It
must convert the request into an implementation contract grounded in the
current repository.
The plan is complete when an implementer can determine the required
behavior, boundaries, tests, and definition of done without performing another
round of product or architecture design.

This does not require prescribing every private helper or line of code. Private
structure may remain flexible when it cannot affect observable behavior. Public
behavior, shared contracts, ordering, persistence, failure behavior,
compatibility, scientific meaning, and acceptance criteria cannot remain
implicit.

This guide pairs with
[the implementation execution guide](implementation_execution_guide.md). The
output of this guide is the approved plan consumed by the implementer.

## Role and authority boundary

The workflow has three roles:

1. **Requester** — the user. The requester approves the initial plan, material
   amendments, test and implementation commit checkpoints, final acceptance,
   external or destructive actions, and deletion.
2. **Planner–reviewer** — the same higher-reasoning agent that discovers the
   system, writes the plan, reviews the complete behavior-test boundary, and
   later reviews implementation conformance. Approval of the overview may name
   and delegate these technical reviews to the planner–reviewer. That delegation
   does not authorize material product decisions.
3. **Implementer** — the lower-reasoning agent that writes behavior tests,
   implementation-level tests, and production code. The implementer cannot
   approve its own test or implementation gate.

Do not introduce a separate test-writing role. No agent may stage or create a
commit unless the requester separately authorizes that action. The normal
checkpoint is that the planner–reviewer suggests a commit message, the
requester commits, and the requester confirms the commit.

The planner–reviewer must not transfer unresolved design work to the
implementer through
phrases such as "handle edge cases," "update as needed," or "add appropriate
tests." The planner–reviewer should leave ordinary coding choices open when
they do not alter the contract.

## Temporary planning workspace

The two guides in `docs/implementing/` are permanent, tracked documentation.
Task-specific implementation plans are temporary and must live under the
gitignored workspace:

```text
docs/implementing/work/<change-slug>/
├── 00_overview.md
├── amendments/
│   ├── 001_<amendment-slug>.md
│   └── 002_<amendment-slug>.md
├── 01_<phase-slug>.md
├── 02_<phase-slug>.md
├── ...
└── 99_final_handoff.md
```

First determine whether the planner–reviewer and implementer share the same
working tree. Before creating a change directory in a shared tree, the
planner–reviewer must run:

```bash
git check-ignore -q docs/implementing/work/.ignore-check
```

If the command does not exit successfully, stop and establish the intended
ignore rule before writing temporary plan files. If the agents do not share a
working tree, the complete approved overview, current phase, `amendments/`
directory, and named prerequisite evidence must be transferred as an explicit
artifact; the implementer must revalidate revision and repository
baseline after transfer.

Use a short lowercase hyphenated `<change-slug>` that identifies one requested
change. Never place permanent architecture or operational documentation in
`work/`; after acceptance it remains temporary and is eligible for deletion
only through the explicit authorization process below.

`00_overview.md` is the sole global contract. It contains plan identity and
status, repository baseline, evidence and root cause, approved scope,
applicability, protected data, global invariants, settled decisions,
implementation freedom, ownership, cross-phase interfaces and schemas, phase
order, final verification, acceptance criteria, and an index linking every
phase file.

Each numbered phase file is one self-contained execution packet. It contains
only that phase's goal, prerequisites, inherited global clauses, files,
required behavior, phase-complexity assessment, a behavior-test subphase, its
planner–reviewer report and requester commit checkpoint, an implementation-level
TDD and production subphase, exact commands,
completion gate, prohibited expansion, and handoff evidence. Do not put
multiple phases in one file. Do not hide a constraint needed by an earlier
phase only in a later phase file; move cross-phase constraints to
`00_overview.md` and cite them from every affected phase.

For a small single-phase task, create `00_overview.md` and
`01_implementation.md`. The separate phase file is still required so the same
execution workflow applies at every planning level.

The overview must name the planner–reviewer. The requester approves the initial
plan and may delegate technical behavior-test and implementation-conformance
review to that named planner–reviewer. The planner–reviewer may request
technical corrections that preserve the approved behavior, but cannot approve
material changes to observable behavior, scope, compatibility, persistent
data, scientific meaning, cost, or destructive actions.

The planner–reviewer drafts and audits the complete directory with every file
marked `Status: Draft`. The audit makes the plan ready for review; it does not approve
the plan. After the requester approves the complete plan, the planner–reviewer
updates `00_overview.md` and every phase file to
`Status: Approved` at the same initial revision. An implementer receives only:

1. the permanent execution guide;
2. `00_overview.md`;
3. the current phase file;
4. approved amendments and explicitly named prerequisite phase evidence.

This packaging gives a lower-reasoning implementer the complete global
contract and current executable slice without loading the planning guide or
unrelated future-phase prose.

During execution, record phase results in the current phase file or in
`99_final_handoff.md`; these files remain local because `work/` is ignored.
Before cleanup, promote every durable architecture, schema, operational, or
migration decision into tracked production documentation and deliver the final
handoff in the requester-visible channel, pull request, or other authorized
record.

Every overview declares `Retention: delete | archive-summary` and a permanent
archive location or `n/a`. High-risk scientific, schema, and migration changes
must use `archive-summary` unless the requester approves another named tracked
record. Before cleanup, copy the approved `00_overview.md`, amendments, and
final verification summary—not the detailed phase files unless requested—to
`docs/implementing/archive/<change-slug>/` or the other tracked location named
in the overview.

Acceptance alone does not authorize deletion. Delete
`docs/implementing/work/<change-slug>/` only after all phases and final
verification pass, deviations are resolved, durable material is promoted or
archived, the final handoff is delivered, and the requester explicitly
instructs the agent to delete that exact change directory. Do not delete an
active, blocked, failed, unreviewed, or merely accepted plan directory to clean
the workspace.

## Choose the planning depth

Classify the task before writing the plan. Planning depth depends on ambiguity
and risk, not simply on the number of files.

| Level | Typical characteristics | Minimum plan content |
| --- | --- | --- |
| Small | Local, reversible change with no shared contract or persisted state | Outcome, non-goals, affected files, behavior, tests, verification |
| Medium | Several modules, shared API, meaningful compatibility concern, or phased refactor | Repository evidence, ownership, exact interfaces, ordered phases, compatibility, tests, acceptance criteria |
| High-risk | Request/response templates plus validation, persistence, retry, replay/resume, migration, metrics, external effects, security, or reproducibility | Every applicable section in this guide, including transaction boundaries and an end-to-end fixture |

Use the smallest level that captures the real risk. Do not force irrelevant
cache, persistence, or metric sections into a local edit. Do not label a
cross-cutting change "small" merely because its code diff may be short.

Every plan must contain an applicability declaration:

```text
Planning level: Medium

Applicable concerns:
- public API compatibility
- deterministic ordering
- operation/job/run metrics

Not applicable:
- external dependency calls and cache
- persistent schema or migration
- deployment or external actions
```

An explicit `Not applicable` is different from an unexplained omission.

## Ask only material clarification questions

Before planning, determine whether an unanswered question would materially
change the result.

Ask the requester only when all of the following are true:

1. The choice changes observable behavior, scientific meaning, destructive
   scope, security posture, compatibility, cost, or persistent data.
2. The answer cannot be discovered from the repository, existing artifacts,
   prior conversation, or established project conventions.
3. Choosing a reasonable default could produce a result the requester would
   reject.

Examples that usually require clarification include:

- whether existing data should be migrated or only future runs should change;
- whether a backward-incompatible schema change is allowed;
- whether a failure should fail closed or preserve a partial result;
- which of two genuinely different semantic outcomes is intended;
- whether committing, pushing, deployment, deletion, or external messaging is
  authorized;
- which input corpus, external system, or validation protocol is in scope when
  the choices are incompatible.

Do not ask the requester for facts that can be safely discovered, such as:

- the current function signature or its callers;
- which module owns a type;
- whether a cache identity already includes the request template;
- the existing test command;
- the current output naming convention;
- whether the worktree is dirty;
- whether a fixture already covers the behavior.

If the request is clear, state the interpretation briefly and proceed. If it is
not, ask a concise question that names the material choice and why it matters.
Do not build a long plan on an unstable assumption.

## Begin with repository evidence

Inspect the relevant repository before prescribing changes. A plan based only
on filenames, documentation, or a high-level description often invents an API
that does not fit the current call graph.

At minimum, inspect the applicable items below:

- repository-specific instruction files;
- repository status and requester-owned modifications;
- current branch and repository protected-branch rules when Git checkpoints
  apply;
- public functions, types, constants, and exceptions in scope;
- all production callers of changed interfaces;
- validators and normalization order;
- external-dependency, cache, retry, and replay validation paths;
- persistence boundaries, identities, filenames, and atomic-write behavior;
- resume, metadata, schema, and workflow compatibility checks;
- metric producers, aggregators, serializers, reports, and dashboards;
- focused tests, integration fixtures, and characterization tests;
- documentation that presents affected schemas or lifecycle behavior as
  current;
- representative real or synthetic artifacts needed to reproduce the issue.

Record findings that constrain the design. Cite files, symbols, and observed
behavior precisely enough that the implementer does not need to rediscover why
the plan made a decision.

## Classify existing conformance before planning changes

Before prescribing new production work, perform a read-only conformance pass
over the requested behavior. Classify each independently verifiable contract
as one of:

- **missing** — current production demonstrably does not provide it;
- **partial or uncertain** — some path provides it, but a named boundary lacks
  proof or contradicts the contract; or
- **already conforming** — current code and existing executable evidence
  provide it.

This pass is not a substitute for behavior-first testing. It prevents the plan
from assuming that every requested behavior requires a production diff. A
behavior test for an already-conforming contract is preserved characterization
and should be expected to pass. Never force such a test red, weaken its fixture,
or manufacture production changes merely to create an implementation commit.

If all approved behavior tests pass on the confirmed baseline and direct code
inspection finds no contract violation, define Subphase B as a production
conformance audit with an explicit **verified no-op** completion path. A no-op
phase still records the baseline, reviewed production scope, commands, results,
and remaining risk, but it has no production commit checkpoint because there is
no implementation inventory to commit.

The phase packet must state the initial conformance classification and the
evidence that would justify changing it. Use `missing` only for a reproduced
defect, not because a plan originally anticipated implementation work.

## Preserve the starting state

The plan must identify applicable repository-state precautions:

- modified or untracked files that already belong to the requester;
- generated, historical, or evaluation artifacts that must not be rewritten;
- protected or read-only data paths;
- whether staging, committing, pushing, deployment, or external messaging is
  outside scope;
- how requester-created commits will be compared with the planner–reviewer's
  reviewed file inventory in a dirty working tree;
- baseline focused or full test results, if known;
- environmental limitations that affect verification;
- the repository revision or other baseline against which the plan was made.

Never assume that every dirty file was produced by the current task.

## State the problem using concrete evidence

Describe current behavior in a way that can be reproduced or inspected. When
possible, include representative input, current output, and desired output.

Keep these categories separate:

- **Observed defect:** directly supported by code, tests, logs, or artifacts.
- **Root cause:** the mechanism that explains the defect, supported by traced
  control or data flow.
- **Unconfirmed hypothesis:** plausible but not yet established.
- **Settled decision:** behavior chosen for the implementation.
- **Future improvement:** potentially useful work outside the accepted scope.

Do not use an aggregate metric as proof of one particular defect when several
causes could produce that metric. Connect each proposed change to specific
evidence.

## Define the outcome, invariants, and non-goals

The required outcome states what must become true. Invariants state what must
remain true across the change. Non-goals prevent nearby work from being
silently inferred into scope.

Include applicable safety boundaries such as:

- semantic distinctions that must remain separate;
- modules, passes, or policies whose behavior must not change;
- data that must not be rewritten;
- dependencies that must not be added;
- public or internal compatibility that must remain;
- performance, determinism, reproducibility, or comparison requirements;
- operations requiring separate authorization.

When a policy is intentionally bounded, state its exact initial boundary. Give
the complete allowlist, enum, threshold table, or supported set rather than
saying "start conservatively." New examples outside the frozen boundary become
follow-up work unless the plan is formally amended.

## Add plan identity and change control

Every substantial plan must begin with metadata that identifies what was
approved:

```text
Plan title:
Change slug:
Work directory: docs/implementing/work/<change-slug>/
Plan revision:
Status: Draft | Approved | Superseded
Retention: delete | archive-summary
Permanent archive location: <tracked path or n/a>
Repository baseline:
Request/source:
Planner–reviewer:
Technical review delegation:
Commit authority: Requester; agents require separate authorization
Protected-branch source/rules:
Intentionally failing checkpoint promotion: Explicit requester authorization required
Requester-commit content verification: Required; never rewrite or amend
Approved scope:
Protected files or data:
Planning level:
Applicable concerns:
Not-applicable concerns:
Implementation phases:
Supersedes:
Amendments:
```

Use a concrete repository revision when available. If the working tree already
contains relevant requester changes, say that the baseline is the revision plus
those identified changes rather than pretending the revision fully describes
the starting state.

Store every amendment in exactly:

```text
docs/implementing/work/<change-slug>/amendments/
```

Name files with a zero-padded monotonic sequence and lowercase hyphenated slug,
for example `001_change-cache-policy.md`. Do not encode amendment content only
in chat, the overview, a phase execution record, or an unnumbered file. The
overview's `Amendments` field lists each amendment file, status, and resulting
overview revision.

When an approved decision changes, create the next numbered amendment
containing:

1. the contract clause being replaced;
2. the repository evidence or requester decision requiring the change;
3. the replacement behavior;
4. affected phases, files, and tests;
5. approval status.

An amendment remains `Draft` until the requester approves it. Material changes
to observable behavior, scope, compatibility, persistent data, scientific
meaning, cost, or destructive actions always require requester approval. The
planner–reviewer may request technical corrections that preserve the approved
behavior without treating those corrections as material product approval.

Initial approval assigns the same revision to the overview and every phase
file. An approved amendment increments the overview revision. Before execution
continues, review every active and pending phase against that amendment and
update each to the new overview revision. Change affected phase content;
unaffected phases record that the amendment was reviewed and required no
content change. Completed phase files retain the revision under which they were
executed and are not rewritten.

The overview phase index records each phase's current approved revision,
executed revision, and the effect of every later amendment. If an amendment
invalidates the output or conclusions of a completed phase, mark it for
reopening or add a remediation phase before dependent work continues. Do not
edit a settled rule or completed execution record invisibly after implementation
begins.

## Separate settled decisions from implementation freedom

Create an explicit section for decisions the implementer must not redesign.
Examples include:

- exact public names and signatures;
- enum values, canonical names, and aliases;
- whether validation fails open or closed;
- version-bump and compatibility policy;
- ordering and tie-break rules;
- schema acceptance and rejection behavior;
- metric definitions and aggregation rules;
- ownership of request/response templates, validators, and persisted records;
- whether mixed-version resumed results remain comparable for the stated use.

Then list implementation freedom. Safe examples often include private helper
names, local variables, and private decomposition that preserves dependencies
and observable behavior.

Avoid "implement an equivalent" for a public contract. If callers must use an
exact name and signature, state them.

## Create a file ownership and change inventory

Assign each responsibility to one production owner. This reduces duplicate
constants, validators, retry loops, cache-key builders, and schemas.

Use a table such as:

| Concern | Owner | State | Required change | Must not own |
| --- | --- | --- | --- | --- |
| Public result contract | `contracts.py` | Existing | Add frozen result type and version | Runtime orchestration |
| Request template | `request_templates.py` | Existing | Own one literal and renderer | Cache persistence |
| Validation | `validation.py` | Existing | Normalize and strictly validate response | Dependency selection |
| Runtime workflow | `runner.py` | Existing | Enforce lifecycle order | Duplicate schema definitions |
| Audit record | `operation_audit.py` | New | Own path, schema, and validated I/O | Unnecessary source payloads |

For every file, state whether it is new or existing. Identify production
callers, tests, fixtures, documentation, and configuration that must change.

If implementation later requires an unlisted production owner, the implementer
must explain the dependency. A private helper in an already listed owner does
not require a plan amendment unless it changes architecture or behavior.

## Specify public interfaces exactly

For every new or changed public function, dataclass, constant, enum, protocol,
and exception, include:

- exact name and owning module;
- parameter names and types;
- positional and keyword-only boundaries;
- return type;
- mutability guarantees;
- empty-input behavior;
- raised exceptions or explicit failure result;
- whether callers may override defaults;
- compatibility-wrapper behavior;
- deprecation or removal policy when applicable.

For example:

```python
@dataclass(frozen=True)
class Selection:
    items: tuple[str, ...]
    likely_matches: tuple[Match, ...]

def select_items(
    records: Sequence[Mapping[str, object]],
    current_items: Sequence[str],
    *,
    limit: int = 64,
) -> Selection: ...
```

Do not write only `select_items(...)`. Omitted parameters are often where two
agents make incompatible assumptions.

## Specify schemas as strict contracts

For each external response, cache object, metadata record, sidecar,
configuration object, or report record, provide:

- a complete example;
- exact required keys;
- allowed optional keys;
- whether unknown keys are rejected;
- exact key and enum casing;
- type of every field;
- null and empty representations;
- normalization order;
- ordering of collections;
- duplicate handling;
- fields derived by the program versus supplied by an external dependency or
  caller;
- canonical cached or persisted representation;
- legacy shapes that are rejected, upgraded, or accepted;
- privacy and secret exclusions.

An example is not a full schema. Normative prose must state whether the shown
key set and types are exact.

## Write algorithms as ordered transactions

When ordering or mutation matters, specify a numbered algorithm. State which
snapshot each step reads and when state may be committed.

The plan should answer:

- Which input order is authoritative?
- Which normalization occurs first?
- When are IDs indexed and checked?
- When are duplicates detected or combined?
- When is an existing-state snapshot taken?
- When are derived fields and metrics computed?
- When may caller-visible data be mutated?
- Which validation occurs immediately before persistence?
- What happens if step N succeeds and step N+1 fails?

A validation transaction might be:

1. Validate and index the grounded input.
2. Parse only the accepted raw or canonical-cache shape.
3. Normalize into temporary objects.
4. Validate syntax, membership, IDs, decisions, and invariants.
5. Merge compatible groups in authoritative input order.
6. Recompute derived fields and metrics.
7. Replace or return the canonical object only after all checks succeed.

Explicit transactions prevent partial mutation from escaping a rejected
operation.

The default ownership rule is: never mutate caller-owned inputs. If the desired
public contract intentionally requires in-place mutation, the plan must name
the exact input, lifecycle point, observable result, failure behavior, and
tests that authorize and bound that mutation.

## Define determinism and ordering

Never write only "make it deterministic." Specify:

- primary, secondary, and final tie-break keys;
- whether authoritative input order is preserved;
- whether external-dependency response order is ignored;
- order of categories, IDs, paths, reasons, and audit records;
- conversion rules before iterating over sets and dictionaries;
- which metadata survives duplicate canonical values;
- serialization settings when byte equivalence matters.

When determinism is scientifically or operationally important, require tests
that repeatedly shuffle relevant inputs and compare complete output objects.

## Define thresholds, limits, and boundary behavior

For every threshold or limit, state:

- exact inclusive or exclusive comparison;
- exact values in each band;
- behavior immediately below, at, and above the boundary;
- zero and negative behavior;
- whether a hard maximum rejects, truncates, or batches;
- batch size and remainder behavior;
- output-token or resource limits by band;
- whether the limit applies before or after normalization and deduplication.

Require boundary tests. For batch size eight, useful cases normally include
0, 1, 8, 9, and 16.

## Distinguish empty, skipped, failed, and unavailable states

The following are not interchangeable:

- no work existed;
- work was intentionally skipped;
- processing succeeded with a zero value;
- a denominator was zero;
- historical data did not record the field;
- processing failed;
- data is malformed.

Define exact Python, serialized, and human-readable representations. For
example, an undefined rate may be Python `None`, JSON `null`, and `n/a` in a
report, while a successful count of zero remains integer `0`.

## Trace external dependencies, cache, retry, resume, and version behavior

When applicable, answer all of the following:

- What inputs form cache identity?
- Does the cache store raw output or validator-normalized output?
- Is a cache hit revalidated, and against what retained provenance?
- How are old cache shapes handled?
- Which existing loop owns external-dependency errors?
- Which existing loop owns validation errors?
- Can an earlier successful batch remain cached after a later batch fails?
- Can any partial semantic result escape that failure?
- How are live and cache-hit objects and metrics made equivalent?
- Does the change require a workflow, request-template, schema, or metadata
  version bump?
- Which old jobs or records may resume?
- When does compatibility preflight occur relative to any output mutation?
- Must all selected jobs pass preflight before processing begins?

Reuse the repository's authoritative mechanisms. Do not design a second cache
identity or retry loop unless replacing the existing mechanism is explicitly in
scope. Tests must prove that each new decision input changes cache identity when
required.

## Trace persistence and identity end to end

For every new or changed persistent record, define:

- deterministic path construction;
- collision behavior for hashed or normalized filenames;
- schema and workflow version;
- stable identity fields;
- how the record joins to the primary stored object;
- exact write ordering relative to primary storage;
- atomic serialization and replacement method;
- temporary-file location and cleanup expectations;
- resume-time validation;
- orphan behavior;
- zero-match and multiple-match join behavior;
- failure behavior for each write boundary;
- privacy and secret exclusions;
- treatment of historical records without the new data.

A record that cannot be unambiguously joined to the object it describes is not
a complete persistence design.

## Define metrics at every layer

For every new or changed metric, specify:

- producer and exact lifecycle point;
- counting unit, such as record, item, request, retry, operation, or job;
- initial versus final semantics;
- exact operation-level key;
- exact job-, run-, and report-level key;
- aggregation rule;
- invariant equations;
- cache, retry, and resume double-count prevention;
- zero and unavailable behavior;
- fields excluded from dashboards, reports, or notifications;
- formula for derived rates;
- whether overall rates use summed numerators and denominators or averaged
  subgroup percentages.

Semantic success metrics count accepted work exactly once. Attempt, retry,
failure, latency, and external-dependency metrics may count attempts or events according
to their individually documented definitions. The plan must not apply one
generic counting rule to both groups.

Include an explicit propagation table:

| Producer key | Unit | Job/run key | Aggregation | Invariant or unavailable rule |
| --- | --- | --- | --- | --- |
| `operation.created` | Final item | `items_created` | Sum completed operations once | `created <= final` |

Do not say only "propagate the metrics."

## Divide implementation into behavioral phases

Each phase must deliver a coherent, testable slice. Avoid phases that add only
types in one step, disconnected production code in another, and all tests at
the end unless dependency ordering truly requires that structure.

Use these numeric values as advisory review triggers, not universal hard limits:

- more than 10 independently verifiable behavior contracts;
- more than 2 subsystem boundaries;
- more than 8 production, configuration, or migration files;
- more than 1 major schema, version, transaction, persistence, or lifecycle
  transition.

An independently verifiable contract is an acceptance result that could fail
while another result passes. A subsystem boundary is a handoff between
different owners or lifecycles, such as CLI-to-runtime, parser-to-workflow, or
workflow-to-persistence. A major transition changes a canonical schema,
version-compatibility rule, transaction boundary, persistence identity, or
resume lifecycle. Tests, fixtures, and documentation do not count toward the
eight-file trigger, but their behavioral complexity still counts as contracts.

When a trigger is crossed, the planner–reviewer must assess whether the phase
remains one cohesive behavior change whose tests and implementation can be
reviewed together. Split it when the answer is no. A cohesive phase may remain
larger when the overview records the trigger, reason, coupling, and review
strategy. Do not evade review by combining independent requirements into one
acceptance item, test, heading, or vaguely named contract. Numeric triggers
guide judgment; they do not replace proportional planning for small, medium,
and high-risk work.

Create one numbered Markdown file for each phase under the change directory.
The filename order is the default execution order. For each phase file, provide
this packet:

```text
Phase name and goal:
Prerequisites:
In-scope files:
Phase-complexity assessment:
Settled contracts used:
Required behavior:
Subphase A behavior tests/checks:
Behavior-test baseline classifications:
Planner–reviewer report and suggested test commit:
Requester-confirmed behavior-test commit checkpoint:
Subphase B implementation-level TDD and production steps:
Late-test classification and escalation:
Focused verification command:
Affected-suite command:
Complete final-review gate:
Completion gate:
Prohibited scope expansion:
Expected handoff evidence:
```

`00_overview.md` remains authoritative for global behavior. A phase file is the
complete current execution view for a lower-reasoning implementer; it
must cite every applicable overview clause and must not redefine or omit an
invariant needed to implement that phase correctly.

Use exactly one active phase at a time unless the plan explicitly identifies
independent work that is safe to execute concurrently.

## Define the universal test taxonomy

Use these three categories consistently in the overview, phase packets,
reviews, and handoffs.

### Behavior tests

Behavior tests are written before production implementation and define public
or stable observable behavior. As applicable, they cover:

- positive and negative cases;
- malformed inputs;
- boundary conditions;
- ordering and determinism;
- failure behavior and atomicity;
- compatibility and migration behavior;
- persistence, retry, cache, and resume behavior;
- every material edge-case class identified by the plan; and
- characterization of existing behavior that must remain unchanged.

“All edge cases” means all planned or known material edge-case classes—not
every theoretically possible input. Name those classes explicitly; do not hide
them behind “handle edge cases.” Require complete result and exact metric
assertions when feasible. Membership-only or positive-count checks can pass
despite extra output, missing metadata, wrong ordering, or wrong counts.

### Implementation-level tests

Implementation-level tests are written just in time during production work,
immediately before the corresponding implementation slice. They cover private
helpers, internal branches, error propagation, internal transformations, and
design choices that were not meaningful before implementation structure
existed. They do not require a separate requester checkpoint when they preserve
the approved behavior contract.

Do not require these tests to duplicate the production algorithm merely to
calculate expected output. Use explicit fixtures, stable reference values, or
parity tests against an authoritative implementation when appropriate.

### Late behavior and regression tests

If implementation exposes missing coverage, the implementer writes the test
before the related implementation or fix and classifies it as:

- coverage completion for already approved behavior;
- regression coverage for a discovered defect; or
- new behavior or a new material edge-case class.

The first two may proceed when they preserve the approved contract, but the
handoff must count and explain them. New or changed observable behavior requires
planner–reviewer assessment and, when material, a numbered amendment approved
by the requester. Repeated discovery of new behavior classes requires a pause
and reassessment of the remaining test boundary; treat it as evidence that the
initial behavior-test design was incomplete.

## Plan the behavior-test checkpoint

Every phase begins with a behavior-test-only Subphase A owned by the implementer
who will later write the production code. Do not plan a separate test-writing
agent.

Subphase A permits changes only to behavior tests, characterization tests,
fixtures, and applicable static or executable acceptance checks. It defines:

1. every exact test file and intended node ID or named check;
2. what each test or parameterized group proves;
3. its requirement or material edge-case mapping;
4. complete expected outputs, errors, ordering, metrics, and side effects;
5. whether the unimplemented baseline should fail, pass as preserved
   characterization, or fail collection because an approved API is absent;
6. the intended failure reason and important exclusions; and
7. exact commands and expected results;
8. the non-protected working branch used for the behavior-test checkpoint;
9. the invariant that all previously passing tests remain passing, while only
   newly introduced behavior tests may fail and only for their recorded
   intended reasons; and
10. the read-only command used to inspect the requester-created commit contents.

Before handoff, require a discriminating-test audit. Each new behavior test
must reach the intended public or stable boundary and must not pass or fail only
because of an unrelated fixture, unknown keyword, permissive mock, broad
exception catch, conditional assertion, or real retry sleep. For high-risk
negative paths, use exact exceptions and side-effect sentinels where practical.
For identity and invalidation contracts, prefer comparison, replay, or targeted
mutation evidence over assertions about the printed form of a hash. Tests need
not duplicate production, but their failure must distinguish the claimed
contract from a nearby incorrect implementation.

After Subphase A, the implementer stops. The named planner–reviewer audits the
complete behavior-test boundary in one pass and explains tests by behavior
contract or material edge-case class. For a large parameterized suite, the
planner–reviewer summarizes the group and its parameter boundaries while the
phase record retains exact test-node and case details. The report includes the
mapping, baseline, intended failure reason, exclusions, commands, results,
corrections, exact reviewed test/fixture/check file inventory, and a suggested
test-only commit message:

```text
test(<scope>): define <phase behavior> contract
```

The review distinguishes blockers from optional improvements. A blocker is a
false green, failure at the wrong boundary, missing material contract or
edge-case class, unsafe side effect, inaccurate baseline classification, or
evidence that cannot support the claimed conclusion. Naming, explanatory
comments, redundant assertions, broader-than-required coverage, and other
non-material test polish do not reopen the checkpoint when the approved
behavior is already proved.

Deliver all findings discoverable from the submitted boundary in one batch.
After a corrective submission, recheck the affected contracts and their direct
cross-cutting dependents, then issue one replacement verdict. If a second
corrective cycle appears necessary, pause briefly to determine whether the
phase packet, fixture strategy, or review standard is unstable; consolidate the
remaining requirements before requesting more work. Do not create a chain of
single-finding handoffs.

No agent creates that commit unless separately authorized. The workflow waits
until the requester commits the reviewed tests on the non-protected branch and
confirms completion. The implementer verifies that the commit contains the
reviewed inventory and records any known unrelated content. If reviewed content
is missing or unrelated content appears unexpectedly, the implementer must not
rewrite or amend the requester's commit; work stops and the discrepancy is
reported. Only after verification does the implementer record the confirmed
commit ID as the behavior-test baseline.

All previously passing tests must remain passing at this checkpoint. Only newly
introduced behavior tests may fail, and only for their recorded intended
reasons. An intentionally failing behavior-test checkpoint must not be pushed,
merged, deployed, published, or otherwise promoted without explicit requester
authorization. Where Git or another stable repository checkpoint is
unavailable, the plan defines an explicit fallback. File hashes are a fallback
only when no stable checkpoint exists or exact byte identity is genuinely
required.

A corrected behavior-test contract receives planner–reviewer review and its own
requester-confirmed test commit before production work resumes. The implementer
cannot approve its own test gate.

For a non-code phase, Subphase A defines applicable static, documentation, data,
or other executable acceptance checks before the phase work. The plan may mark
executable checks `Not applicable` only with a concrete reason.

## Plan implementation-level TDD

Subphase B begins only after the behavior-test baseline commit is recorded. For
each coherent implementation slice, the implementer writes useful
implementation-level tests immediately before the corresponding code. These
internal tests do not receive a separate requester checkpoint when they
preserve the committed behavior contract; the planner–reviewer reviews them
with the final implementation.

The phase packet must include the late-test classification and escalation rules
above. It must require the implementer to report every late test, its cause,
classification, behavior mapping, and effect on the approved boundary.

## Include an end-to-end regression fixture

For medium and high-risk plans, define at least one representative fixture that
crosses every changed layer. State:

- fixture input and why it is representative;
- expected normalized result;
- expected persisted or serialized result, if applicable;
- exact metrics;
- expected cache or resume behavior;
- unchanged behavior proved by the fixture;
- whether the fixture is deterministic or requires a controlled dependency
  stub.

The fixture proves integration of the contracts; it does not replace focused
negative and boundary tests.

## Plan documentation changes

Name every document, schema example, CLI help string, configuration reference,
or operational guide that will become stale. Documentation should derive from
or explicitly match production constants where practical.

Do not update historical results to appear as though they were generated by a
new workflow. Label historical compatibility honestly.

## Include verification commands

List commands in expanding scope:

1. focused unit tests for the active phase;
2. all tests in the affected package;
3. integration, golden, or characterization tests;
4. compilation, formatting, lint, type, or static checks that apply;
5. repository searches for duplicate or stale contracts;
6. the full local suite.

State allowed search matches rather than treating every match as a failure. If
the full suite may be blocked by an environmental dependency, require the
implementer to report the exact command and blocker rather than claim success.

Do not require costly real-world or external-system validation merely to prove
a deterministic unit contract unless the requester asks for it or acceptance
genuinely depends on that evidence.

## Define objective acceptance criteria

The final acceptance checklist must cover applicable behavior, data safety,
compatibility, metrics, tests, documentation, and historical-data protection.
Every item must be independently reviewable.

Avoid items such as:

```text
- [ ] Implementation is robust.
- [ ] Edge cases are handled.
```

Prefer:

```text
- [ ] Unknown record IDs are rejected before caller-visible mutation.
- [ ] Direct and replayed paths return the same canonical result and metrics.
- [ ] Existing job metadata with schema version 2 fails compatibility preflight
      before any output file is written.
```

## Plan one complete final review

The phase cannot be accepted through a sequence of partial review verdicts.
Require the planner–reviewer to perform one final review after Subphase B that
audits the complete
approved boundary together:

1. every production contract and prohibited-scope rule;
2. the behavior-test baseline commit, approved contract corrections,
   implementation-level tests, late tests, and exact assertions;
3. negative, boundary, atomicity, ordering, cache/retry/resume, and metric
   behavior when applicable;
4. compatibility, migration, retired-code searches, and old-to-new safety
   traceability;
5. phase execution evidence, overview index, revision, and next-phase gate;
6. focused, affected, integration, static, and available full-suite results;
7. protected data, unrelated work, and unauthorized external actions.

The planner–reviewer must batch all findings into one report, label blockers
separately from optional improvements, and state that the complete planned
boundary was audited. If a later correction changes reviewed code or evidence,
the planner–reviewer rechecks the affected contract and its cross-cutting
dependents before issuing one replacement verdict; do not reveal previously
available findings one at a time across repeated requester cycles.

After conformance passes, the planner–reviewer suggests an implementation
commit message and provides the exact reviewed implementation file inventory.
The default message is:

```text
feat(<scope>): implement <phase behavior>
```

or, for a defect correction:

```text
fix(<scope>): correct <defect>
```

When conformance passes with zero production changes, record a verified no-op
instead. Do not propose or require an empty implementation commit. The
requester accepts the phase against the confirmed behavior-test baseline and
the no-op conformance evidence, and the next phase may use that baseline as its
prerequisite.

When production changed, no agent commits unless separately authorized. The
workflow waits for the requester to commit, confirm the commit, and accept the
phase. The implementer verifies the commit against the reviewed inventory and
records known unrelated content. Missing or unexpected content stops the
workflow; never rewrite or amend the requester's commit. For a verified no-op,
the workflow waits only for requester phase acceptance.

## Require an evidence-based implementation handoff

The approved plan must require the implementer to report:

1. implemented outcome and lifecycle;
2. files changed;
3. public interfaces and schemas added or changed;
4. exact policy constants, enums, and thresholds;
5. metrics added or changed;
6. the behavior-test review report, requester-confirmed test commit ID or
   approved fallback checkpoint, reviewed file inventory, commit-content
   verification, known unrelated content, and any corrected behavior-test
   commits;
7. branch protection status, preservation of previously passing tests, and the
   exact intentionally failing new tests;
8. implementation-level tests added;
9. every late behavior/regression test, classification, cause, behavior
   mapping, and effect;
10. exact verification commands and pass counts;
11. complete planner–reviewer final-review scope and verdict;
12. applicable cache, retry, resume, migration, and version result;
13. confirmation that protected data and unrelated work were preserved;
14. deviations or plan amendments;
15. reviewed implementation file inventory, suggested commit message, and
    commit-content verification when production changed, or verified-no-op
    evidence when it did not; always include requester acceptance status;
16. remaining risks requiring integration, real-world, external-system,
    performance, or other validation.

Unit tests prove specified behavior. They do not, by themselves, prove
real-world or external-system quality.

Keep requester-visible handoffs concise and machine-verifiable. Lead with the
outcome, changed-file inventory, blockers or deviations, and exact command
results. Keep exhaustive parameter IDs and repeated fixture details in the
ignored phase execution record unless the requester asks for them or they are
needed to explain a failure. Do not manually repeat the same metadata, node, or
result in multiple sections; copied reports are a common source of stale counts
and contradictory status.

## Audit the plan before handoff

Perform a separate contract audit after drafting. This is not a prose-editing
pass. Search for unresolved discretion, contradictions, and gaps between
layers.

Ask:

- Does the plan metadata identify the baseline and approved revision?
- Does every responsibility have one owner?
- Are all changed callers and fixtures accounted for?
- Are public signatures complete rather than represented by ellipses?
- Is every example backed by normative key and type rules?
- Is there one source of truth for each version, enum, request/response
  template, schema, and metric list?
- Does every persistent record have a reliable join identity?
- Do live, cache-hit, retry, and resume paths produce compatible canonical
  results?
- Is late failure atomic at every required boundary?
- Are empty, skipped, failed, malformed, and unavailable distinct?
- Does every metric reach each required consumer exactly once?
- Are thresholds and limits specified and tested at their boundaries?
- Were all advisory phase-complexity triggers assessed, with cohesion and
  reviewability explained when a trigger is crossed?
- Was each contract classified from repository evidence before production work
  was prescribed, including an explicit already-conforming/no-op path?
- Does each phase have its own behavioral tests and completion gate?
- Does each phase put behavior tests and acceptance checks before production
  work, require the planner–reviewer report and requester-confirmed test commit,
  and record that commit as its baseline?
- Does every behavior-test checkpoint use a non-protected branch, preserve the
  previously passing baseline, and limit intentional failures to new tests
  failing for documented reasons?
- Does each suggested commit include an exact reviewed file inventory, followed
  by read-only verification of the requester-created commit and stop-on-
  discrepancy behavior?
- Are large parameterized suites explained by behavior contract and parameter
  boundaries while retaining exact node/case details in the phase record?
- Does the planned review batch the complete test boundary rather than expose
  the requester to rolling, partial findings?
- Do behavior tests discriminate the claimed contract from nearby incorrect
  behavior, and does the review distinguish blockers from optional polish?
- Could an implementer satisfy the literal words while violating the intended
  behavior?
- Does any part of the plan require authority the requester did not grant?

Search normative sections for ambiguity markers:

```text
appropriate
as needed
could
equivalent implementation
etc.
handle
if practical
maybe
optional
preferably
reasonable
should
similar
suggested
TBD
TODO
```

These words are not universally forbidden, but every occurrence must be
intentional. Replace ambiguous requirements with exact behavior or label the
choice as implementation freedom.

## Required content for an implementation-ready plan

A substantial plan must distribute the following content between
`00_overview.md` and its numbered phase files without duplication or omission:

1. Plan metadata and status
2. Applicability declaration and planning level
3. Repository-state precautions
4. Current problem and evidence
5. Root cause and remaining hypotheses
6. Required outcome and invariants
7. Non-goals and safety boundaries
8. Settled decisions
9. Implementation freedom
10. File ownership and change inventory
11. Exact public interfaces
12. Exact schemas and validation rules
13. Algorithms, ordering, and transaction boundaries
14. Threshold, limit, and state semantics
15. Cache, retry, resume, migration, and version behavior
16. Persistence and identity lifecycle
17. Metrics and observability
18. Phase-complexity trigger assessment
19. Implementation phases and phase packets
20. Behavior-test subphases, planner–reviewer reports, and requester-confirmed
    commit baselines
21. Implementation-level TDD and late-test classification/escalation
22. Phase-specific behavior-test matrix
23. End-to-end regression fixture
24. Documentation updates
25. Verification commands
26. Complete final-review and implementation-commit protocol
27. Final acceptance checklist
28. Required implementation handoff
29. Ambiguity and contradiction audit result

Sections may be combined or marked not applicable when the task is smaller.
The underlying questions must still be resolved when they affect the task.

## Temporary plan document templates

Use the first template for `00_overview.md`:

```markdown
# <Plan title>

## Plan metadata

- Revision:
- Status: Draft
- Change slug:
- Work directory: docs/implementing/work/<change-slug>/
- Retention: delete | archive-summary
- Permanent archive location: <tracked path or n/a>
- Repository baseline:
- Request/source:
- Planner–reviewer:
- Technical review delegation:
- Commit authority: Requester; agents require separate authorization
- Protected-branch source/rules:
- Intentionally failing checkpoint promotion: Explicit requester authorization required
- Requester-commit content verification: Required; never rewrite or amend
- Approved scope:
- Protected files/data:
- Supersedes:
- Amendments: None | [001_<amendment-slug>.md](amendments/001_<amendment-slug>.md) — Draft/Approved — produces revision <R>

## Applicability

- Planning level:
- Applicable concerns:
- Not applicable:

## Repository state and evidence

<Existing changes, instructions, observed behavior, relevant symbols, tests,
and baseline verification.>

## Root cause

<Established cause, evidence, and any unconfirmed hypotheses.>

## Required outcome and invariants

<Observable result and behavior that must remain unchanged.>

## Non-goals and safety boundaries

<Explicit exclusions and protected operations/data.>

## Settled decisions

<Exact choices the implementer must not redesign.>

## Implementation freedom

<Private choices that cannot affect the contract.>

## Ownership and change inventory

| Concern | Owner | State | Required change | Must not own |
| --- | --- | --- | --- | --- |

## Contracts and algorithms

<Exact APIs, schemas, ordering, transactions, failure behavior, thresholds,
empty states, cache/resume/version, persistence, and metrics as applicable.>

## Phase-complexity triggers and assessment

<Record whether any advisory trigger is crossed: more than 10 behavior
contracts, 2 subsystem boundaries, 8 production/configuration/migration files,
or 1 major transition. For each crossed trigger, explain cohesion,
reviewability, and whether the phase must be split.>

## Phase index

| Order | Phase file | Goal | Prerequisites | Status | Approved revision | Executed revision | Later amendment impact |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | [01_<phase-slug>.md](01_<phase-slug>.md) | <goal> | None | Draft | n/a | n/a | None |

## End-to-end regression fixture

<Input, expected result, metrics, persistence/cache behavior, and unchanged
behavior.>

## Documentation updates

<Exact documents and claims to update.>

## Verification commands

<Commands in expanding scope, including allowed search matches.>

## Complete final-review protocol

<One planner–reviewer audit covering implementation contracts, the
behavior-test baseline commit, implementation-level and late tests, negative
and boundary behavior, applicable compatibility/migration/retirement,
metadata/revisions, verification, protected data, and scope. Require a suggested
implementation commit message, exact reviewed implementation file inventory,
and requester commit-content verification when production changed; otherwise
require verified-no-op evidence. Always require requester acceptance.>

## Acceptance checklist

- [ ] <Objectively verifiable requirement>

## Required implementation handoff

<Evidence the implementer must report.>

## Plan audit result

<Ambiguities found and resolved, remaining requester decisions, and confirmation
that ownership, cross-layer contracts, and acceptance criteria are complete.>
```

Use this template once for every numbered phase file:

```markdown
# Phase <N>: <name>

## Phase metadata

- Plan revision:
- Status: Draft
- Executed revision: n/a
- Amendment review: None
- Overview: [00_overview.md](00_overview.md)
- Prerequisites:
- Produces prerequisites for:
- Behavior-test review gate: Pending
- Behavior-test baseline commit: Pending requester confirmation
- Production implementation gate: Blocked pending behavior-test commit
- Final review gate: Pending
- Implementation commit and requester acceptance: Pending; implementation
  commit becomes n/a for an accepted verified no-op
- Working branch and protection status: Pending

## Goal

<One coherent, testable outcome.>

## Inherited global contracts

<Exact overview headings/clauses this phase must preserve.>

## In-scope files

<Production, tests, fixtures, configuration, and documentation.>

## Phase-complexity assessment

- Independently verifiable behavior contracts: <count; review trigger above 10>
- Subsystem boundaries: <count and names; review trigger above 2>
- Production/configuration/migration files: <count; review trigger above 8>
- Major schema/version/transaction/persistence/lifecycle transitions: <count
  and name; review trigger above 1>
- Cohesion and reviewability assessment: <why this is one phase or how it must
  be split>

## Starting production-conformance classification

| Contract | Missing, partial/uncertain, or already conforming | Repository evidence | Evidence that would justify production change |
| --- | --- | --- | --- |

<State whether Subphase B may close as a verified no-op if the approved tests
and direct audit confirm existing conformance.>

## Required behavior

<Exact phase-specific contracts, schemas, boundaries, and invariants.>

## Subphase A: behavior tests and acceptance checks only

<Exact test/fixture/check files and ordered test-only steps. Production,
configuration, migration, and runtime-documentation edits are prohibited.>

### Behavior-test contract matrix

| Requirement or edge-case class | Exact test or parameterized group | What it proves | Complete expected assertion | Expected baseline | Intended failure reason | Important exclusions |
| --- | --- | --- | --- | --- | --- | --- |

### Test baseline commands

<Exact commands and expected pass/fail/collection outcomes. Identify the
previously passing baseline and the only new tests permitted to fail for their
recorded intended reasons.>

### Planner–reviewer behavior-test report

- Planner–reviewer: <name from overview>
- Review date: Pending
- Complete-boundary review result: Pending
- Explanation by behavior contract/material edge-case class delivered: Pending
- Parameterized groups summarized with exact nodes/cases retained: Pending
- Commands and results delivered: Pending
- Important exclusions delivered: Pending
- Exact reviewed test/fixture/check file inventory: Pending
- Suggested test commit: `test(<scope>): define <phase behavior> contract`

### Requester commit checkpoint

- Agent-created commit authorized: No, unless separately recorded
- Non-protected working branch confirmed: Pending
- Requester confirmed test commit: Pending
- Read-only commit inspection command/result: Pending
- Commit contains reviewed inventory: Pending
- Known unrelated commit content: None | <exact inventory>
- Unexpected content or omission: None | <stop-and-report details>
- Behavior-test baseline commit ID: Pending
- Fallback checkpoint when Git is unavailable: n/a | <exact approved fallback>
- Intentionally failing checkpoint promotion authorized: No | <exact requester
  authorization>

Stop after Subphase A. Do not begin Subphase B until the planner–reviewer report
is complete and the requester confirms the test-only commit. The implementer
verifies its contents before recording it as the behavior-test baseline. Never
rewrite or amend the requester's commit to correct an omission or unexpected
inclusion. Do not push, merge, deploy, or publish an intentionally failing
checkpoint without explicit requester authorization. Do not introduce a
separate test-writing agent.

## Subphase B: implementation-level TDD and production implementation

Blocked until the behavior-test baseline commit is recorded.

1. <Implementation-level test written immediately before its implementation
   slice, where applicable.>
2. <Production step with authoritative input and mutation boundary.>
3. <Focused behavior and internal verification.>

### Late behavior and regression tests

<Require classification as approved-behavior coverage completion, discovered
defect regression, or new behavior/material edge-case class. Record test, cause,
mapping, baseline, and effect. New observable behavior pauses for
planner–reviewer assessment and requester-approved amendment when material.
Repeated new behavior classes pause the phase for boundary reassessment.>

A corrected behavior-test contract requires planner–reviewer review and its own
requester-confirmed test commit before implementation resumes.

## Verification

- Focused command:
- Affected-suite command:
- Static/search command and allowed matches:

## Complete final-review gate

- Planner–reviewer: <name from overview>
- Review date: Pending
- Complete planned boundary audited: Pending
- Blockers versus optional improvements separated: Pending
- All findings delivered as one batch: Pending
- Verdict: Pending
- Outcome: Production changes required | Verified no-op | Pending
- Exact reviewed implementation file inventory: Pending | None (verified no-op)
- Suggested implementation commit: `feat(<scope>): implement <phase behavior>`
  | `fix(<scope>): correct <defect>` | n/a (verified no-op)
- Requester confirmed implementation commit: Pending | n/a (verified no-op)
- Read-only implementation-commit inspection command/result: Pending | n/a
  (verified no-op)
- Implementation commit contains reviewed inventory: Pending | n/a (verified
  no-op)
- Known unrelated implementation-commit content: None | <exact inventory>
- Unexpected content or omission: None | <stop-and-report details>
- Requester accepted phase: Pending

## Completion gate

- [ ] Advisory complexity triggers and phase cohesion were assessed.
- [ ] Subphase A changed only behavior tests, characterization tests, fixtures,
      and acceptance checks.
- [ ] Planner–reviewer explained the complete behavior-test boundary.
- [ ] The behavior-test checkpoint is on a non-protected branch; all previously
      passing tests still pass and only recorded new behavior tests fail for
      their intended reasons.
- [ ] Requester-confirmed behavior-test commit was verified against the reviewed
      inventory before its ID was recorded as the baseline.
- [ ] Known unrelated commit content was recorded; missing or unexpected content
      stopped work without rewriting or amending the requester's commit.
- [ ] An intentionally failing checkpoint was not pushed, merged, deployed, or
      published without explicit requester authorization.
- [ ] Implementation-level tests were written just in time where applicable.
- [ ] Every late test is classified and explained; material changes followed
      amendment rules.
- [ ] Already-conforming behavior did not cause manufactured production work;
      a zero-diff result used the verified no-op completion path.
- [ ] No agent committed without separate requester authorization.
- [ ] <Objectively verifiable phase result.>

## Prohibited scope expansion

<What this phase must not redesign or pre-implement.>

## Required phase handoff

<Files, behavior, planner–reviewer behavior-test report, behavior-test baseline
commit and verified inventory, branch protection, intentionally failing tests,
known unrelated content, corrected behavior-test commits, implementation-level
tests, every late test and classification, commands, counts, deviations,
final-review result, reviewed implementation inventory, suggested
implementation commit and verified requester commit when production changed,
or verified-no-op evidence when it did not; include requester acceptance and
remaining risk.>

## Execution record

<Filled by the implementer; not a replacement for requester-visible handoff.>
```

Use this template for every file in `amendments/`:

```markdown
# Amendment <NNN>: <name>

## Amendment metadata

- Status: Draft
- Plan revision before amendment:
- Plan revision after approval:
- Requested or approved by:
- Date:

## Replaced contract

<Exact overview or phase clause being replaced.>

## Reason and evidence

<Requester decision or repository evidence requiring the change.>

## Replacement contract

<Exact new normative behavior.>

## Impact

- Affected active/pending phases:
- Completed phases reviewed:
- Reopen or remediation required:
- Files and tests affected:

## Approval record

<Requester approval.>
```

## Copy-paste instruction for the planner–reviewer

```text
Inspect the repository and write an implementation-ready plan before changing
production code. You are the higher-reasoning planner–reviewer: you will write
the plan, review the complete behavior-test boundary, and later review
implementation conformance. A lower-reasoning implementer will write both tests
and production code.

Ask me one concise clarification question first only if an undiscoverable
choice would materially change observable behavior, persistent data,
compatibility, scientific meaning, security, cost, or destructive scope.
Discover repository facts independently.

Classify the task as small, medium, or high-risk and include an applicability
declaration naming both applicable and not-applicable concerns. Ground the plan
in current repository instructions, status, APIs, callers, tests, conditional
external dependencies/cache/persistence/migration concerns, metrics,
documentation, and representative artifacts.

Before prescribing changes, perform a read-only production-conformance pass
and classify every contract as missing, partial/uncertain, or already
conforming. Treat already-conforming behavior as expected-green
characterization. Do not force tests red or manufacture a production diff. If
all approved tests and direct inspection confirm current conformance, plan an
explicit verified-no-op Subphase B with no implementation commit.

Create the temporary plan under
docs/implementing/work/<change-slug>/. Put global contracts and a linked phase
index in 00_overview.md, and put each behavioral phase in its own numbered
Markdown file. Even a single-phase task uses 00_overview.md plus
01_implementation.md. Do not hide a constraint needed by one phase only in a
different phase file. This workflow assumes a shared working tree; verify the
work path with `git check-ignore` before creating it.

Include plan revision and repository baseline; evidence and root cause;
required outcomes and invariants; non-goals and protected data; settled
decisions versus implementation freedom; a file-ownership inventory; exact
public interfaces, schemas, enums, ordering, thresholds, empty/failure states,
and transaction boundaries; conditional retry/resume/version, persistence
identity, and metric propagation; advisory phase-complexity assessment;
behavior-test and production subphases; exact tests; an end-to-end fixture;
verification commands; objective acceptance criteria; commit checkpoints; and
the required implementation handoff.

Treat more than 10 independently reviewable behavior contracts, 2 subsystem
boundaries, 8 production/configuration/migration files, or 1 major
schema/version/transaction/persistence/lifecycle transition as advisory review
triggers, not universal hard limits. When a trigger is crossed, explain whether
the phase remains cohesive and reviewable or split it. Preserve proportional
planning for small, medium, and high-risk tasks.

Use the exact test taxonomy: behavior tests are written before production code;
implementation-level tests are written just in time immediately before their
implementation slices; late tests are classified as approved-behavior coverage
completion, discovered-defect regression, or new behavior/material edge-case
class. “All edge cases” means all planned or known material classes, not every
theoretical input.

For every phase, require the implementer to complete behavior-test-only
Subphase A first. Do not introduce a separate test-writing agent. Require exact
tests or parameterized groups, what each proves, requirement/edge-case mapping,
complete assertions, expected baseline, intended failure reason, important
exclusions, commands, and results. Require every behavior-test checkpoint to use
a non-protected working branch. All previously passing tests must continue
to pass; only newly introduced behavior tests may fail and only for their
recorded intended reasons. Then require the implementer to stop.

As planner–reviewer, audit the complete behavior-test boundary in one pass and
explain it by behavior contract or material edge-case class. For large
parameterized suites, summarize the group and its parameter boundaries while
retaining exact node and case details in the phase record. Provide the exact
reviewed test/fixture/check file inventory and suggest
`test(<scope>): define <phase behavior> contract`. No agent may commit unless I
separately authorize it. Wait for me to commit the tests and confirm completion;
the implementer then verifies that commit against the reviewed inventory,
records known unrelated content, and only then records its ID as the
behavior-test baseline. Missing or unexpectedly included content stops work;
never rewrite or amend my commit. Do not push, merge, deploy, or publish an
intentionally failing checkpoint unless I explicitly authorize it. Use file
hashes only when no stable repository checkpoint exists or byte identity is
genuinely required.

Treat false greens, wrong-boundary failures, missing material behavior,
unsafe side effects, and inaccurate baseline classifications as blockers.
Treat naming, redundant assertions, comments, and non-material coverage polish
as optional when the approved contract is already proved. Deliver all
discoverable findings in one batch. If corrections are needed again, reassess
the fixture strategy and consolidate the remaining requirements before asking
for another cycle.

In Subphase B, require implementation-level TDD immediately before each
corresponding production slice. These internal tests need no separate requester
checkpoint when they preserve approved behavior. Require every late test to be
written before its fix, classified, and reported. New observable behavior or a
new material edge-case class pauses for your assessment and, when material, a
numbered amendment that I approve. Repeated new behavior classes require
reassessment of the remaining test boundary. A corrected behavior-test
contract receives its own reviewed, requester-confirmed test commit before work
resumes.

After Subphase B, conduct one complete conformance review covering production,
the behavior-test baseline, implementation-level and late tests, applicable
compatibility/migration/retirement, metadata, verification, protected data, and
scope. Batch findings, separate blockers from optional improvements, and state
that the full planned boundary was audited. When it passes, suggest
`feat(<scope>): implement <phase behavior>` or
`fix(<scope>): correct <defect>` and provide the exact reviewed implementation
file inventory. Wait for me to commit, confirm, and accept the phase. Require
the implementer to verify my commit against that inventory and report known
unrelated or unexpected content without rewriting or amending it. Never commit
automatically.

If Subphase B verifies conformance with zero production changes, close the phase
as a verified no-op. Do not request an empty implementation commit. Keep the
requester-visible handoff short: outcome, changed files, blockers/deviations,
and exact command results; retain exhaustive node inventories in the ignored
execution record.

Do not leave design work behind phrases such as "as needed," "appropriate,"
"handle edge cases," "equivalent implementation," or "add tests." Use one
source of truth for each shared version, enum, schema, request/response template,
and metric list.
Do not prescribe irrelevant machinery for a small task.

Keep the complete directory in Draft status while drafting and auditing. After
drafting, perform a separate ambiguity and contradiction audit. Verify
that every responsibility has one owner, every persisted record has a stable
join identity, live and cached behavior agree when applicable, failures are
atomic, metrics reach their consumers once, callers are accounted for, and
every acceptance item is objectively testable. Do not self-approve the plan or
implement it. After I approve the complete directory, mark the overview and
every phase Approved at the same initial revision. That approval may name you
as the delegated planner–reviewer for technical test and conformance review; it
does not delegate material product decisions.

For amendments, increment the overview and every active or pending phase to the
new revision after reviewing each phase; completed phases retain their executed
revision and the phase index records later impact. Store every amendment as the
next numbered file under amendments/; do not rely on chat-only approval.
Material amendments require my approval.
Declare a retention policy.
Acceptance does not authorize deletion: delete the change directory only after
durable material is promoted or archived and I explicitly instruct deletion of
that directory.
```

## Requester prompting guidance

The requester should prompt for outcomes and decision rules, not reproduce the
entire phase packet in chat. A useful phase-start prompt states:

1. the confirmed baseline commit and active phase;
2. whether the agent is planning, writing behavior tests, implementing, or
   reviewing;
3. that existing conformance must be checked before assuming production work;
4. that approved behavior should receive the smallest decisive test boundary;
5. that review findings must be delivered in one batch and separated into
   blockers and optional improvements;
6. that a fully conforming baseline closes as a verified no-op; and
7. the actions the requester has not authorized, such as staging, committing,
   pushing, deployment, or deletion.

Suggested phase-start prompt:

```text
Continue <phase> from confirmed baseline <sha>. First perform a read-only
conformance audit and classify each contract as missing, partial/uncertain, or
already conforming. Then execute the approved phase packet.

Use the smallest discriminating behavior-test boundary. Do not force tests red
or manufacture production changes. During review, report all blockers in one
batch; treat non-material polish as optional. If the approved tests and code
audit show that production already conforms, close the phase as a verified
no-op with no implementation commit.

Keep handoffs concise: outcome, changed files, exact command results,
blockers/deviations, and next gate. Preserve unrelated work. Do not stage,
commit, push, deploy, delete, or start the next phase without my authorization.
```

At a checkpoint, the requester normally needs to respond with only one of:

- `Approved. Commit the reviewed test inventory with <message>, then send the SHA.`
- `Use the committed baseline <sha> and begin Subphase B.`
- `Accept the verified no-op and move to the next phase.`
- `Stop. Consolidate every remaining blocker into one report before more edits.`

If the same checkpoint returns for a second corrective cycle, ask the
planner–reviewer whether the remaining items are genuine false-green or safety
blockers. Do not encourage indefinite refinement of already-proved behavior.

## Planner–reviewer planning checklist

- [ ] The shared-working-tree assumption is valid, and `git check-ignore`
      confirms that `docs/implementing/work/` is ignored.
- [ ] The plan lives in one `docs/implementing/work/<change-slug>/` directory.
- [ ] Every amendment has one zero-padded numbered file under `amendments/`,
      and the overview indexes its status and resulting revision.
- [ ] `00_overview.md` contains every global and cross-phase contract plus a
      complete linked phase index.
- [ ] Every phase has exactly one numbered Markdown file; initial approval uses
      one revision, and later mixed completed/pending revisions follow the
      amendment rules without hiding constraints in unrelated phase files.
- [ ] Every file remains `Draft` until requester approval; the
      planner–reviewer's audit does not self-approve the plan.
- [ ] The overview names the planner–reviewer and states whether initial plan
      approval delegates technical test and conformance review.
- [ ] Delegated technical review does not authorize material product decisions.
- [ ] The task has an appropriate planning level and applicability declaration.
- [ ] Clarification was requested only for material, undiscoverable choices.
- [ ] Current behavior and root cause are supported by repository evidence.
- [ ] Each contract is classified as missing, partial/uncertain, or already
      conforming before production changes are prescribed.
- [ ] The baseline, requester-owned changes, and protected data are recorded.
- [ ] Outcomes, invariants, and non-goals prevent scope drift.
- [ ] Bounded policies list their complete initial contents.
- [ ] Settled decisions are separated from implementation freedom.
- [ ] Every responsibility has one owning module.
- [ ] Public APIs and schemas are exact.
- [ ] Algorithms define ordering, authority, mutation, and failure boundaries.
- [ ] Thresholds, limits, and empty/unavailable states are explicit.
- [ ] Applicable cache, retry, resume, migration, and version behavior is
      complete.
- [ ] Applicable persistent records have atomic writes and stable join
      identities.
- [ ] Metrics define units, propagation, invariants, and unavailable states.
- [ ] Every phase has a compact execution packet and an objective completion
      gate.
- [ ] Advisory phase-complexity triggers were assessed proportionally; crossed
      triggers include a cohesion/reviewability decision rather than an
      automatic hard-limit exception.
- [ ] Every phase has behavior-test-only Subphase A, a planner–reviewer report,
      and a requester-confirmed test commit checkpoint before Subphase B.
- [ ] The implementer writes both behavior tests and production code; the plan
      introduces no separate test-writing agent.
- [ ] Behavior tests cover every planned or known material edge-case class and
      applicable positive, negative, malformed, boundary, ordering,
      determinism, failure/atomicity, compatibility, persistence, retry, cache,
      resume, migration, and characterization behavior.
- [ ] Each behavior test/group states what it proves, its requirement or
      edge-case mapping, complete assertion, expected baseline, intended failure
      reason, important exclusions, commands, and results.
- [ ] The planner–reviewer explains the complete behavior-test boundary by
      contract or material edge-case class; large parameterized groups retain
      exact nodes/cases in the phase record.
- [ ] The planner–reviewer provides the exact reviewed test/fixture/check
      inventory with the suggested test-only commit; no agent is authorized to
      commit by default.
- [ ] Behavior-test checkpoints use a non-protected branch,
      preserve every previously passing test, and limit failures to new tests
      failing for recorded intended reasons.
- [ ] The implementer verifies the requester-confirmed test commit against the
      reviewed inventory, records known unrelated content, and stops on missing
      or unexpected content without rewriting or amending the commit.
- [ ] Each commit checkpoint names a read-only content-inspection command and
      records its result.
- [ ] Intentionally failing checkpoints cannot be pushed, merged, deployed, or
      published without explicit requester authorization.
- [ ] The phase records the verified requester-confirmed behavior-test commit as
      its baseline; hashes are only an approved fallback.
- [ ] Subphase B uses just-in-time implementation-level tests before the
      corresponding implementation slices.
- [ ] Late-test classification, reporting, amendment, corrected-test commit,
      and repeated-discovery reassessment rules are explicit.
- [ ] Final planner–reviewer conformance review batches the complete boundary,
      provides the reviewed implementation inventory, proposes the commit
      message, and waits for requester commit confirmation and phase acceptance.
- [ ] A fully conforming zero-diff phase has a verified no-op completion path
      and does not require an empty implementation commit.
- [ ] When production changed, the implementer verifies the requester-created
      implementation commit and reports discrepancies without rewriting or
      amending it; a verified no-op has no implementation commit to inspect.
- [ ] Verification commands and allowed search matches are specified.
- [ ] The plan passed a separate ambiguity and contradiction audit.
- [ ] Any material later change to a settled contract uses a numbered
      requester-approved amendment; technical corrections preserve the approved
      behavior and follow the applicable commit checkpoint.
- [ ] Amendment revision rules distinguish active/pending phases from frozen
      completed execution records and record later impact in the phase index.
- [ ] The overview declares retention and a permanent archive location when
      required.
- [ ] The deletion gate requires an explicit requester instruction separate
      from acceptance and promotion/archive of durable material.
