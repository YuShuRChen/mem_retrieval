# Implementation execution guide

## Purpose and roles

This guide is for the lower-reasoning implementer executing a plan produced
under [the implementation planning guide](implementation_planning_guide.md).
It is operational: task-specific design belongs in the approved overview and
current phase packet.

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

No agent may stage or create a commit unless the requester separately
authorizes that action. The normal checkpoint is: the planner–reviewer suggests
a commit message, the requester commits, and the requester confirms the commit.

## Required inputs and precedence

Do not begin until you have:

1. the permanent execution guide;
2. the approved `docs/implementing/work/<change-slug>/00_overview.md`;
3. the current approved phase file;
4. approved amendments and named prerequisite evidence;
5. applicable repository instructions and the correct working tree.

Read only those materials unless the current packet identifies a dependency or
conflict requiring another phase file. Stop if approval, revision, scope,
prerequisites, or the current phase gate is inconsistent.

Use this precedence when instructions conflict:

1. platform, system, developer, tool, and safety instructions;
2. requester instructions and authorization;
3. repository-specific instructions;
4. the latest approved overview and amendments;
5. the current approved phase file;
6. this guide;
7. private implementation preference.

## Startup check

Before editing:

1. Determine whether plan and implementation share the working tree. In a
   shared tree, verify the temporary work path is ignored:

   ```bash
   git check-ignore -q docs/implementing/work/.ignore-check
   ```

   If the plan was transferred from another tree, revalidate its revision and
   repository baseline.
2. Inspect repository status and applicable instructions.
3. When Git checkpoints apply, identify the current branch and the repository's
   protected-branch rules. Every behavior-test checkpoint must be created on a
   non-protected working branch. If the current branch is protected, stop and
   ask the requester to establish or authorize the safe branch; do not switch
   branches on your own.
4. Identify requester-owned, unrelated, generated, historical, and protected
   files.
5. Confirm named owners, callers, interfaces, tests, fixtures, and baseline
   behavior still match the plan.
6. Run the specified baseline checks when available.
7. Confirm that the planner–reviewer assessed the advisory phase-complexity
   triggers. If the actual phase materially exceeds the recorded assessment,
   stop and ask the planner–reviewer to reassess whether it should be split.
8. Perform the phase packet's read-only production-conformance classification.
   For each contract, confirm whether current production is missing it,
   partially or uncertainly conforms, or already conforms. Do not assume that
   an approved phase necessarily requires a production diff.

The advisory triggers are more than 10 independently reviewable behavior
contracts, more than 2 subsystem boundaries, more than 8 production,
configuration, or migration files, or more than 1 major schema, version,
transaction, persistence, or lifecycle transition. Exceeding a trigger does
not automatically prohibit the phase; it requires an explicit cohesion and
reviewability assessment in the plan.

Do not reset, discard, reformat, stage, commit, push, deploy, delete, or contact
external systems unless the requester authorized that exact scope.

## Test terminology

Use these categories exactly.

### Behavior tests

Behavior tests define public or stable observable behavior before production
implementation. As applicable, they cover positive and negative cases,
malformed inputs, boundaries, ordering and determinism, failure and atomicity,
compatibility and migration, persistence, retry, cache, resume, every material
edge-case class identified by the plan, and existing behavior that must remain
unchanged.

“All edge cases” means all planned or known material edge-case classes—not
every theoretically possible input.

### Implementation-level tests

Implementation-level tests are written just in time, immediately before the
corresponding implementation slice. They cover private helpers, internal
branches, error propagation, internal transformations, and design choices that
were not meaningful before the implementation structure existed. They do not
require a separate requester checkpoint when they preserve the approved
behavior contract.

### Late behavior and regression tests

If implementation exposes missing coverage, write the test before the related
implementation or fix and classify it as:

- coverage completion for already approved behavior;
- regression coverage for a discovered defect; or
- new behavior or a new material edge-case class.

The first two may proceed when they preserve the approved contract, but must be
reported. New or changed observable behavior requires planner–reviewer
assessment and, when material, a numbered requester-approved amendment.
Repeated discovery of new behavior classes is evidence that the initial test
boundary was incomplete: stop and ask the planner–reviewer to reassess the
remaining phase before continuing.

## Subphase A: behavior tests only

1. Confirm the phase contracts, non-goals, and behavior-test matrix.
2. Write every planned behavior test, characterization test, fixture, and
   applicable static or executable acceptance check. Do not edit production
   code in this subphase.
3. Map each test or parameterized group to its requirement or material
   edge-case class.
4. Record its complete expected assertion, expected baseline result, intended
   failure reason, and important exclusions.
5. Run the exact behavior-test commands. A failure for an unrelated reason is
   not a useful red test; an unexpected pass must be explained.
6. Confirm every previously passing test still passes. Only newly introduced
   behavior tests may fail, and only for their recorded intended reasons.
7. Audit each new test for discrimination: it reaches the intended boundary,
   cannot pass because of a broad exception or conditional assertion, does not
   fail on an unrelated fixture or unknown keyword, uses side-effect sentinels
   where atomicity matters, and replaces real retry sleeps with an injected
   no-op where timing is not under test.
8. Stop and hand the complete boundary to the planner–reviewer. Do not begin
   production work.

An expected-green characterization test is valid when the conformance pass
shows that production already implements the contract. Never distort a fixture
or assertion merely to obtain an intended-red count.

The planner–reviewer reviews the entire behavior-test boundary in one pass,
explains tests by behavior contract or material edge-case class, reports
commands and results, provides the exact reviewed file inventory, and proposes
a test-only commit message. For a large parameterized suite, summarize the
group and its parameter boundaries while retaining exact node and case details
in the phase record. The default commit message is:

```text
test(<scope>): define <phase behavior> contract
```

Only false greens, wrong-boundary failures, missing material behavior, unsafe
side effects, and inaccurate baseline classifications block the checkpoint.
Non-material naming, comments, redundant assertions, or optional coverage
polish should be reported separately without reopening an otherwise complete
gate. Corrections receive one replacement review of the affected contracts and
their direct dependents; do not drip additional findings across successive
handoffs.

Wait until the requester commits the reviewed tests on the non-protected branch
and confirms completion. Never create the commit yourself without separate
authorization. Verify that the confirmed commit contains every reviewed test,
fixture, and check in the planner–reviewer's inventory. Record any known
unrelated content and the read-only inspection command/result. If the commit
omits reviewed content or contains an
unexpected inclusion, do not rewrite or amend the requester's commit; stop and
report the exact discrepancy. Only after verification, record the commit ID in
the phase execution record as the behavior-test baseline.

An intentionally failing behavior-test checkpoint must not be pushed, merged,
deployed, published, or otherwise promoted unless the requester explicitly
authorizes that action. Where Git or another stable repository checkpoint is
unavailable, record the approved fallback checkpoint; use file hashes only when
no stable checkpoint exists or exact byte identity is genuinely required.

Do not alter the committed behavior-test contract merely to make production
implementation easier. A corrected behavior-test contract must be reviewed and
receive its own requester-confirmed test commit before implementation resumes.

## Subphase B: implementation-level TDD and production work

Begin only after the behavior-test baseline commit is recorded.

First rerun the approved behavior boundary and complete the direct production
conformance audit. If every contract already passes and inspection finds no
violation, stop without editing production and report a **verified no-op**.
Do not add a refactor, rename, comment, test hook, or empty implementation
commit merely to create a diff. The no-op evidence must name the reviewed
production scope and verification commands, and the phase proceeds directly to
final review and requester acceptance.

For each coherent implementation slice:

1. Write the implementation-level test immediately before the corresponding
   production code when such a test adds useful internal coverage.
2. Implement the smallest slice that satisfies the approved behavior and the
   new internal test.
3. Run the focused behavior and implementation-level tests.
4. Continue slice by slice without redesigning approved observable behavior.

Implementation-level tests do not need a requester commit checkpoint before
each slice. They are reviewed with the final implementation as long as they do
not change the behavior contract.

When a late test is required, classify it before the fix. Report its test node,
cause, behavior mapping, baseline result, and whether it changes observable
behavior. Stop for planner–reviewer assessment if it introduces new behavior
or a new material edge-case class. Count and explain every behavior or
regression test added after the initial checkpoint in the phase handoff.

## Contract and safety rules

Follow exact approved ownership, interfaces, schemas, ordering, thresholds,
state semantics, transaction boundaries, compatibility, metrics, and protected
data rules. Conditional concerns—such as persistence, migrations, external
dependencies, request/response templates, retry, cache, resume, or real-world
validation—apply only when the overview says they do.

Use one authoritative implementation for each shared contract. Preserve
caller-owned inputs unless mutation is explicitly approved and tested. Validate
before caller-visible or persisted mutation when atomicity is required. Do not
return partial semantic success or success metrics from a failed operation
unless the plan explicitly defines that behavior.

Implement authoritative ordering and tie-breakers explicitly. Do not depend on
incidental set, filesystem, service-response, hash, or dictionary order.

Keep scope bounded. Do not weaken validation, rewrite protected or historical
data, refactor unrelated architecture, or claim real-world quality from
deterministic tests.

## Uncertainty, corrections, and amendments

Inspect named code, callers, tests, and contracts before escalating. Stop at the
smallest safe boundary when approved clauses conflict, the repository no longer
matches the plan, implementation requires changed observable behavior, or new
authority is required.

Report the exact clause, repository evidence, smallest compatible resolution,
and affected files/tests. Material changes to observable behavior, scope,
compatibility, persistent data, scientific meaning, cost, or destructive
actions require a numbered amendment approved by the requester. Technical
corrections that preserve the approved behavior may be requested by the
planner–reviewer and recorded without a material amendment.

## Verification and final checkpoint

Run approved checks in expanding scope: focused behavior and internal tests,
affected packages, integration checks, applicable static/search checks, and the
available full suite. Report exact commands, pass counts, skips, failures, and
environmental blockers. Never describe a skipped or blocked check as passing.

Then stop for the planner–reviewer’s complete final review. The review covers
implementation conformance, the behavior-test baseline, implementation-level
and late tests, compatibility or retirement work, phase metadata, verification,
scope, and protected data together. Resolve requested corrections, rerun the
affected checks, and return for one replacement verdict.

The final review separates blockers from optional improvements and reports all
discoverable blockers in one batch. Optional improvements do not prevent
acceptance when the approved contract is satisfied. A zero-production-diff
phase is accepted as a verified no-op and has no implementation commit
checkpoint.

After approval, when production changed, the planner–reviewer provides the
exact reviewed implementation file inventory and proposes a commit message,
normally:

```text
feat(<scope>): implement <phase behavior>
```

or:

```text
fix(<scope>): correct <defect>
```

When production changed, wait for the requester to commit, confirm the commit,
and accept the phase. Verify the commit against the reviewed implementation
inventory and record any known unrelated content and the read-only inspection
command/result. If content is missing or unexpectedly included, never rewrite
or amend the requester's commit; stop and report it. Never commit automatically.
For a verified no-op, wait only for requester phase acceptance.

## Phase handoff

Report:

1. implemented outcome and lifecycle;
2. production and test files changed;
3. public contracts, policies, ordering, and thresholds changed;
4. behavior-test baseline commit ID or approved fallback;
5. reviewed behavior-test file inventory, commit-content verification, and any
   unrelated content recorded;
6. previously passing tests preserved and intentionally failing new tests;
7. implementation-level tests added;
8. every late behavior/regression test, classification, cause, and effect;
9. exact verification commands and results;
10. applicable compatibility, persistence, migration, external-dependency, and
   operational results;
11. protected-data, unrelated-work, branch, and external-action status;
12. deviations and approved amendments;
13. remaining risk requiring integration, real-world, external-system,
    performance, or other validation;
14. planner–reviewer verdict; when production changed, reviewed implementation
    inventory, suggested commit message, and commit-content verification; when
    it did not, verified-no-op evidence; always include requester acceptance
    status.

Keep the requester-visible handoff concise: lead with outcome, changed files,
blockers or deviations, and exact verification results. Retain exhaustive
parameter IDs, repetitive fixture descriptions, and supporting searches in the
ignored phase execution record unless they explain an active failure or the
requester asks for them. For a verified no-op, say so directly and report no
implementation commit message.

## Temporary workspace completion

Promote durable architecture, schema, compatibility, operational, or migration
decisions to the tracked location named by the overview. Acceptance and commit
confirmation do not authorize deletion. Retain the temporary change directory
until the requester explicitly authorizes deletion of that exact directory
after required promotion or archival.

## Compact implementation instruction

```text
Execute only the approved overview, current phase, approved amendments, and
named evidence. Preserve unrelated work and follow the three-role authority
model. Never stage or commit without separate requester authorization.

Before prescribing or editing production, classify each approved contract as
missing, partial/uncertain, or already conforming through read-only inspection.
Already-conforming behavior is expected-green characterization; never force it
red or manufacture a production diff.

Write the complete planned behavior-test boundary before production code, run
and classify its baseline, preserve all previously passing tests, and allow
only new tests to fail for recorded intended reasons. Then stop. The
planner–reviewer may explain large parameterized suites by contract and
parameter boundaries, with exact cases retained in the phase record. Wait for
the exact reviewed file inventory and requester confirmation that the test-only
commit was created on a non-protected branch. Verify its contents before
recording it as the behavior-test baseline. Never amend an unexpected
requester-created commit; stop and report it. Do not push, merge, deploy, or
publish an intentionally failing checkpoint without explicit authorization.
Require discriminating tests that reach the claimed boundary. The
planner–reviewer reports all false-green, wrong-boundary, missing-behavior, and
safety blockers in one batch and keeps optional polish separate.

During implementation, write useful implementation-level tests immediately
before their corresponding code slices. Write missing coverage or regression
tests before fixes and classify every late test. Stop for planner–reviewer
assessment when a late test adds observable behavior or a new material
edge-case class. Never change approved behavior merely to simplify the code.
If the approved tests and direct audit show that production already conforms,
close Subphase B as a verified no-op without production edits or an empty
implementation commit.

Verify in expanding scope, report all late tests and evidence, then stop for
final planner–reviewer review. When production changed, wait for the requester’s
implementation commit confirmation and verify that commit against the reviewed
implementation inventory. For a verified no-op, wait only for phase acceptance.
Never amend a requester-created commit or commit or delete automatically.
```

## Acceptance checklist

- [ ] Approved overview, current phase, amendments, baseline, and repository
      instructions were verified.
- [ ] Advisory complexity triggers were assessed; any material underestimation
      was returned to the planner–reviewer.
- [ ] Every contract was classified as missing, partial/uncertain, or already
      conforming before production changes were prescribed.
- [ ] All planned behavior tests and material edge-case classes were written
      before production code.
- [ ] New behavior tests reached the intended boundary and were checked for
      false greens, unrelated fixture failures, permissive exceptions, unsafe
      side effects, and unnecessary real retry sleeps.
- [ ] The behavior-test checkpoint used a non-protected branch; all previously
      passing tests still passed, and only new behavior tests failed for their
      recorded intended reasons.
- [ ] The planner–reviewer reviewed and explained the complete behavior-test
      boundary by contract or material edge-case class; grouped parameterized
      explanations retain exact nodes/cases in the phase record.
- [ ] The suggested test commit included the exact reviewed tests, fixtures,
      and checks inventory.
- [ ] The requester confirmed the test-only commit, and its commit ID was
      verified against that inventory before being recorded as the baseline;
      known unrelated content was recorded and unexpected content stopped work.
- [ ] No intentionally failing checkpoint was pushed, merged, deployed, or
      published without explicit requester authorization.
- [ ] No agent staged or committed without separate requester authorization.
- [ ] Implementation-level tests were written just in time before their code
      slices where applicable.
- [ ] Every late test was written before its fix, classified, and reported.
- [ ] New observable behavior or material edge-case classes were paused for
      planner–reviewer assessment and requester-approved amendment when needed.
- [ ] Repeated late behavior discovery triggered reassessment of the remaining
      test boundary.
- [ ] Focused, affected, integration, static, search, and available full-suite
      results were reported accurately.
- [ ] The planner–reviewer completed final conformance review and proposed the
      implementation commit message with an exact reviewed file inventory when
      production changed, or recorded a verified no-op when it did not.
- [ ] When production changed, the requester confirmed the implementation
      commit and its contents were verified without rewriting or amending it;
      when production did not change, no empty implementation commit was
      required. The requester accepted the phase.
- [ ] Protected data, unrelated work, and external-action boundaries remained
      safe.
- [ ] Deletion awaits separate explicit requester authorization.
