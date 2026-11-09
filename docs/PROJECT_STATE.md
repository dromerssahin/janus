# Project state and handoff

## Current state

Implemented milestone: Rust library and local CLI event-fixture cohort workflow.
Study specifications and fictional source-event fixtures are separate YAML
artifacts. The implementation validates strict versioned schemas, typed values,
event/recording times, provenance, duplicate identifiers, and one index event
per episode. It derives episode-level cohorts with explicit observed, missing,
and absent states, index-time eligibility, inclusive follow-up boundaries,
exclusion reasons, integrity notes, and manifests. CLI output is staged and
renamed atomically so failed runs do not leave partial output directories. No
real data, clinical validation, privacy guarantee, forensic evaluation, or
causal claim is included.

## Decisions and open questions

- Rust is the preferred core language. The current workspace has one library
  crate (`crates/janus`) and one CLI crate (`apps/janus-cli`); YAML is used for
  inputs and inspectable outputs.
- Identical fixture inputs produce byte-identical artifacts in the tested
  environment. Changes in dependencies, platform, or implementation may
  change serialization or results.
- The first clinical question, dataset, source permissions, collaborators,
  protocol, outcome, and estimand have not been selected.
- A fictional fixture can support implementation before real data access.
- Causal models and clinical constraints require domain review and must carry
  assumptions and uncertainty. Do not present them as validated by default.

## Verification

Run from the repository root:

```text
cargo fmt --all -- --check
cargo test --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo run --offline -p janus-cli -- validate examples/study.yaml examples/fixture.yaml
cargo run --offline -p janus-cli -- run examples/study.yaml examples/fixture.yaml /tmp/janus-output
```

The test suite covers inclusive follow-up boundaries, recording-time leakage,
missing versus absent values, duplicate identifiers, malformed timing, multiple
index events, and follow-up arithmetic overflow. Clippy and the example CLI
validation/run path also pass offline.

## Deferred work and next step

The fictional fixture now includes cohort summaries and descriptive diagnostics.
Further development requires a reviewed study protocol and permitted data.
The next concrete milestone is to extend fixture diagnostics for concrete study
contracts, then consider richer eligibility and a real-data adapter only after
access and governance review.

Summary counts distinguish source events, patients and episodes; included and
excluded counts are episode based, and missing/absent/observed values count
included episode-variable cells. Episodes with no index are excluded explicitly.
Diagnostics report numerators, denominators, status and limitations, covering
timing, provenance, index and eligibility coverage, variable missingness, and
episodes per patient. Invalid input timing and missing provenance are rejected
before artifact creation; the diagnostic API can inspect such fixture inputs.
These checks do not establish clinical, privacy, causal or external validity.

Date / milestone: 2026-11-09, fixture summaries and diagnostics.
Implemented and verified: episode and patient summaries, explicit missing-index
exclusions, descriptive fixture diagnostics, staged artifact output and
deterministic serialization. Formatting, offline tests and Clippy pass; example
validation passes. The example run is verified at a fresh temporary path because
`/tmp/janus-output` already exists and is preserved.
Incomplete work and blockers: no approved protocol or permitted clinical data;
no real-data, clinical, privacy, forensic, or causal validation. Eligibility
expressions are intentionally limited to equality rules.
Decisions / assumptions: the current generator is intentionally fixture-specific
and rejects unsupported study schemas rather than silently generating invalid
records.
Next concrete action: extend fixture diagnostics for specific study contracts
and review whether eligibility needs a larger expression language.

Review fixes: observed values and equality operands are validated against their
declared type. Cohort rows retain eligibility values and source IDs at index in
addition to follow-up values; integrity notes distinguish their time windows.
Staging paths include the complete output name. Numeric equality still compares
the input strings rather than normalizing equivalent numeric representations.
Regression tests cover these cases, and the existing fictional fixture workflow
remains descriptive rather than a clinical or external validation.

## Session update template

When meaningful work ends, replace or amend the current state above and record:

```text
Date / milestone:
Implemented and verified:
Commands and results:
Incomplete work and blockers:
Decisions / assumptions:
Next concrete action:
```

Do not put protected data, credentials, or sensitive identifiers in this file.
