# Janus

Janus is a proposed research engine for study-agnostic synthetic clinical cohorts,
with an initial interest in neurosurgery and retrospective studies. A generator
(red team) will produce cohorts from explicit evidence, causal assumptions, and
constraints; an evaluator (blue team) will investigate fidelity, clinical
plausibility, privacy, forensic detectability, and the behavior of study-specific
scores and rules.

The core is intended to be Rust-native. Study protocols and specialty-specific
knowledge should be configurable extensions, not hard-coded assumptions. Real
patient-level data is not required to develop the initial software, but appropriate
held-out real data and clinical expertise will be needed to assess real-world
validity. Simulated interventions and counterfactuals are hypotheses conditional
on their assumptions, not clinical guidance.

## Status

The repository includes a small Rust vertical slice. `janus-cli validate` checks
fictional YAML study and event fixture files; `janus-cli run` constructs an
episode cohort and writes `cohort.yaml`, `exclusions.yaml`, `summary.yaml`,
`integrity.yaml`, `diagnostics.yaml`, and `manifest.yaml`. The summary counts
source patients separately from episodes; derived value counts cover included
episodes. Diagnostics describe this fixture and do not establish clinical or
other external validity.

Included rows retain index-time eligibility values and their source event IDs
separately from values selected through the end of follow-up. Eligibility
equality compares the input strings after type validation.

Run with `cargo run -p janus-cli -- run examples/study.yaml examples/fixture.yaml /tmp/janus-output`.

- [Contributor and agent guidance](AGENTS.md)
- [Current state and session handoff](docs/PROJECT_STATE.md)
- [Proposed architecture](docs/ARCHITECTURE.md)
- [Retrospective study model](docs/STUDY_MODEL.md)
- [Roadmap](docs/ROADMAP.md)
- [Decision records](docs/decisions/README.md)
