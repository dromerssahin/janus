# Proposed architecture

This is a design map, not a description of implemented components. The current
fictional milestone implements the study specification, fixture validation,
episode cohort construction, and local CLI portions described below. Add crates
only as their behavior and boundaries become necessary. The initial target is a
local, reproducible research workflow; distributed execution and a service are
future options, not prerequisites.

## Workflow

```text
Study protocol + data dictionary + evidence + model assumptions
                       |
             validate and version inputs
                       |
       optional permitted retrospective data adapter
                       |
       define cohort, index, exposure and follow-up
                       |
       fit/calibrate model on designated development data
                       |
       scenario -> generator -> synthetic cohort + lineage
                       |                    |
                       +------> evaluator <-+ held-out data, if permitted
                                   |
                       metrics, diagnostics, limitations, run manifest
```

The blue team consumes the generated cohort and its declared contract. Some
checks also need real reference data, independent clinical review, or a known
ground truth. Reports must identify which checks could not be performed. Synthetic
generation does not require a detector in the loop; adversarial optimization is
an optional later capability and must not replace independent evaluation.

## Logical components

| Component | Responsibility | Boundary |
| --- | --- | --- |
| Study specification | Eligibility, index, variables, exposures, outcomes, observation window and analysis intent | Declarative, versioned; no hidden disease-specific defaults |
| Data adapters | Import permitted data and map it to a canonical representation | Source-specific code and access controls remain outside core study logic |
| Cohort construction | Apply temporal eligibility and derive study variables | Records exclusions and reasons; prevents future-information leakage |
| Evidence registry | Track citations, extracted claims, populations, uncertainty and review | A source is not a parameter until an explicit mapping is approved |
| Model and scenario | Describe distributions, causal graph, mechanisms, interventions and assumptions | Separate observed associations from intervention semantics |
| Constraints | Check schema integrity and configurable clinical or anatomical rules | Hard and soft constraints have explicit scope, severity and rationale |
| Generator | Sample patients and trajectories using a specified model and random stream | Return lineage, failures and sampling diagnostics alongside records |
| Evaluator | Run fidelity, validity, utility, privacy and forensic checks | Each metric declares prerequisites, reference data, uncertainty and limitations |
| Provenance and storage | Capture manifests, artifacts and lineage with access controls | Do not expose protected identifiers or hashes without permission |
| CLI | Validate specifications, execute runs and inspect reports | Thin orchestration over library interfaces |

The implemented fixture contract is YAML schema version `1`: events carry
patient and episode identifiers, event and recording days, one typed variable
value or an explicit missing reason, and provenance. Derived values distinguish
`Observed`, `Missing`, and `Absent`. Eligibility currently supports explicit
equality rules only; unsupported expressions are rejected. Index availability
for eligibility requires event and recording time at or before index. Included
rows retain those eligibility values and their source event IDs separately from
the latest values available through the inclusive follow-up end. The summary's
derived-value counts refer to the latter, not the separate eligibility values.
Observed booleans use `true` or `false`, integers are signed 64-bit values,
and numbers are finite 64-bit floating point values; equality compares the
original strings, so numeric spellings are not normalized. These are fictional
observations and do not establish causal claims.

The fixture run produces a summary of source events, distinct patients and
episodes, index coverage, included and excluded episodes, exclusion reasons,
and derived value states for included rows. Episodes without an index are
explicit exclusions. Descriptive diagnostic records carry a numerator,
denominator, status and limitation. They inspect timing, source references,
provenance, missingness and episode distribution within the fixture; input
validation rejects invalid timestamps and missing provenance before a run.
They are not clinical, privacy, causal or external validation. The manifest
lists all artifacts and the CLI stages them before publishing the output.

## Conceptual contracts

Contracts below are intended behavior, not stable APIs or a commitment to a
serialization format. Identifiers and schemas should be versioned when defined.

- **StudySpec:** population and eligibility rules; unit of analysis; index and
  observation windows; variable definitions, units and time availability;
  exposures, outcomes, censoring and estimands; missing-data policy.
- **DatasetDescriptor:** source and version, permitted uses, schema mapping,
  access classification, cohort selection and data-quality summary. Keep actual
  credentials and protected data outside descriptors and version control.
- **EvidenceRecord:** bibliographic identifier, population and context, claim,
  estimate and uncertainty when available, extraction/review status and limits.
- **ModelSpec:** graph or mechanism, parameters and uncertainty, evidence links,
  assumptions, supported population and validation status.
- **ScenarioSpec:** references to study and model versions, sampling strategy,
  optional interventions and constraints, random seed and requested outputs.
- **RunManifest:** identifiers and versions of inputs, code, dependencies and
  environment; RNG algorithm and seed; permitted fingerprints; timestamps,
  execution status and artifact references. Sensitive paths and hashes may need
  redaction or restricted storage.
- **EvaluationReport:** cohort counts and exclusions, test definitions,
  estimates and uncertainty, data splits, failures, unperformed tests and
  limitations. Results must not imply independent validation without it.

## Proposed repository layout

```text
janus/
  AGENTS.md
  README.md
  docs/                 # architecture, study semantics, roadmap, decisions
  crates/               # future Rust libraries, introduced incrementally
  apps/                 # future CLI or service, when justified
  examples/             # fictional studies and deterministic fixtures
  schemas/              # versioned interchange contracts, once designed
  tests/                # cross-component tests, once behavior exists
```

Possible future library boundaries include domain/study types, cohort assembly,
modeling and sampling, constraints, evaluation, provenance, and adapters. Start
with the smallest workspace that supports a vertical slice; split crates only
when ownership or dependency boundaries are clear. Arrow/Parquet, relational
storage, Python interoperability, biomechanical solvers, and neural detectors
are candidates to evaluate against concrete needs, not current dependencies.

## Reproducibility and security

Use stable, explicit random streams and record RNG implementation and version.
Define whether parallelism, platform changes, and floating-point behavior affect
repeatability; test the guarantee actually offered. Validate all external input.
Separate restricted reference data, outputs, and logs from shareable examples.
Run manifests and reports may themselves reveal sensitive information. Dataset
terms determine permissible access, derivatives, retention, and publication.
