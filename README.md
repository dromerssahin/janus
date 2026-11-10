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

Optional categorical uncertainty uses independent patient-level percentile
bootstrap resampling, retaining every included episode for each sampled patient.
For example, substitute `examples/evaluation-uncertainty.yaml` for the evaluation
configuration in the held-out workflow. The report and manifest record the seed,
replicates, confidence level, method and limits. Intervals cover category
proportions and signed synthetic-minus-reference differences for marginals and
selected pairs. Categories come from the original cohorts; each replicate uses
its observed-value denominator. Any zero-denominator replicate makes the affected
interval unavailable, with the valid replicate count reported. Percentiles use
linear interpolation. Small cohorts may yield unstable intervals; these describe
sampling variability conditional on the inputs, not clinical, causal, privacy,
or external validity. Temporal and longitudinal metrics have no intervals.

The optional manually curated evidence registry records fictional assumptions,
their scope, limitations and explicit parameter links. It does not establish
clinical validity, causal effects, privacy or external validity. Registry
fingerprints identify serialized content, not independent review. Evidence
references require `--evidence-registry`; unreferenced legacy configurations
continue to work without one. Do not include restricted identifiers, credentials
or sensitive paths in a registry.

A fictional evidence-backed workflow (use fresh output paths):

```text
cargo run --offline -p janus-cli -- split examples/study-evidence.yaml examples/fixture.yaml examples/split-for-fit.yaml /tmp/janus-evidence-split --evidence-registry examples/evidence.yaml
cargo run --offline -p janus-cli -- fit examples/study-evidence.yaml /tmp/janus-evidence-split/development.yaml examples/fit.yaml /tmp/janus-evidence-fit --evidence-registry examples/evidence.yaml --split-manifest /tmp/janus-evidence-split/manifest.yaml
cargo run --offline -p janus-cli -- generate examples/study-evidence.yaml examples/generator-repeated-evidence.yaml /tmp/janus-evidence-generated --evidence-registry examples/evidence.yaml
cargo run --offline -p janus-cli -- evaluate examples/study-evidence.yaml /tmp/janus-evidence-generated/fixture.yaml /tmp/janus-evidence-split/holdout.yaml examples/evaluation-longitudinal.yaml /tmp/janus-evidence-eval --evidence-registry examples/evidence.yaml --split-manifest /tmp/janus-evidence-split/manifest.yaml --synthetic-manifest /tmp/janus-evidence-generated/manifest.yaml
```

Pass the split and synthetic manifests explicitly to check their fixture and
registry identities and carry generated assumptions into evaluation. A fitted
generator binds the registry fingerprint and requires the same registry during
generation. Manifests include referenced records, build and platform information;
these fields are informational and do not guarantee repeatability across
environments. Version 1 registry links use `study.follow_up_days`,
`study.variable.NAME`, `generator.coverage`, `generator.variable.NAME.value`,
and `generator.repeated.NAME.count` or `.timing`.

The repository includes a small Rust vertical slice. `janus-cli generate` samples
fictional events from a separate, versioned configuration of categorical
distributions and builds a cohort from them. Version 1 samples independently;
version 2 supports conditional tables over earlier variables. The generator is an
illustrative assumption, not a fitted model or evidence of clinical validity.
`janus-cli validate` checks
fictional YAML study and event fixture files; `janus-cli run` constructs an
episode cohort and writes `cohort.yaml`, `exclusions.yaml`, `summary.yaml`,
`integrity.yaml`, `diagnostics.yaml`, and `manifest.yaml`. The summary counts
source patients separately from episodes; derived value counts cover included
episodes. Diagnostics describe this fixture and do not establish clinical or
other external validity.

Included rows retain index-time eligibility values and their source event IDs
separately from values selected through the end of follow-up. Eligibility
equality compares the input strings after type validation.

Study schema version 2 assigns each variable a baseline, index-context, or
follow-up-outcome role. Cohort values follow those time windows and declared
observation bounds, and retain a source event ID per variable. Evaluation
compares those selected values and includes their source IDs; its temporal
windows instead describe source events and are not role-specific summaries.
Reports and source IDs can be sensitive. Version 1 studies retain their earlier
selection behavior. See `docs/ARCHITECTURE.md` for the contract.

Run with `cargo run -p janus-cli -- run examples/study.yaml examples/fixture.yaml /tmp/janus-output`.
Generate with `cargo run -p janus-cli -- generate examples/study.yaml examples/generator.yaml /tmp/janus-generated`.
For a fictional conditional association, use `examples/generator-conditional.yaml`
as the generator input. Its probabilities do not establish a treatment effect.
Choose a fresh output path; the study configuration, generated fixture, cohort artifacts, and manifest
are published together. Repeatability depends on software and environment, not
the seed alone.

Evaluate a generated fixture against the separately prepared fictional reference:

```text
cargo run --offline -p janus-cli -- evaluate examples/study.yaml /tmp/janus-generated/fixture.yaml examples/reference.yaml examples/evaluation.yaml /tmp/janus-evaluation
```

Create a reproducible patient-level development/holdout split and verify the holdout during evaluation:

```text
cargo run --offline -p janus-cli -- split examples/study.yaml examples/fixture.yaml examples/split-for-fit.yaml /tmp/janus-split
cargo run --offline -p janus-cli -- evaluate examples/study.yaml /tmp/janus-generated/fixture.yaml /tmp/janus-split/holdout.yaml examples/evaluation.yaml /tmp/janus-evaluation --split-manifest /tmp/janus-split/manifest.yaml
```

Splitting uses seeded FNV-1a followed by a SplitMix64 finalizer and keeps all episodes and events together. The finalizer changes assignments from earlier FNV-1a-only versions; retain existing split artifacts to reproduce earlier analyses. A matching manifest proves only fixture identity; it does not prove correct development use, prevent upstream leakage, or establish temporal, site, clinical, privacy, causal, or external validity. The holdout is an internal partition, not independent external validation.

The caller is responsible for holding reference patients out of model
development. Janus cannot verify independence or upstream leakage. The report
compares descriptive categorical frequencies, not clinical, privacy, causal,
forensic, or external validity. Outputs may themselves be sensitive and must
be handled under applicable data-use terms.

The fictional protocol in `examples/study.yaml` uses the exposure event as the
episode index and describes a 365-day follow-up. `examples/evaluation.yaml`
enables baseline and follow-up windows. Temporal output includes source-event
and recording-day distributions, recording delays, index-relative event days,
episodes per patient, event spans, last observed follow-up and window-specific
observed, missing and absent counts. Window boundaries are inclusive and values
must be recorded by the window end. Indexed episodes are the window denominator;
source-event distributions include excluded episodes. Version 2 fixtures may
declare episode-specific observation start/end days and a descriptive censoring
reason; version 1 fixtures retain unknown coverage. Derived follow-up values are
restricted to both periods, while out-of-period events remain diagnosed source
data. Temporal output reports complete, incomplete, and unknown indexed
episodes, capped observed duration, and censoring-reason counts. Last observed
event remains separate from observation coverage. These metadata do not
establish censoring mechanism or clinical validity. The manifest defines the
populations and records input fingerprints.
Validation rejects recording before the event before a report is written.

Fit the empirical baseline on development data, then generate and evaluate against the untouched holdout:

```text
cargo run --offline -p janus-cli -- fit examples/study.yaml /tmp/janus-split/development.yaml examples/fit.yaml /tmp/janus-fit
cargo run --offline -p janus-cli -- generate examples/study.yaml /tmp/janus-fit/generator.yaml /tmp/janus-synthetic
cargo run --offline -p janus-cli -- evaluate examples/study.yaml /tmp/janus-synthetic/fixture.yaml /tmp/janus-split/holdout.yaml examples/evaluation.yaml /tmp/janus-evaluation --split-manifest /tmp/janus-split/manifest.yaml
```

For a fictional conditional association, split `examples/fixture-conditional.yaml`
with `examples/split-for-fit.yaml`, fit the resulting development fixture with
`examples/fit-conditional.yaml`, then generate and evaluate the holdout with
`examples/evaluation-pairs.yaml` and the split manifest. Fit schema version 2
uses complete observed parent-child records and rejects unsupported parent
combinations; manifest counts describe missing, absent, and excluded records.
These tables represent associations, not causal effects or validated clinical
relationships. The small fictional fixture is only a workflow demonstration.

`examples/fixture-longitudinal.yaml` and `examples/evaluation-longitudinal.yaml`
demonstrate repeated-event evaluation. Version 4 reports event counts, timing,
first-event ordering, coverage, and source IDs. Zero observed events do not
prove absence; incomplete and unknown coverage remain separate. Outputs can
contain sensitive identifiers. See decision 0010 for denominators and limits.

Generator version 4 in `examples/generator-repeated.yaml` samples bounded
repeated follow-up histories from explicit categorical value and count
assumptions. A zero count emits no event; this is not evidence of absence when
coverage is unknown. Complete coverage is emitted only when explicitly
configured. Days are uniformly sampled over inclusive bounds and recording day
equals event day. This fictional model does not estimate trajectories,
missingness, censoring, or causal effects. See decision 0011.

For descriptive outcome timing, use the same fictional split with
`examples/fit-timing.yaml` and `examples/evaluation-timing.yaml`. Version 3
fits outcome value and inclusive day bin together only for episodes with
declared complete follow-up, then samples a day uniformly within the selected
bin and declares generated follow-up coverage. The fit manifest reports excluded
states and conditional table denominators. Coverage is an input assumption,
not evidence that censoring is independent or that timing is clinically valid.

Fitting counts observed follow-up values among included development episodes and records missing and absent values separately. The independent marginals are descriptive only: they have no causal interpretation, do not model temporal dependencies or repeated trajectories, and provide no privacy or clinical-validity guarantee. A fingerprint records fixture identity but does not prove the development data was used without leakage.

- [Contributor and agent guidance](AGENTS.md)
- [Current state and session handoff](docs/PROJECT_STATE.md)
- [Proposed architecture](docs/ARCHITECTURE.md)
- [Retrospective study model](docs/STUDY_MODEL.md)
- [Roadmap](docs/ROADMAP.md)
- [Decision records](docs/decisions/README.md)
Continuous evaluation is opt-in via `continuous.variables` in the evaluation
configuration. Selected integer and number variables report observed, missing,
absent counts, moments, interpolated quantiles, empirical CDF distance, and,
when uncertainty is configured, patient-level bootstrap intervals. These are
descriptive comparisons conditional on the supplied cohorts.

## Local data procedure

The CSV / Parquet / DuckDB event adapter is verified with fictional examples;
it has not been used to convert the Early Drain table into event records. The
separate flat descriptive workflow has been run on the user-provided approved,
deidentified cohort. Before using any dataset adapter, confirm governance and
data-use scope, validate mappings and outputs, and retain only permitted
artifacts. These steps do not constitute anonymization, clinical validity,
causal validity, privacy validation, or external validation. Janus does not
perform pseudonymization or key management. Reports and fingerprints may be
sensitive.

For an explicitly configured flat patient-level CSV, `describe-flat` emits only
aggregate categorical counts and numeric quantiles, development/holdout
summaries, a development-fitted empirical whole-row resampling cohort,
thresholded synthetic-to-holdout descriptive comparisons, and a reproducibility
manifest; it does not build event episodes or estimate treatment effects. The
input, config, and new output directory must resolve beneath the local ignored
`datasets/` directory. For example, from the repository root:

```text
cargo run --offline -p janus-cli -- describe-flat datasets/ed.csv datasets/early-drain-descriptive.yaml datasets/results/description-run
```

The local workflow runner checks aggregate denominator reconciliation and byte-
identical replay of its report and manifest. Thresholds are workflow diagnostics,
not clinical acceptance criteria. The configured patient-level bootstrap emits
percentile intervals and valid-replicate counts; intervals are unavailable if
any replicate has a zero observed denominator:

```text
scripts/run-flat-descriptive.sh datasets/ed.csv datasets/early-drain-descriptive.yaml datasets/results/description-run
```

Blank and `NA` are missing unless a field-specific structural-absence policy is
explicitly approved. Fingerprints are identity checks, not privacy controls.
The repository-local `datasets/` directory is not secure storage; use the
command only where local processing and output retention are approved.

The flat workflow does not replace the governance checklist. Keep the source,
dictionary, dataset-specific config, report, and manifest in approved storage;
record the approval scope and output-retention decision there. The generated
row bootstrap is empirical and descriptive, not a clinical or causal model.

The fictional adapter workflow uses a mapping containing the study,
column names, a pre-deidentification declaration, an explicit permitted-use
declaration and a description of that use:

```text
cargo run --offline -p janus-cli -- validate-csv examples/source.csv examples/mapping.yaml
cargo run --offline -p janus-cli -- import-csv examples/source.csv examples/mapping.yaml /tmp/janus-import-example
cargo run --offline -p janus-cli -- inspect /tmp/janus-import-example/data.parquet /tmp/janus-inspect-example
cargo run --offline -p janus-cli -- run examples/study.yaml /tmp/janus-import-example/data.parquet /tmp/janus-cohort-example
cargo run --offline -p janus-cli -- export-csv /tmp/janus-import-example/data.parquet /tmp/janus-export-example.csv
```

Use fresh output paths. Mapping values name CSV headers, with one row per source
event. Empty value and missing-reason cells represent no value in that column;
exactly one must be populated. To represent an observed empty string, map the
optional `value_present` column and set it to `true`; set it to `false` for a
missing value. Exports retain the mapped column names, including this column when mapped. If
the mapping cannot represent an existing empty string or observation metadata,
export uses canonical headers; map those headers when reimporting. An absent event has no row. Optional observation
columns must be mapped together and agree on every row of an episode. Parquet
retains original value spelling in addition to typed columns. Fingerprints are
identity checks, not cryptographic proofs or privacy guarantees. Inspection is
source-event analysis and does not replace study-specific cohort selection.
The current adapter materializes source events in memory during import and
validation; size inputs to available memory. Arrow, Parquet, DuckDB and software
version changes can affect serialized bytes or floating-point results.

The bundled DuckDB 1.2.2 Parquet extension needs a C++ compiler. On the tested
`x86_64-unknown-linux-gnu` target, workspace Cargo configuration includes the
standard `cstdint` header omitted by its bundled Thrift sources. This workaround
is scoped to that target and is not passed to MSVC targets. A preexisting
target-specific `CXXFLAGS_x86_64_unknown_linux_gnu` overrides the configured
value and must retain the workaround if needed. Other targets and compilers
require independent verification.
