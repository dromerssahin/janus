# Project state and handoff

## Study validation handoff (2026-11-10)

A reviewable [draft study contract](STUDY_CONTRACT_DRAFT.md) identifies the
decisions and sign-offs needed for a governed concrete-study run. It is not
approved; no new real-data processing or event mapping was performed. Obtain
study-owner, domain and governance review and complete the contract in the
approved environment before executing the authorized workflow.

The current worktree passed formatting, offline tests (50 library, 2 CLI unit,
13 integration), clippy with warnings denied, and git diff --check on Linux.


## Current Session Handoff (2026-11-10)

The active Early Drain workflow is implemented as an aggregate-only flat-cohort
benchmark in `crates/janus/src/tabular.rs` and the `describe-flat` CLI command.
Run it with `scripts/run-flat-descriptive.sh datasets/ed.csv
datasets/early-drain-descriptive.yaml datasets/results/<fresh-name>`. The
runner validates schema/category domains and aggregate denominators, checks the
manifest source fingerprint, and compares report/manifest bytes across a
deterministic replay. It writes no patient-level partitions or generated rows.

The empirical generator resamples complete development patient rows within
randomized LD/NoLD strata to the holdout group sizes, then compares aggregate
summaries against untouched holdout. Patient bootstrap percentile intervals
cover the development/holdout diagnostics; any zero observed denominator in a
replicate makes that interval unavailable. Thresholds are diagnostic only.
This is not the event-based Janus generator and makes no causal or clinical
claim. `random`, ITT, per-protocol, and as-treated remain distinct variables.

The source is at `datasets/ed.csv`, its dictionary at
`datasets/dictionary.md`, local config/contract and generated outputs also live
under `datasets/`. Git ignores this directory; permissions are owner-only
(`700` directory, `600` files). This local boundary is not institutional
secure storage. Keep all dataset-derived artifacts there and never copy values,
IDs, or fingerprints into tracked files.

The conservative temporal contract uses SAH diagnosis only as the descriptive
reference for supplied relative-day variables; there is no diagnosis timestamp,
and no event-row conversion is made. Blank and `NA` are missing by default.
Structural absence is only supported when an exact per-variable token is
explicitly configured; Early Drain currently configures none because its
dictionary gives a generic NA caveat. The dictionary-only `vs_angio_ctrl`
field is absent from the CSV and is not synthesized.

Latest verification: `cargo fmt --all -- --check`, `cargo test --offline
--all-targets` (50 library, 2 CLI unit, 13 integration tests),
`cargo clippy --workspace --all-targets --offline -- -D warnings`,
`git diff --check`, and a local benchmark report/replay all pass. The latest
review found no actionable defect. Remaining limits: outputs remain local
cohort-derived summaries; no independent privacy, clinical, causal, or external
validation is established. Start a new session by inspecting `git status` and
preserving the existing uncommitted work. Treat the Early Drain section below
as authoritative; later milestone notes are historical unless explicitly
reconciled with this current handoff.

## Concrete descriptive benchmark milestone

Added `examples/benchmark.yaml`, `docs/BENCHMARK.md`,
`docs/GOVERNANCE_READINESS.md`, and `scripts/run-benchmark.sh`. The benchmark
composes the validated fictional split, fit, generate, and evaluate workflows,
declares populations, denominators, thresholds, temporal semantics, and known
perturbation failures, and emits only compact summary/manifest artifacts. The
governance checklist is procedural guidance and no real data is included.
Verification passed on 2026-11-10: formatting, 45 library tests, 2 CLI unit
tests, 12 integration tests, Clippy with warnings denied, diff check, and a
fresh end-to-end benchmark run under `/tmp/janus-benchmark`. Remaining limits
are unchanged: metrics are descriptive and fictional, and no independent
privacy, causal, clinical, or external validation is established.
The wrapper also evaluates the synthetic cohort against both untouched holdout
and reference fixtures. Deterministic timing and duplicate-ID perturbations are
checked in as `examples/fixture-perturbed-*.yaml`; validation rejects both.

## Evidence-link validation review fix

`validate_registry_links` accepts an optional `GeneratorConfig`. During
generation, `generator.variable.<name>.value` links are checked against the
generator's declared variables and repeated-event links against its repeated
event declarations. Study-owned variables remain valid for compatibility with
existing registries; split, fit, and evaluation validate registry syntax
without a generator configuration. This fixes rejection of valid generator-only
variables while preserving unknown-link rejection. The evidence replay
integration test and full workspace checks pass after this change.

## Early Drain dataset status and next step

### Current flat benchmark status

The current flat workflow supersedes the earlier exploratory-only notes below.
It runs an empirical development-row bootstrap generator within each LD/NoLD
allocation group, emits only aggregate synthetic-versus-holdout summaries, and
computes deterministic patient bootstrap intervals for development/holdout
metrics. A fresh local run and replay passed with generated aggregate sizes
matching holdout. No generated row file or identifier is published. This is a
descriptive fidelity baseline and does not create an event-time cohort or make
causal, clinical, privacy, or external-validity claims.

The user reports the Early Drain cohort is approved and deidentified. The
dataset remains under the repository worktree at `datasets/`; it is Git-ignored
and has been locked to owner-only permissions (`700` directory, `600` files) as
the local secure-processing boundary. This is still local filesystem security,
not a substitute for institutional secure storage or a data-use agreement.
The cohort is a 287-row flat table, not Janus's long event fixture. The first
implemented local analysis is aggregate-only LD/NoLD characterization using
`random` allocation, with ITT, per-protocol, and as-treated variables kept
distinct. It excludes the scrambled row key from report content, treats blank
and `NA` as missing, makes no causal claims, and does not infer an event index.

No diagnosis-date column appears in the provided dictionary. The local contract
uses SAH diagnosis as the descriptive reference for relative timing fields,
without claiming an observed timestamp or converting the data into event rows.
Blank and `NA` remain missing by default; structural absence requires an exact
owner-approved token. The contract and output policy are recorded in ignored
`datasets/early-drain-contract.yaml`. Source, dictionary, config, and reports
are under an owner-only (`700` directory, `600` source/config) local directory;
this improves local access control but is not institutional secure storage.
See `docs/GOVERNANCE_READINESS.md`.

The local `describe-flat` command emits `report.yaml` and `manifest.yaml`
atomically. The manifest binds source bytes, config, and aggregate report with
non-cryptographic fingerprints and states their limitations. A deterministic
allocation-stratified development/holdout split feeds a flat empirical
generator that resamples complete development rows within allocation groups
to holdout sizes. It emits aggregate synthetic-versus-holdout summaries, not
row-level synthetic records. Patient bootstrap intervals cover descriptive
development/holdout metrics. Fresh local execution and byte-identical replay
passed. This remains descriptive empirical fidelity, not causal, temporal,
clinical, privacy, or independent external validation.

The local `describe-flat` path was subsequently added as a separate aggregate
workflow for patient-level CSVs. Its dataset-specific configuration and report
are under the Git-ignored `datasets/` directory. The run reported 287 rows,
with 144 randomized to LD and 143 to NoLD, and summarized all 67 source columns
present other than the scrambled row identifier and allocation column. The
dictionary mentions `vs_angio_ctrl`, but that column is absent from the CSV;
it is not synthesized. Blank and `NA` values are combined as missing;
structural absence is not inferred. A metadata-only audit confirmed all
selected fields are unique and every per-field observed+missing denominator
equals its allocation-group patient count. The report is not a patient-level
split, temporal episode model, synthetic-fidelity assessment, or causal
analysis. Tests passed (47 library, 2 CLI unit, 12 integration), along with
formatting, Clippy with warnings denied, and `git diff --check`. The final
aggregate report was regenerated and confirmed Git-ignored. It is cohort-
derived despite containing no row-level records; retain it only under approved
storage and do not copy its values into tracked documentation or examples.
The report records deterministic hash-ranked allocation-stratified
development/holdout counts (seed and proportion in the ignored local config)
and aggregate summaries for each partition, without writing patient-level
partitions or IDs. It also compares development and holdout summaries using
categorical total-variation distance, numeric quantile absolute differences,
and missingness-rate differences with explicit denominators and unavailable
values for empty observed denominators. Synthetic tests verify replay and
metric behavior; a fresh local run confirmed group and variable denominators.
The flat workflow now performs an empirical development-fitted generator by
resampling complete patient rows within each LD/NoLD allocation group to match
holdout group sizes. It retains generated rows only in memory and emits
aggregate generated-versus-holdout summaries; no synthetic row file or ID is
published. The fresh local synthetic benchmark and byte-identical replay
passed, with generated aggregate sizes matching holdout. This generator cannot
create unseen values, model time, infer causality, or establish privacy,
clinical validity, or external validity; it is a descriptive empirical
fidelity baseline, not the event-based Janus generator.

Flat missingness now supports mutually exclusive observed, missing, and
structural-absence counts. Structural absence can be assigned only through
explicit per-variable exact token lists; blank and `NA` remain missing unless
specifically listed. Early Drain keeps all such lists empty because its
dictionary's generic `NA` caveat prevents row-level cause classification. The
latest local aggregate report passed three-state denominator reconciliation;
the regression suite now has 48 library tests, 2 CLI unit tests, and 12
integration tests, with formatting, Clippy, and diff checks passing.
The current refreshed report also passed three-state reconciliation for both
the full cohort and development/holdout aggregates and remains Git-ignored.
Structural absence remains unused for Early Drain until row-level rules are
adjudicated; the dictionary's generic `NA` caveat is not enough to classify
individual records.
`scripts/run-flat-descriptive.sh` now runs the local report, validates total,
split, and three-state denominator reconciliation, and checks byte-identical
report/manifest replay without printing cohort values. Its temporary replay
directory is removed on exit. Replay testing found that categorical-distance
summation over a hash set changed report bytes; category domains now use sorted
iteration and replay passes. `describe-flat` requires source, config, and output to resolve under the
same `datasets` directory; an integration test covers rejection of a tracked
config path. Runner output is ignored by Git. Current verification passes:
49 library tests, 2 CLI unit tests, 13 integration tests, format, Clippy with
warnings denied, and diff check. Flat configs can declare the exact source
header set and allowed categorical values; unknown/missing columns and
undeclared categories are rejected. The ignored Early Drain config declares
its observed header and category domains, and a full report plus byte-identical
replay passed with aggregate denominator checks. These observed domains describe
the supplied file and do not establish clinical validity.
The flat split benchmark now computes deterministic patient-row bootstrap
percentile intervals for missingness differences, categorical TVD, and numeric
quantile differences. Row values remain transient in memory; reports expose
only interval endpoints and valid-replicate counts. Resampling is performed
within each allocation-group development/holdout partition. Any metric with a
zero observed denominator in even one replicate has an unavailable interval.
The ignored Early Drain config uses 200 replicates at 95% confidence; the local
report and byte-identical replay completed in about one minute for both runs.
Bootstrap intervals are conditional descriptive sampling uncertainty, not
treatment effects or external validation. Checks pass: 50 library, 2 CLI unit,
13 integration tests, formatting, Clippy with warnings denied, and diff check.
The local benchmark config now declares maximum missingness-rate difference,
categorical total-variation distance, and numeric quantile-difference
thresholds. The report labels per-field pass/fail/unavailable results and a
status summary; the fresh local run reconciled those status totals. These
thresholds are descriptive workflow diagnostics, not clinical criteria, and
the benchmark compares development against holdout summaries rather than
generated synthetic records.

Current work is intentionally uncommitted and includes the complete fictional
benchmark, CSV/Parquet/DuckDB adapter, and this review fix. A new session must
inspect `git status` first and preserve all existing changes. No real data,
credentials, identifiers, or restricted derivatives are present or approved.

Last updated: 2026-11-10. The repository is a Rust workspace with one library
(`crates/janus`) and one CLI (`apps/janus-cli`). Commit `3059f09` is the initial
snapshot. All milestones described below, including the CSV / Parquet / DuckDB
adapter, currently exist as uncommitted work. The worktree is authoritative;
inspect `git status` and preserve existing changes at the start of a session.
`/target/` is ignored.

## CSV / Parquet / DuckDB milestone handoff

The CSV / Parquet / DuckDB milestone is implemented for fictional inputs.
`validate-csv` and `import-csv` check an explicit mapping and declared data use,
then stage typed Parquet, schema, validation and manifest artifacts. `inspect`
uses embedded DuckDB for fixed aggregate queries and `export-csv` normally emits
mapped headers for replay, falling back to canonical headers when required to
retain empty values or observation metadata. Existing workflows accept
fingerprint-checked Parquet while YAML fixtures remain supported. Typed columns
preserve original spellings, missing states, provenance and episode observation
metadata. Fictional source, mapping, manifest and inspection examples are under
`examples/`; see decision 0015.

Verification passed after the latest changes: `cargo fmt --all -- --check`,
`cargo test --offline --all-targets` (45 library, 2 CLI unit and 12 integration
tests), `cargo clippy --workspace --all-targets --offline -- -D warnings`, and
`git diff --check`. The MSVC review finding was addressed by scoping the GCC
`-include cstdint` workaround to `CXXFLAGS_x86_64_unknown_linux_gnu` in
`.cargo/config.toml`. Workspace check, Clippy and formatting pass on the
installed Linux target. The Windows MSVC target is not installed here, so a
cross-build could not be verified; do not claim portability beyond tested
targets without CI evidence.

The adapter materializes data during validation, its header heuristic cannot
establish deidentification, and non-cryptographic fingerprints are identity
checks. Reports can be sensitive; frequency tables are capped at 1,000 rows and
numeric summaries convert integers to floating point. Results are descriptive,
not evidence of clinical, causal, privacy or external validity. No real dataset
has been used or approved. DuckDB 1.2.2's bundled Parquet Thrift sources omit a
standard integer header on the current compiler; `.cargo/config.toml` supplies
it only for the tested `x86_64-unknown-linux-gnu` target, avoiding GCC-specific
flags on MSVC targets. Other compilers and platforms require independent
verification. Next, if approved data and governance review become available,
assess the adapter against a permitted local dataset and a concrete privacy
threat model; governance and external validation remain outstanding.

## New session handoff

- Read `AGENTS.md`, `README.md`, and this file first; consult
  `docs/ARCHITECTURE.md` before changing interfaces or data boundaries. Follow
  the current user request; this handoff does not authorize a new feature.
- The latest completed milestone is the CSV / Parquet / DuckDB adapter described
  above and in decision 0015. Earlier milestones, including continuous numeric
  evaluation (decision 0014), remain below as historical handoffs.
- Start a new task from the user's current request. For code changes, rerun the
  relevant checks above; do not infer that older passing results cover new edits.
- The adapter is fictional-data tested only. A future local-data milestone
  requires prior governance authorization, already deidentified data, an
  appropriate threat model, and domain review. Do not add real records or
  derivatives to this repository.
- Keep existing uncommitted and untracked work. Examples are fictional; do not
  introduce real patient data, credentials, restricted identifiers, or unsupported
  claims.

## Categorical uncertainty milestone

Evaluation optionally computes independent patient-level percentile bootstrap
intervals for categorical marginals and selected pairs. All included episodes of
a sampled patient remain together; category domains come from the original
cohorts. A zero denominator in any replicate makes the affected interval
unavailable and the report retains valid replicate counts. The report and
manifest record the seed, settings, method and limits. The fictional split,
generate and evaluation workflow has deterministic replay coverage. Bootstrap
intervals describe sampling variability conditional on the supplied cohorts;
they do not establish independence, clinical validity, privacy, causal effects or
external validity. Small samples may be unstable; temporal and longitudinal
uncertainty and multiple-comparison adjustments remain open. See decision 0013
and `examples/evaluation-uncertainty.yaml`.

Verification: `cargo fmt --all -- --check`, `cargo test --offline --all-targets`
(40 library, 2 CLI unit, 11 integration tests), `cargo clippy --workspace
--all-targets --offline -- -D warnings`, and `git diff --check` passed. Next,
assess uncertainty for a concrete temporal or continuous research question with
appropriate statistical expertise.

## Continuous measurement milestone

Evaluation optionally accepts `continuous.variables` and configurable quantiles.
Selected declared `integer` and `number` variables produce observed, missing,
absent and invalid counts, patient and episode counts, mean, sample standard
deviation, linearly interpolated quantiles, and empirical CDF distance. Numeric
values are validated before publication; integer values are parsed as signed
64-bit integers before conversion to the existing floating-point metric
representation. When categorical uncertainty is configured, continuous means,
standard deviations, and signed synthetic-minus-reference means receive
deterministic patient-level percentile bootstrap intervals with valid replicate
counts. Empty observed denominators produce unavailable intervals. See decision
0014 and `examples/evaluation-continuous.yaml`.

Verification passed: `cargo fmt --all`, `cargo test --offline --all-targets`
(40 library, 2 CLI unit, 11 integration tests), `cargo clippy --workspace
--all-targets --offline -- -D warnings`, and `git diff --check`. Metrics remain
conditional descriptive comparisons and do not establish clinical validity,
causal effects, privacy, independence, or external validity. Exact integer
arithmetic beyond the floating-point report representation remains a future
design consideration.

## Evidence and reproducibility milestone

The optional version 1 manual registry records fictional assumptions with exact
study and generator parameter links. Generate, split, fit and evaluate validate
the registry before publication and record its fingerprint and referenced
records; fitted generators bind the fingerprint. Explicit split and synthetic
manifests check the corresponding fixture and registry identity. Manifests also
record package, compiler, target, lockfile, OS and architecture information.
See decision 0012 and the evidence workflow in the README. The registry and its
fingerprint do not establish independent review, causal or clinical validity,
privacy, external validity, or cross-platform repeatability. Code revision and
compiler flags are not recorded. Manifests must be supplied explicitly for
cross-command verification; these checks do not establish independence or prevent
upstream leakage. There is no literature retrieval or real-data integration.

The fictional repeated-event generate, split, fit and evaluate workflow succeeded
with registry and manifest checks. Integration coverage includes replay, changed
registry content, rejected missing or mismatched registries, and pre-publication
rejection. The later review did not identify a sufficiently substantiated
blocking defect; it did not independently run the test suite and did not cover
the full change. Additional review remains useful before adding real sources or
additional model families.
Verification passed: `cargo fmt --all -- --check`, `cargo test --offline
--all-targets` (39 library, 2 CLI unit, 10 integration tests), `cargo clippy
--workspace --all-targets --offline -- -D warnings`, and `git diff --check`.

The worktree contains the complete uncommitted fictional workflow through
configured repeated-event generation. Do not reset or discard existing changes
because the base commit predates them.

## Observation and censoring milestone

Fixture schema version 2 now optionally declares one observation period per
patient/episode, with an optional censoring reason. Version 1 fixtures remain
accepted and have unknown observation coverage. Validation rejects duplicate or
unknown episode declarations, reversed periods, and periods that do not include
the index. Cohort follow-up values are restricted to the study follow-up and
declared observation; out-of-period events remain source data. Temporal reports
include complete, incomplete, and unknown indexed-episode counts, capped
observed duration, censoring-reason counts, and out-of-observation event counts.
This metadata is descriptive and does not establish censoring mechanism,
clinical validity, causal effects, or complete observation when no declaration
exists. See decision 0006 and `examples/fixture-observation-v2.yaml`.

## Earlier milestones

**Configured repeated-event generation milestone:** Generator version 4 now compares and emits bounded repeated
follow-up histories from explicit categorical count and inclusive timing assumptions. The fictional
`generator-repeated.yaml` workflow generates, replays, and evaluates against version 4 longitudinal
diagnostics. Counts are bounded at 100, IDs and ordering are deterministic, complete observation is
explicit, and zero events remain distinct from absence. Validation rejects unsupported roles, malformed
probabilities, invalid bounds, repeated indexes, and conditional repeated distributions. See decision 0011.
Verification after implementation: `cargo fmt --all`, `cargo test --offline --all-targets` (38 library,
2 CLI unit, and 9 CLI integration tests), `cargo clippy --workspace --all-targets --offline -- -D warnings`,
and `git diff --check` passed. A fresh generate → evaluate → validate CLI workflow also succeeded; the
version 4 report included complete coverage and zero/multiple count categories. Tests verify exact 0 and
100 count behavior, unique IDs, ordering, inclusive range, deterministic replay, unknown versus complete
coverage, changed longitudinal metrics, and rejection of invalid limits and probabilities.

The latest review raised a hypothetical collision for four-digit event indexes.
That configuration is rejected above 100 events, but IDs now use an unpadded
decimal index (`...-repeated-outcome-100`) so the invariant remains true if the
limit changes. A regression checks uniqueness across multiple repeated
variables. The held-out integration test runs split → generate → evaluate with
`--split-manifest`, verifies recorded holdout provenance, and compares shifted
timing metrics.

**Longitudinal evaluation milestone:** Evaluation version 4 compares repeated
event counts, event days, first-event ordering and elapsed days, with coverage
classification, provenance and explicit denominators. The fictional repeated-
event CLI workflow replays deterministically; tests exercise missingness,
coverage and changed ordering. See decision 0010 for denominators and limits.
The subsequent review found no definite actionable regression in the inspected
portions, but did not cover the full diff or run the suite; confidence is limited.
Reports retain episode identifiers and source provenance and can be sensitive.

**Outcome timing milestone:** `OutcomeTimeBin` and inclusive-bin
validation and deterministic unbiased bounded day sampling are present.
Generator version 3 supports one timed outcome, index day zero, and optional
declared complete observation; its direct regression and existing suite pass.
`outcome_timing_state` classifies complete, unknown and incomplete coverage and
observed, missing and absent values using the selected source event. Fit version
3 now builds initial coverage-restricted timing distributions and emits version
3 generator configuration. Evaluation version 3 compares coverage-restricted
outcome-by-bin cells; a shifted-timing test passes. Per-table denominators and
exclusion counts are recorded. The fictional split, fit, generate and evaluate
workflow has replayed byte-identically in this environment. The automated suite
covers mixed coverage and CLI replay. See decision 0009 for assumptions.
The subsequent review found no definite actionable regression, but did not
independently run the full suite or verify all behavior; residual risk remains.

Version 1 study eligibility now respects declared fixture observation bounds:
an event before observation starts cannot establish eligibility. A regression
checks exclusion, inclusive observation-start selection, and undeclared
coverage. Version 1 fixtures without declared observation retain their existing
behavior.

**Relationship fidelity milestone:** Fit schema version 2 builds conditional
tables with parent-state accounting and study and fixture fingerprints.
Evaluation schema version 2 supports named categorical pairs. Tests cover counts,
missing parents, timing, sparse combinations, altered associations, and version
1 workflows. Two fresh fictional split-to-evaluation runs produced identical
artifacts in the tested environment. See decision 0008; these associations are
descriptive and do not establish causality or clinical validity.

Patient splitting now applies a SplitMix64 finalizer to the seeded FNV-1a hash
to avoid clustering similar identifiers. Assignments differ from the previous
FNV-1a-only algorithm; retain prior split artifacts to reproduce earlier work.
The manifest records the algorithm. This improves mixing but does not guarantee
representative partitions or exact proportions.

Study schema version 2 declares variable roles and uses role-aware cohort
selection; the fictional example has been migrated. Cohort rows retain
per-variable source IDs and evaluation reports role and source IDs. Eligibility
uses the same selected values. Before the split mixing change, a fictional
split-to-evaluation workflow ran twice with byte-identical outputs. After the
change, the full workflow ran once successfully in fresh directories; the
split integration test also verified replay in this environment.
Temporal windows remain source-event diagnostics, not role-specific summaries.

The concrete fictional episode protocol is implemented and the review-found
temporal boundary overflow is fixed. Follow the user's current request; do not
treat this handoff as authorization to start a new feature. Read `AGENTS.md`,
this file, and `README.md`; consult `docs/ARCHITECTURE.md` before changing
interfaces or data boundaries.

- Protocol example: `examples/study.yaml` uses exposure at day 0 as the episode
  index, baseline severity and comorbidity as index-available baseline values,
  treatment group as index-time context, and binary outcome through inclusive
  day 365. Episodes are identified by `(patient_id, episode_id)`.
- Protocol fixtures and workflow configs are aligned in `examples/fixture.yaml`,
  `reference.yaml`, `generator.yaml`, `fit.yaml`, `evaluation.yaml`, and split
  configs. Decision record 0007 documents the semantics and out-of-scope
  clinical/causal claims.
- Temporal observation completeness uses widened `i128` arithmetic when adding
  follow-up days to an index event, so valid `i64` boundary fixtures cannot
  panic or wrap in release builds.

- Earlier work includes descriptive temporal evaluation, observation and
  censoring metadata, and the split review fix: episode counts use
  `(patient_id, episode_id)` pairs everywhere, including split manifests. A
  regression test covers reused episode identifiers across patients.
- An earlier code verification passed `cargo fmt --all -- --check`,
  `cargo test --offline --all-targets` (37 library, 2 CLI unit, and 8 CLI
  integration tests, including the sequential-ID mixing and version 1
  observation-bounded eligibility regressions),
  `cargo clippy --workspace --all-targets --offline -- -D warnings`, and
  `git diff --check`. These are prior results, not a substitute for running
  checks after future changes.
- Version 3 fits one descriptive outcome-time distribution. Repeated trajectories
  and censoring mechanisms remain unmodeled; categorical and timing fits do not
  justify causal or clinical claims.
- Reference independence and leakage cannot be verified by fingerprints.
  There is no real-data adapter, approved clinical protocol, causal model,
  privacy guarantee, or independent external validation.
- CLI artifact destinations must be fresh. The README documents a fictional
  split, fit, generate, and evaluate workflow; its `/tmp` paths may already exist.

## Temporal evaluation milestone

Evaluation version 1 optionally accepts `temporal.windows`, each with a unique
name and inclusive start and end days relative to index. The report includes
per-variable event day, recording day, recording delay and index-relative event
distributions; episodes per patient; source-event spans; last available
follow-up event; and per-window observed, missing and absent episode counts.
Source timing includes excluded episodes, while window counts use all indexed
source episodes. A window chooses the latest event occurring in the window and
recorded by its end. Distributions include explicit denominators, including
zero for empty populations. Validation rejects recording before event; the
reported violation count is therefore zero for accepted fixtures. Event span and
last follow-up event are not observation or censoring duration. See the manifest
for definitions, study and fixture fingerprints, unperformed checks and limits.
The optional holdout fingerprint remains an identity check only. Independent
empirical fitting models neither trajectories nor repeated episodes.

On 2026-11-09, `cargo fmt --all -- --check`, `cargo test --offline`, `cargo
clippy --workspace --all-targets --offline -- -D warnings`, and `git diff
--check` passed. Tests cover timing, recording delays, boundary inclusion,
missing and absent states, repeated episodes, empty populations, validation,
repeatable artifacts, malformed windows, collisions, cleanup, holdout identity,
and split-to-fit-to-generate-to-evaluate. The documented fictional workflow was
also run in fresh temporary directories. This paragraph records the earlier
milestone; declared coverage and single-outcome timing fitting were added later.

## What works

`janus-cli evaluate STUDY SYNTHETIC REFERENCE CONFIG OUTPUT` constructs both
cohorts with the same study and writes a separate version 1 evaluation report
and manifest. It reports exclusions, missing and absent values, observed-value
categorical frequencies and absolute differences. An optional explicit pair of
string or boolean variables enables complete-pair joint frequencies. The caller
is responsible for a reference held out from development; independence and
upstream leakage are not verified. This descriptive comparison establishes no
clinical, privacy, causal, forensic or external validity. See the fictional
`examples/reference.yaml` and `examples/evaluation.yaml` and the README command.
The output contains `evaluation.yaml` and `manifest.yaml`, staged together at a
fresh destination. Observed-value counts are the marginal denominators; joint
denominators count complete observed pairs. Boolean domains contain both values;
other domains contain the union of observed strings, including numeric strings
treated as categories. Zero denominators produce null proportions and differences.
The manifest records the evaluation configuration, input identities, artifact
names, lockfile fingerprint and build and platform metadata. It does not include
input contents, code revision or compiler flags. When a split manifest is
supplied, the evaluation manifest also records that its reference matched the
declared holdout fingerprint.

`janus-cli generate STUDY GENERATOR OUTPUT` samples fictional events from
explicit categorical distributions, then runs the existing cohort workflow.
Generator schema version `1` uses independent distributions. Both versions
require a seed, 1 to 1,000,000 episodes, and a distribution for each configured
variable, including exactly one study index. Outcomes specify a typed string value, probability, event day and
recording day. Probabilities must be finite, in [0, 1], and sum to one within
`1e-12`. Each episode has one fictional patient and one event per configured
variable; unconfigured variables are absent. See `examples/generator.yaml` and
`docs/decisions/0001-configured-generator.md`. This is not a fitted model and
does not establish clinical, causal, privacy or external validity. A separate
`fit` workflow produces the same schema from development data with a provenance
manifest and the same descriptive limitations.

Version `2` also supports parents that appear earlier in sampling order. Each
conditional variable supplies a table covering every combination of its parents'
possible values, including values appearing in different parent rows. Roots use
`outcomes`; conditional variables use `parents` and `table`, with each row's
`when` mapping parent names to values. See `examples/generator-conditional.yaml`.
The fictional association is a configured assumption, not a treatment effect
or clinical evidence. Timing does not imply causation.

The staged generated output contains `study.yaml` (the parsed study serialized
again), `fixture.yaml`, and the six cohort artifacts listed below. The manifest
lists all eight artifacts and embeds the generator configuration, seed, RNG
implementation, CLI package version and reproducibility limitations. To replay,
use the saved study and extract `generator.configuration` from `manifest.yaml`
as a generator YAML input. The saved study preserves parsed values, not the
original formatting or comments. The manifest records the lockfile fingerprint,
build and platform metadata, and input fingerprints. It does not capture code
revision or compiler flags; retain those separately when needed.

`janus-cli validate STUDY FIXTURE` validates supported study and fixture YAML
versions. `janus-cli
run STUDY FIXTURE OUTPUT` constructs a cohort from fictional source events; it
does not generate synthetic events. Use `examples/fixture.yaml` as the second
input. The older `examples/scenario.yaml` is not an input to the current CLI.

The run writes `cohort.yaml`, `exclusions.yaml`, `summary.yaml`,
`integrity.yaml`, `diagnostics.yaml`, and `manifest.yaml`. Artifacts are staged
beside the destination and renamed into place. An existing output path is
rejected; use a fresh path for each run. The manifest lists the artifacts.

`janus-cli split STUDY FIXTURE CONFIG OUTPUT` partitions by distinct patient using seeded FNV-1a followed by a SplitMix64 finalizer. It keeps every patient's episodes and events together and writes development/holdout fixtures and a manifest with requested/actual patient proportions, patient and episode counts, algorithm, artifact names, and the holdout fixture fingerprint. Empty partitions are published. Split manifests are accepted by `evaluate --split-manifest PATH`; the supplied reference must match the recorded FNV-1a fingerprint of the canonical serialized fixture. This checks fixture identity only. It does not prove correct model-development use, upstream leakage prevention, or temporal, site, clinical, privacy, causal, or external validity. The holdout is internal, not independent external validation. See `examples/split.yaml` and decision 0003.

The unit of analysis is an episode, identified by patient and episode IDs.
There is at most one index event per episode; episodes without one are retained
as exclusions. Eligibility supports equality only and uses event and recording
times at or before index. Included rows preserve those eligibility values and
source event IDs separately from values selected through the inclusive follow-up
end. Derived values distinguish observed, explicitly missing, and absent.
Summary value counts cover the follow-up values in included rows, not the
separate eligibility values. Patient and episode counts are distinct.

Validation rejects duplicate event IDs, unknown variables, invalid event timing,
missing provenance, multiple index events, and observed values or equality
operands that do not match their declared types. Boolean values are `true` or
`false`; integers are signed 64-bit; numbers are finite 64-bit floating point.
Equality compares the original strings, so equivalent numeric spellings need not
match. Follow-up overflow is rejected during a run.

Diagnostics are descriptive records with numerators, denominators, statuses and
limitations. They cover fixture timing, provenance and source references, index
coverage, eligibility, missingness, and episodes per patient. Input validation
rejects invalid timing and missing provenance before a run; the library
diagnostic function can also inspect invalid fixtures. No clinical, privacy,
forensic, causal, or external validity follows from these checks.

## Verification

The patient split and holdout provenance workflow passed `cargo fmt --all`,
`cargo test --offline`, `cargo clippy --workspace --all-targets --offline -- -D warnings`,
and `git diff --check` on 2026-11-09. Tests cover repeated episodes, stable
assignments, empty and extreme partitions, invalid proportions, partition count
reconciliation, artifact repeatability, matching holdout verification and
rejection after reference modification. A fictional split-to-evaluation CLI
workflow and validation of the development fixture also ran successfully.

The held-out evaluation passed `cargo fmt --all -- --check`, `cargo test
--offline`, `cargo clippy --workspace --all-targets --offline -- -D warnings`,
and `git diff --check` on 2026-11-09. A generated fictional fixture was also
evaluated against `examples/reference.yaml` using `examples/evaluation.yaml`.
Tests cover descriptive counts, missingness, exclusions, empty denominators,
joint cells, invalid input, collisions, artifact lists and repeatability in the
tested environment.

The generator and study-retention changes passed the following on 2026-11-09:

```text
cargo fmt --all -- --check
cargo test --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
git diff --check
```

The conditional example generation and fixture validation also ran. The
integration suite covers both generator versions, including replay from the
saved study and manifest configuration, changed-seed behavior, conditional table
validation and generated
artifact consistency, along with type rejection, preservation of index-time
eligibility and follow-up values, time boundaries, missingness, provenance
diagnostics, summary reconciliation, staging cleanup and collisions, malformed
inputs, manifest consistency, and repeatable artifacts.
For a manual run, choose a destination that does not already exist:

```text
cargo run --offline -p janus-cli -- generate examples/study.yaml examples/generator-conditional.yaml /tmp/janus-new-output
cargo run --offline -p janus-cli -- validate examples/study.yaml /tmp/janus-new-output/fixture.yaml
cargo run --offline -p janus-cli -- evaluate examples/study.yaml /tmp/janus-new-output/fixture.yaml examples/reference.yaml examples/evaluation.yaml /tmp/janus-new-evaluation
```

Identical fixture inputs produced byte-identical artifacts in the tested
environment; changes in dependencies, platform, or implementation may change
serialization or results.

## Open work

- No approved clinical protocol, permitted real dataset, real-data adapter,
  causal model, privacy guarantee, or independent validation exists.
- The example eligibility list is empty. Equality is the only supported rule;
  numeric equality is textual and richer expressions are deferred.
- Fixture diagnostics do not establish the authenticity of provenance or study
  validity. Further checks require concrete study contracts and explicit limits.
- Verification of reference independence remains future work. The generator creates one episode per patient; repeated generated
  episodes and dependencies beyond categorical tables are unsupported.
- Evaluation now optionally computes continuous numeric summaries and patient bootstrap intervals; temporal uncertainty and privacy
  attacks or external validation. It does not establish whether its inputs are
  independent or suitable for a particular study.

- Generator version 4 is intentionally limited to root categorical repeated
  variables. It does not fit count distributions, trajectories, event-to-event
  dependence, missingness, censoring, treatment effects, or causal mechanisms.
  Count probabilities and timing ranges are explicit fictional assumptions.

Future temporal/site splits, causal modeling, privacy analysis, and real-data
adapters require concrete workflows and appropriate expertise. Real-data work
also requires approved data and governance review. See the new session handoff
above for the current next-step decision.

## Current verification commands

```text
cargo fmt --all -- --check
cargo test --offline --all-targets
cargo clippy --workspace --all-targets --offline -- -D warnings
git diff --check
```

The latest implementation run passed all four commands: 45 library tests, 2 CLI
unit tests, and 12 CLI integration tests. Manual generation and evaluation
require fresh destination paths; held-out workflows also require a prior split.

## Fit milestone handoff

`janus-cli fit STUDY DEVELOPMENT-FIXTURE CONFIG OUTPUT` validates the study,
development fixture, and fit configuration, then fits independent empirical
categorical marginals from observed follow-up values in included episodes.
Missing and absent values are counted separately and excluded from probabilities;
variables without observed included values are rejected. It publishes the
existing version 1 generator format as `generator.yaml` and a separate
`manifest.yaml` containing study and fixture identity, source and included
counts, category counts, fit settings, and limitations. The model is descriptive
only: it has no causal interpretation, temporal or repeated-trajectory modeling,
privacy or clinical-validity guarantee, or proof of leakage-free development.
See `examples/fit.yaml`, `examples/split-for-fit.yaml`, and decision 0004.

Fit counts source episodes by the patient and episode identifier pair, matching
cohort construction. Before publishing, it validates the fitted generator using
the same checks as generation, including recording order and index follow-up
overflow. Regression tests cover reused episode identifiers across patients,
invalid timing, the maximum valid boundary, and CLI rejection without output.
On 2026-11-09, the offline test suite, formatting check, clippy with warnings
denied, and `git diff --check` passed after these fixes.

The fictional split-for-fit -> fit -> generate -> validate -> evaluate workflow
completed successfully during the implementation session. Use fresh output paths
because CLI publication rejects existing destinations.
