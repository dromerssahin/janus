# Roadmap

The milestones are proposals and may change as evidence and clinical
collaboration clarify the first study. Each milestone should leave a runnable,
tested increment, with documentation reflecting what is actually implemented.

## 0. Scope and protocol

- Select a narrow retrospective research question with clinical collaborators.
- Define population, index, variables, exposure, comparator, outcome, follow-up,
  intended estimand, and plausible data sources. Identify unknowns explicitly.
- Check access terms and whether source variables support the question. No real
  dataset is needed for the initial software fixture.

Done when a fictional example study and its assumptions can be reviewed without
implying it is a validated clinical protocol.

## 1. Minimal vertical slice

- Create a small Rust workspace and CLI when implementation begins.
- Define versioned study and scenario inputs, basic temporal validation, a seeded
  illustrative generator, and a run manifest.
- Generate fictional records and a basic integrity report; preserve errors and
  document reproducibility limits.
- Test deterministic behavior under the stated conditions and invalid inputs.

Done when a fresh checkout can run the example and reproduce its documented
output under the stated environment, without real data or clinical claims.

## 2. Retrospective cohort semantics

- Add source mapping and cohort construction over invented event fixtures.
- Implement eligibility, index and follow-up semantics, missingness, exclusions,
  and temporal leakage checks for the selected example.
- Report patient and episode counts and reasons for exclusion.

Done when boundary cases and patient-level splits are tested against the study
contract. Expand semantics only as concrete studies require them.

Status: implemented for the fictional event fixture contract. The library and
CLI validate versioned study/fixture YAML, construct stable episode-level rows,
retain exclusions and source IDs, distinguish missing from absent values, and
emit inspectable cohort, exclusion, summary, integrity, diagnostics, and manifest artifacts. Equality
eligibility is the only supported expression; broader rule languages remain
deferred.

Cohort summaries and initial descriptive fixture diagnostics are implemented.
The next incremental milestone is to extend fixture diagnostics as concrete
study contracts require, including richer provenance and temporal checks,
without treating fixture results as validation against independent data.

## 3. Evidence and evaluation

- Add manually reviewed, provenance-bearing evidence records before automated
  retrieval or extraction. Connect parameters to evidence and assumptions.
- Add distributional and temporal diagnostics with explicit reference datasets,
  sample sizes and uncertainty. Specify what cannot be evaluated without real data.
- Integrate an approved dataset only after checking its suitability and terms.

Done when an evaluation report distinguishes fictional demonstration from any
real-data assessment and records held-out partitions and known limitations.

## 4. Research extensions

Introduce causal interventions, counterfactuals, domain-specific anatomy or
biomechanics, privacy attacks, forensic models, external validation, and optional
language interoperability only with explicit contracts and appropriate expertise.
Prioritize based on the chosen protocol and data availability; none is implied to
be validated by the earlier milestones.
