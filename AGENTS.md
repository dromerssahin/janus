# Janus: guidance for contributors and coding agents

Read this file and `docs/PROJECT_STATE.md` at the start of a session. Consult
`docs/ARCHITECTURE.md` before changing interfaces, data models, or boundaries.
The documents describe a design, not features that already exist.

## Purpose

Janus is a research engine for generating and evaluating synthetic clinical
cohorts, initially motivated by neurosurgery. Its central use case is
retrospective cohort research across different studies, diseases, institutions,
interventions, and outcomes. Do not bake one diagnosis, specialty, score, data
source, or study protocol into the core. Neurosurgical anatomy and biomechanics
are optional domain extensions, not requirements for every study.

The red team generates cohorts and scenarios from explicit assumptions, evidence,
and constraints. The blue team evaluates validity, privacy, forensic
detectability, and the behavior of clinical scores or decision rules. These are
research tools: generated outcomes and counterfactuals are model-dependent
hypotheses, not clinical recommendations or evidence of treatment benefit.

## Design principles

- Prefer a Rust-native core; use external scientific tools through explicit,
  replaceable interfaces when they are better suited to a task. Do not add a
  language bridge or dependency without a concrete need.
- Model studies as versioned configurations and plugins over general primitives.
  Separate a study protocol, observed data, causal assumptions, and simulation
  scenario; none is interchangeable with another.
- Preserve temporal order, eligibility, index dates, treatment assignment,
  follow-up, missingness, censoring, competing events, and variable provenance.
  Never infer that a recorded diagnosis was known before its timestamp.
- Represent uncertainty, source applicability, and assumptions explicitly.
  Literature supports model choices but does not automatically establish causal
  effects. Do not fabricate citations, estimates, or clinical validation.
- Distinguish association, intervention, and counterfactual claims. Require
  declared causal assumptions and report limitations, including confounding,
  selection bias, positivity, and lack of external validation when relevant.
- Keep real records and derived sensitive artifacts out of the repository. Honor
  data-use agreements and access controls. Synthetic data is not automatically
  anonymous or permitted for release.
- Make experiments reproducible: record seeds, configuration, software and model
  versions, inputs and permitted fingerprints, and execution environment. State
  determinism limits; never imply a seed alone guarantees reproducibility.
- Separate hard data-integrity checks from study-specific plausibility constraints.
  Preserve violations and rejection statistics; do not silently discard cases.
- Evaluate on held-out patients and, where feasible, independent sites or data.
  Avoid leakage across patients, time, studies, and preprocessing. Distinguish
  statistical fidelity, clinical plausibility, downstream utility, privacy,
  forensic detection, and causal validity.
- Prefer small, composable interfaces and explicit schemas. Do not create empty
  crates, placeholder implementations, or dependencies solely to mirror a diagram.

## Working practice

- Inspect the repository and current changes before editing. Preserve unrelated
  work. Keep changes focused and add meaningful tests appropriate to the risk.
- Treat `docs/ARCHITECTURE.md` as the current proposed direction, not an
  instruction to implement all modules at once. Record significant decisions and
  alternatives under `docs/decisions/` when implementation makes them concrete.
- Update `docs/PROJECT_STATE.md` when completing a meaningful milestone or
  leaving work incomplete. Record what actually works, verification performed,
  unresolved decisions, and a concrete next step. Do not claim unverified work.
- Keep examples explicitly fictional and non-identifying. Never commit real
  patient records, credentials, restricted datasets, or unapproved derivatives.
- Prefer deterministic fixtures and tests that exercise behavior, including
  temporal leakage, invalid inputs, and provenance where applicable.

## Reading order

1. `README.md`: purpose and current status.
2. `docs/PROJECT_STATE.md`: current handoff and next steps.
3. `docs/ARCHITECTURE.md`: proposed components and interfaces.
4. `docs/STUDY_MODEL.md`: retrospective cohort and causal semantics.
5. `docs/ROADMAP.md`: milestones and acceptance criteria.
