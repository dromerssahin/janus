# HeMoVal development task: blind clinical review protocol draft

**Status: technical review complete on 2026-11-12; optional clinical-review
protocol, not executed.** The source cohort is real-world by its documented
provenance; this protocol addresses the separate question of whether generated
combinations look clinically plausible. No records or ratings have been
prepared. See [decision 0046](decisions/0046-hemoval-technical-review.md).

## Purpose and limits

Test whether reviewers can identify and describe concerns in the documented
admission-WFNS and follow-up-mRS combination, including missing values and
unusual outcomes. This two-field view lacks the clinical context needed to
judge complete patient realism. Allow an explicit **insufficient information**
response. Do not equate failure to identify synthetic records with realism,
privacy or clinical validation. This is an exploratory review of an already
inspected task, not independent assessment or final model selection.

## Access and population gates

Before any row is shown to a third-party reviewer, verify that the source's
license, consent, institutional access and reviewer participation permit this
specific presentation and record the permitted environment and outputs. This
gate applies to external presentation, not local aggregate analysis covered by
the source terms. Apply the original
HeMoVal reservation and eligibility as described in the coherence draft; remove
reserved keys before extracting WFNS or mRS. The original reserved patients,
inspected EARLYDRAIN holdout and Suwa outcomes are excluded. Stop if permission,
patient grouping or safe presentation cannot be established.

Use an authorized, controlled, in-memory display. No identifiers, actual rows,
synthetic rows, predictions, fitted models, screenshots, per-record ratings or
source-to-review mappings may be persisted under this task's aggregate-only
practice. No external service, telemetry, temporary export, browser cache or
automatic recording may retain them. If a safe presentation and aggregation
workflow cannot be demonstrated, stop; do not substitute a file export. Only
permitted aggregate findings and provenance may be stored in ignored
`datasets/` after checking disclosure and source terms. Restrict reviewer
access to what is authorized; do not assume synthetic records are anonymous.

## Proposed blinded procedure

Before sampling records, clinicians and researchers must agree and record the
review population, the number of reviewers and records, sampling and seed plan,
presentation and washout, suitable severity categories and definitions, and
how disagreements will be summarized. Choose samples without inspecting the
final reserved reference. A coordinator may select a mix of permitted real
development records and synthetic records from both baselines using recorded
seeds. Keep patient grouping and any train/review overlap explicit. Do not
oversample rare or missing states without recording the sampling design and
denominators; if deliberately oversampled, report those strata separately and
do not treat review proportions as population prevalence.

Present the same fields, labels and missing-value representation for every
record; conceal source and model from reviewers. Do not insert identifiers or
metadata that reveal source. A coordinator maintains any random order and
source mapping transiently in memory and discloses them only after ratings are
complete. Clinicians assess records independently before any discussion; collect
severity-rated concerns, a short coded reason and insufficient-information
responses using the agreed categories. Free text or examples may disclose
patient details and must not be stored. Record reviewer disagreement and, if
feasible, aggregate agreement without treating repeated review of a record as
independent patients. No fixed severity rubric or clinical threshold is assumed
by this draft.

After review, compute permitted aggregate counts and denominators by source,
model, severity and reason; disclose small-cell handling and absent or
insufficient-information responses. Describe selection, reviewer qualifications,
blinding limitations and disagreements. Avoid identifying rare records through
aggregates; if safe disclosure cannot be established, suppress the result. Do
not report patient-level votes, keys or copies of displayed records.

## Readiness checklist

- Clinician and researcher review, if a clinical-plausibility claim is pursued:
  **pending**.
- Custodian review of source permissions, reviewers and permitted presentation,
  aggregation and retention: **pending**.
- In-memory fictional tooling checks blinding, prohibited fields, missingness,
  duplicate/group handling, reserved-key exclusion, disagreement aggregation
  and small-cell suppression. It does not access real records or prove the
  absence of caches in an external presentation environment.
- Numbers, seed plan, severity definitions and disagreement method frozen before
  sampling: **pending**.
- Suitable genuinely reserved reference and frozen final evaluation: separate
  future step, not supplied by this development exercise.

## Decisions for the clinician and study researcher

Review the two existing drafts together and record the reviewers' roles, date,
version and any disagreements in the approved study documentation. Do not
record individual patient examples or identifiable material in the repository.

1. Does the two-variable presentation support any useful clinical assessment?
   State what can and cannot be judged, and whether this exercise should proceed
   or a separately specified richer task is needed.
2. Are the source definitions, intended timing, missingness distinctions and
   stated limits accurate for the intended question? Identify corrections and
   supporting evidence; do not infer individual follow-up dates.
3. Which relationships or unusual combinations merit review, and what evidence
   supports each? Distinguish hard data-integrity rules from concerns that remain
   possible in real patients. Document uncertainty and disagreement.
4. Agree on the review sample, reviewer count, severity and reason categories,
   insufficient-information response, blinding and agreement summary, and how
   small cells will be handled. Freeze these before selecting review records.
5. Which existing aggregate checks are meaningful for this question, which
   additional checks are needed, and what limitations prevent a conclusion?
   Do not equate observed seed variation with a confidence interval.

Separately, the responsible data custodian and institution must document whether
the proposed reviewers, in-memory presentation, retention and aggregate outputs
are permitted. The existing public source license is documented in
`datasets/hemoval/analysis-log.md`; it does not identify reviewers or establish
the operational access arrangements for this exercise. No contact has been
made or review completed by this preparation.
