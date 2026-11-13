# HeMoVal development task: clinical-coherence specification draft

**Status: draft, technical review complete on 2026-11-12; unreviewed by
clinicians and study researchers.** This is not clinical judgment or permission
for record presentation.
Prepared 2026-11-12 from the existing documentation and aggregate diagnostic;
not a universal rubric or a protocol for final model selection. Clinicians and
study researchers may still correct and version it before clinical use; see
[decision 0046](decisions/0046-hemoval-technical-review.md).

## Study and scope

Use the already-established within-HeMoVal admission WFNS / follow-up mRS
development task as a bounded first exercise. This two-variable table can test
the review workflow and a recorded association; it cannot portray a complete
clinical patient or demonstrate that a cohort appears organic. It does not
validate a generator trained on a different cohort or task. Extend the study
only through a separately specified, documented and authorized protocol.

The participant is the patient keyed by `record_id`; all repeat instruments
remain grouped. Apply the eligibility, consent, exclusions and source identity
in [decision 0040](decisions/0040-hemoval-reserved-utility.md) and the existing
`datasets/hemoval/documentation-audit.md`. Before extracting either variable,
reconstruct the original seed-101 reservation over all 442 source keys, then
exclude reserved keys; do not rerank eligible patients. The selected development
population has 298 patients. Outcomes and prior results have been inspected;
development comparisons are exploratory, not independent validation or final
model selection. Do not use the inspected EARLYDRAIN holdout or Suwa outcomes.

| Variable | Documented meaning and timing | Coding and uncertainty |
| --- | --- | --- |
| `ha_wfns` / WFNS | Admission WFNS, from the documented baseline event. | Ordinal grades 1–5; dimensionless. Missing is not a grade. |
| `fup_mrs` / mRS | Follow-up mRS in the event designated 12 weeks; published protocol intended 12 weeks ± 2 weeks. | Ordinal grades 0–6; dimensionless. Actual individual assessment timing was not verified. Missing is not a grade or evidence of survival/death. |

These meanings and source event mappings come from the documented source code
audit and original protocol. They are sufficient for exploratory aggregate
analysis; clinical interpretation, limitations and appropriateness for a
clinical-plausibility claim remain separate questions. Retain the
full mRS state for review; the existing utility task uses 0–2 versus 3–6 only
for its declared binary score. No causal interpretation or individual outcome
prediction is implied. A recorded mRS of 6 denotes death in the source coding;
missing mRS does not establish death or survival. Do not infer unrecorded dates,
treatments or other patient characteristics from these fields.

## Integrity versus plausibility

- Preserve documented event-to-variable mapping, participant grouping,
  eligibility and absence of conflicting or ambiguous records. Reject unknown
  codes rather than silently remap; count exclusions and reasons in permitted
  aggregate form. Blank and `NA` are missing unless explicitly documented as
  structural absence. No structural-absence code is assumed for these fields.
- Distinguish an invalid token or unavailable label from a clinically unusual
  observed combination. All documented WFNS/mRS state combinations remain
  reviewable unless clinicians provide sourced, study-applicable justification
  for a hard rule. No relationship, including an unexpected outcome at a given
  admission grade, is automatically treated as impossible.
- Review missingness and its relationship with recorded states; do not replace
  missing mRS with a favorable, unfavorable or death label. Absence and missing
  outcomes never count as utility labels. Do not infer actual follow-up timing.
- Clinicians must identify meaningful patterns, whether the limited two-variable
  presentation supports any record-level judgment, expected variation and rare
  combinations, evidence, uncertainty, severity definitions and disagreements.
  Until documented, these judgments and thresholds are **not specified**.

## Existing evidence and coverage map

The prespecified development diagnostic used patient-level split seeds 101,
202 and 303 and synthetic seeds 11 through 110 in steps of 11. Each split fit
the greedy and interaction DAG on the same training patients and sampled a
training-sized cohort; both were scored against the same inner validation
patients. Those three validation splits overlap. See ignored
`datasets/results/hemoval-utility-diagnostic/plan.md`, `report.yaml`,
`summary.yaml`, and `manifest.json` for configuration, counts and provenance.

| Desired check | Existing support and limitation |
| --- | --- |
| WFNS and mRS marginals; joint states | Per-run marginal and joint total-variation metrics exist; state and outcome counts are reported. Small cells do not establish rare-pattern fidelity. |
| Missingness | State and labeled/unlabeled counts expose some missingness, including missing mRS by WFNS. Structural-absence semantics need study confirmation; no general missingness-mechanism assessment exists. |
| Downstream utility | Paired real- and synthetic-trained Brier scores, per-WFNS counts and calibration summaries, unseen-state fallbacks and generation backoffs are reported. This binary task is a narrow proxy. |
| Across-seed variation | Ten sampling seeds in each of three splits are reported; these are repeated draws and overlapping splits, not independent patients or confidence intervals. |
| Clinical plausibility and severity | No clinician review or approved rubric exists; aggregate joint distance cannot substitute for it. |
| Duplicate/proximity, repairs, full constraints, correlations | Not supplied by this diagnostic. Exact-match diagnostics exist elsewhere in the flat workflow but have not been shown to answer this study's disclosure or realism questions; proximity and full constraint checks are unavailable here. Correlation and continuous-variable assessments are not applicable to this two-ordinal-variable diagnostic as evidence of full-cohort realism. |

Existing mean Brier scores were 0.1827 for real-trained and 0.2097 for
synthetic-trained models, mean paired difference 0.0270 for each DAG variant.
Their identical results in this narrow run do not establish general equivalence.
No uncertainty intervals were calculated. These are prior exploratory results,
not a new evaluation against clinician-approved criteria.

## Proposed exploratory aggregate comparison

The technical aggregate comparison may proceed using the existing two DAGs,
same variables, training populations and synthetic sample counts. Record all
runs, missing denominators, fallback and backoff counts, and unimplemented
metrics. Clinical review is not a prerequisite for this descriptive analysis;
it is required only if the result will support a clinical-plausibility claim.
For any patient-level presentation, use the companion
[blind-review protocol](HEMOVAL_BLIND_REVIEW_DRAFT.md) and verify the source
terms and presentation environment first. Use the same variables,
training populations and synthetic sample counts, and the prior split and seed
plan above for an explicitly exploratory comparison; record all runs, missing
denominators, fallback and backoff counts, and unimplemented metrics. Reuse
existing aggregate results where they answer the approved question; do not
rerun merely to imply a prospective prespecification. Any changed task or new
cohort-level check requires a separately dated exploratory protocol. Never use
the original reserved HeMoVal patients for this iterative work. No results from
this task can select a final model or replace the genuinely reserved reference
required by decision 0043.
