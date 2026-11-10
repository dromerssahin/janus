# Concrete study validation contract — draft

Status: **unapproved; no authorization to process data**. This review template
is intended for Early Drain or another nominated study. It records no verified
dataset semantics. Complete and retain the approved contract, dataset-specific
mapping, and signatures in the approved secure environment; do not put sensitive
details or derivatives in this repository.

## Decisions required before a run

| Topic | Study owner and governance reviewers must specify |
| --- | --- |
| Study and purpose | Study identifier and version, descriptive questions, intended population, permitted use, and prohibited claims. |
| Source and population | Approved deidentified source and dictionary versions, selection criteria, exclusions, site and period, and source limitations. |
| Unit and identity | Meaning of a row, patient identity scope, repeated admissions, duplicates, and denominators. |
| Time | Index definition and precision, availability versus event time, follow-up, observation coverage, censoring and competing events; explicitly record unknowns. |
| Variables | For each field: source definition, type, units, permitted values, provenance, availability, role, transformations and validation checks. |
| Missingness | Meaning of each token per field, including structural absence versus missing, and handling in each denominator. |
| Treatment | Definitions and timing of allocation, received treatment and deviations; permitted descriptive comparisons and confounding limitations. |
| Representation | Explicitly approve aggregate-only flat analysis or a separately reviewed event/index mapping. Do not infer event times from column names. |
| Outputs | Allowed artifacts and recipients, disclosure review and small-cell policy, approved storage, access, retention, deletion, and audit requirements. |
| Run and review | Authorized operators, software/configuration versions, permitted input fingerprints, reproducibility limits, quality checks, failure criteria, and reviewers. |

## Execution gate and evidence

The study owner, domain expert, data custodian and governance authority must
record their identities, roles, decisions, dates and applicable approval references
in the secure environment. Confirm data-use permission, deidentification, storage,
output and retention rules before any data is processed. If any required decision
is unresolved, or the source cannot support the approved interpretation, stop.

After approval, execute only the authorized workflow in that environment. Record
input and configuration versions, environment, permitted fingerprints, commands,
counts and exclusions, validation failures, output review, and deviations. Have
the designated reviewers assess whether the mapping and aggregates preserve the
contract before any permitted release. Successful execution is descriptive
workflow evidence, not proof of clinical, causal, privacy or external validity.
See [governance readiness](GOVERNANCE_READINESS.md) for implementation-specific
restrictions.
