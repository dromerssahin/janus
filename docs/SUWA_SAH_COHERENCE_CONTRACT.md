# Suwa SAH six-month outcome coherence contract

**Status:** frozen technical development contract; source and outcomes were
previously inspected. This contract does not define an independent reference.

## Unit and variables

The unit is one Suwa SAH patient row as supplied by the source workbook. The
technical task uses the recorded sex field, admission WFNS grade, and the
source's six-month mRS outcome. Repeated instruments and any source grouping
must remain together. `F` and `M` are mapped to female and male based on the
published aggregate counts; the source dictionary does not provide an explicit
codebook, so this mapping is an uncertainty.

WFNS is treated as an admission ordinal grade and mRS as the full categorical
state 0–6. The utility diagnostic additionally defines mRS 0–2 as favorable and
3–6 as poor. Blank and `NA` remain missing and are excluded from labeled utility
denominators. No missing outcome is interpreted as survival, death or a
favorable/poor label. Individual event and recording times are unavailable.

## Scope and checks

The existing seed-41 EARLYDRAIN development partition supplies fitting data;
the inspected EARLYDRAIN holdout remains excluded. Suwa is scored as a
developmental cross-cohort technical reference with 153 rows. Candidate runs
use the same variables, sample size, seeds 11/22/33, marginal and joint TVD,
utility Brier score, missingness counts, unseen-state counts and backoff counts.
Rows, predictions and fitted models remain in memory.

All documented states remain reviewable. No undocumented clinical relationship
is imposed. The source describes six months after treatment while EARLYDRAIN
uses 180 days; individual timing and patient-level non-overlap are unverified.
Results therefore support only a descriptive, inspected cross-cohort technical
comparison and do not establish clinical, causal, privacy or external validity.
