# Forensic Baseline Report (Fictional Fixture)

## Scope and Bounded Claims

This report records aggregate-only technical forensic metrics comparing the
Empirical (`examples/fit.yaml`) and Forest/Conditional (`examples/fit-conditional.yaml`)
baselines against the fictional fixture (`examples/fixture-conditional.yaml`).

- **Evidence boundary**: Fictional fixture only. No clinical plausibility,
  independent validation, causal validity, privacy safety, or model superiority
  is claimed.
- **No patient-level records**: Only aggregate statistics, schema fingerprints,
  and configuration metadata are recorded.

## Reproduction

```bash
janus-cli fit examples/study.yaml examples/fixture-conditional.yaml examples/fit.yaml /tmp/janus-forensic-bench/fit-empirical
janus-cli generate examples/study.yaml /tmp/janus-forensic-bench/fit-empirical/generator.yaml /tmp/janus-forensic-bench/synth-empirical
janus-cli fit examples/study.yaml examples/fixture-conditional.yaml examples/fit-conditional.yaml /tmp/janus-forensic-bench/fit-forest
janus-cli generate examples/study.yaml /tmp/janus-forensic-bench/fit-forest/generator.yaml /tmp/janus-forensic-bench/synth-forest

janus-cli forensic-eval --real /tmp/janus-forensic-bench/real.csv --synthetic /tmp/janus-forensic-bench/empirical.csv --seed 42
janus-cli forensic-eval --real /tmp/janus-forensic-bench/real.csv --synthetic /tmp/janus-forensic-bench/forest.csv --seed 42
```

## Aggregate Results (Seed 42)

### Empirical Baseline (`examples/fit.yaml`)

- **Real fingerprint**: `fnv1a64-schema:5a346591fa61f3d8`
- **Synthetic fingerprint**: `fnv1a64-schema:c2ca7b7576a77213`
- **Timestamp**: `2026-11-13T09:38:07Z`
- **Distributional tests (Kolmogorov-Smirnov)**:
  - `event_day`: statistic = `0.2000`, p-value = `0.3844`, effect size = `0.2000`
  - `recording_day`: statistic = `0.2000`, p-value = `0.3844`, effect size = `0.2000`
- **Correlation distance**: Frobenius norm = `0.0`, normalized distance = `0.0` (`n_variables = 2`)
- **Discriminator (Logistic Regression, 80/20 split, `n_train = 416`, `n_test = 104`)**:
  - `auc_roc`: `0.5200`
  - `accuracy`: `0.9615`
  - `precision`: `0.9615`
  - `recall`: `1.0000`

### Forest / Conditional Baseline (`examples/fit-conditional.yaml`)

- **Real fingerprint**: `fnv1a64-schema:5a346591fa61f3d8`
- **Synthetic fingerprint**: `fnv1a64-schema:c2ca7b7576a77213`
- **Timestamp**: `2026-11-13T09:38:07Z`
- **Distributional tests (Kolmogorov-Smirnov)**:
  - `event_day`: statistic = `0.2000`, p-value = `0.3844`, effect size = `0.2000`
  - `recording_day`: statistic = `0.2000`, p-value = `0.3844`, effect size = `0.2000`
- **Correlation distance**: Frobenius norm = `0.0`, normalized distance = `0.0` (`n_variables = 2`)
- **Discriminator (Logistic Regression, 80/20 split, `n_train = 416`, `n_test = 104`)**:
  - `auc_roc`: `0.5200`
  - `accuracy`: `0.9615`
  - `precision`: `0.9615`
  - `recall`: `1.0000`
