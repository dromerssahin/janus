# Security Threat Model and Memory Protection Assessment (`Janus v0.2.0`)

## 1. Purpose and Regulatory Boundary

Janus (`v0.2.0`) is an open-source technical architecture for **contract-driven synthetic cohort synthesis and multi-axis forensic auditing**. Its zero-disk inter-process communication (`--stdio`) design is an **operational data-minimization control**.

> **Explicit Non-Claim:** Zero-disk execution, aggregate JSON manifests, and low empirical membership-inference AUC-ROC **do not** certify formal differential privacy, absolute anonymization, or statutory regulatory compliance under **KVKK**, **GDPR**, or **HIPAA**. Institutional legal/privacy officers must approve every data-governance deployment.

---

## 2. Threat Model Matrix

| Threat / Attack Vector | Status in Janus `v0.2.0` | Implemented Control or Host Requirement |
| :--- | :---: | :--- |
| **Disk persistence of raw splits, synthetic draws, or neural weights** | **In-scope (mitigated for in-memory paths)** | Applies to `benchmark-suite` and `--stdio` in-memory paths (distinguished from the legacy disk-backed `generate` subcommand): `benchmark-suite` splits strictly in memory; Rust `FittedModel` omits `Serialize`/`Deserialize`; Python `--stdio` bridge communicates exclusively over anonymous stdin/stdout JSON pipes (no `train.csv`, `ref.csv`, `samples.csv`, or `model.pkl` written). Verified by empty temp-dir assertions in `pytest` and `cargo test`. |
| **Small-cell denominator disclosure in aggregate manifests** | **In-scope (hardened; restricted export)** | `min_count_suppression` (default `5`) enforces complementary suppression (`1..min_count-1` and remainders `total - count` in `1..min_count-1`) across `suppressed_marginal_observed_split0`, `per_rule`, `soft_diagnostics` (with `violation_rate: null` on suppressed entries), `derivation_audit`, `pooled_derivation_totals`, and `utility_ref_pos`/`utility_ref_neg`. Pairwise denominator matrices (`suppressed_pairwise_complete_split0`) have been removed entirely. Cross-field inference remains possible in rich analytical manifests, so institutional manifests stay restricted. |
| **Patient identifier propagation into synthetic models** | **In-scope (mitigated)** | `--patient-id-column` performs grouped 70/30 splitting in memory (`SplitGroupAudit` confirms `overlapping_patients = 0`), passes only opaque `"G<idx>"` labels for patient-grouped inner tuning, and strips raw identifiers prior to fitting, synthesis, privacy scoring, and manifest export. |
| **Accidental commit of private cohorts or local run logs** | **In-scope (mitigated)** | `.gitignore` isolates `/data/`, `/datasets/`, `/study_run/`, `/artifacts/`, `/manuscript/`, and `/revision_r1/`. Institutional aggregate manifests remain under institutional governance and are **not** distributed in the public repository; public releases distribute only code, sanitized configs/scaling runner (`examples/benchmarks/`), 100% parametric fictional data, the offline UCI public software demonstration, and public/synthetic UCI & scaling reference manifests (`examples/benchmarks/reference_manifests/`). |
| **Statistical memorization / exact-copying / membership inference** | **Empirically audited (not formally eliminated)** | `privacy.rs` canonicalizes numeric tokens (`"54.0" == "54"`), uses the true Gower (1971) comparable-feature denominator, reports real-vs-real QI collision baselines, exact-row match, size-matched DCR (20 subsamples of size `n_ref`), NNDR, and distance-based MIA AUC-ROC. Formal $(\varepsilon, \delta)$-differential privacy is **not** implemented in `v0.2.0`. |
| **OS swap / pagefile / hibernation leakage of in-memory tables** | **Out-of-scope (host control)** | Operators handling regulated clinical data must disable unencrypted swap (`swapoff -a`) or use full-disk encrypted swap/RAM-only containers. |
| **Core dump generation on crash / OOM** | **Out-of-scope (host control)** | Operators should invoke `janus-cli` under `ulimit -c 0` (`RLIMIT_CORE=0`) to prevent patient rows in process memory from flushing to core dumps. |
| **Live RAM scraping by privileged/compromised host** | **Out-of-scope** | Defending against root/kernel-level adversaries requires trusted execution environments (TEEs) or air-gapped institutional hardware; Rust/Python strings are not zeroized against privileged memory readers. |
| **Stronger black-box / shadow-model / attribute-inference attacks** | **Out-of-scope (residual risk)** | Low distance-based MIA AUC (`~0.53–0.61`) does not exclude trained shadow-model MIA (e.g., Stadler et al. Groundhog attacks) or targeted attribute inference on rare categories (e.g., rare stent brands or complications). |
| **Metadata / codebook disclosure** | **Governance requirement** | Raw `codebook.csv` files containing rare single-patient proportions (`1/N`) should **not** be published openly without institutional review and rare-category suppression/bucketing. |

---

## 3. Recommended Hardened Execution Checklist (Institutional Hosts)

```bash
# Disable core dumps before running on regulated patient tables
ulimit -c 0
# Cap BLAS/OpenMP threads for deterministic single-process execution
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Run strictly in memory with patient-grouped splitting and small-cell suppression
janus-cli benchmark-suite \
  --config benchmark_config.yaml \
  --input cohort_with_patient_id.csv \
  --rules coherence_rules.yaml \
  --patient-id-column patient_id \
  --output aggregate_outputs/
```

---

## 4. Residual Limitations

1. Python subprocess memory (NumPy, Pandas, SciPy, scikit-learn, PyTorch tensors) cannot guarantee immediate physical RAM zeroization after process exit without OS-level memory scrubbing.
2. While removal of pairwise denominator matrices and complementary suppression on marginal, `per_rule`, `soft_diagnostics`, `derivation_audit`, `pooled_derivation_totals`, and `utility_ref_pos`/`utility_ref_neg` counts close direct and within-table `<5` disclosures, cross-field inference across jointly released analytical statistics (for example, combining full-precision tie-aware utility AUC denominators with split labeled rates, or cross-level synthetic derivation totals) remains possible. Institutional manifests are therefore restricted under institutional governance rather than released publicly.
3. Frozen `v0.1.0` tag resolves to commit `7015eeb` (Zenodo `10.5281/zenodo.24302836`); `master` tip is `257233f`. Raw institutional patient data are never committed or distributed.
