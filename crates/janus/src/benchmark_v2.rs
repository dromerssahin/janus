//! Repeated outer in-memory benchmark suite (`v0.2.0`) combining core-variable continuous and
//! categorical fidelity metrics, Benjamini-Hochberg FDR, multivariable L2 logistic regression
//! and discrete lookup TSTR/TRTR utility, tie-aware forensic discriminators (with-indicator and
//! observed-only, calibrated against a real-vs-real null), row-level coherence with honest
//! post-derivation accounting and post-derived downstream evaluation, canonicalized empirical
//! privacy/MIA (Gower 1971 comparable denominator), Nadeau-Bengio (2003) resampling-corrected
//! uncertainty and paired contrasts, and hardened small-cell suppression.

use crate::{
    candidate::{
        in_memory_split_rows_with_groups, token_is_missing, CohortGenerator, Row, SplitGroupAudit,
        UtilityBrierConfig,
    },
    forensic_workflow::{orchestrate_forensic_suite_with_options, ForensicCohort},
    metrics::{
        benjamini_hochberg_fdr, build_mmd_feature_matrices, categorical_tvd_and_jsd,
        compute_correlation_matrix_error, compute_extended_utility,
        compute_multivariable_lr_utility, infer_numeric_and_categorical_cols, rbf_mmd_squared,
        standardized_wasserstein_1d, summarize_ci95_resampled, summarize_paired_contrast,
        PairedContrastSummary, SummaryCi95, SuppressedCounts,
    },
    privacy::{audit_empirical_privacy, PrivacyAuditConfig, PrivacyAuditReport},
    row_coherence::{
        apply_deterministic_derivations_with_audit, audit_row_coherence, DerivationAuditSummary,
        RowCoherenceReport, RowCoherenceSpec,
    },
    software_identity, yaml_fingerprint, Error,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

fn default_schema_version() -> String {
    "2".into()
}

fn default_train_prop() -> f64 {
    0.70
}

fn default_sample_count() -> usize {
    100
}

fn default_min_suppression() -> usize {
    5
}

/// Configuration for a repeated in-memory multi-metric benchmark run (`v0.2.0`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkSuiteConfig {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    pub protocol_id: String,
    pub contract_id: String,
    pub candidate_names: Vec<String>,
    pub outer_split_seeds: Vec<u64>,
    #[serde(default = "default_train_prop")]
    pub train_proportion: f64,
    #[serde(default = "default_sample_count")]
    pub sample_count_per_draw: usize,
    pub inner_sample_seeds: Vec<u64>,
    #[serde(default = "default_min_suppression")]
    pub min_count_suppression: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variable_order: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utility_brier: Option<UtilityBrierConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub privacy_config: Option<PrivacyAuditConfig>,
    #[serde(default)]
    pub include_legacy_tvd: bool,
}

impl BenchmarkSuiteConfig {
    /// Validate basic configuration invariants before running benchmark evaluations.
    pub fn validate(&self) -> Result<(), Error> {
        if self.protocol_id.trim().is_empty() || self.contract_id.trim().is_empty() {
            return Err(Error::Input(
                "benchmark config requires non-empty protocol_id and contract_id".into(),
            ));
        }
        if self.candidate_names.is_empty() {
            return Err(Error::Input(
                "benchmark config requires at least one candidate".into(),
            ));
        }
        if self.outer_split_seeds.is_empty() || self.inner_sample_seeds.is_empty() {
            return Err(Error::Input(
                "benchmark config requires non-empty outer_split_seeds and inner_sample_seeds"
                    .into(),
            ));
        }
        if !(0.1..=0.9).contains(&self.train_proportion) {
            return Err(Error::Input(
                "train_proportion must be between 0.1 and 0.9".into(),
            ));
        }
        if self.sample_count_per_draw == 0 {
            return Err(Error::Input(
                "sample_count_per_draw must be > 0".into(),
            ));
        }
        if let Some(u) = &self.utility_brier {
            u.validate()?;
        }
        Ok(())
    }
}

/// Metrics recorded for a single `(candidate, outer_split_seed, sample_seed)` evaluation draw.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkDrawRecord {
    pub candidate_name: String,
    pub outer_split_seed: u64,
    pub sample_seed: u64,
    pub train_rows: usize,
    pub ref_rows: usize,
    pub synth_rows: usize,
    // Primary core-variable fidelity metrics (derived/duplicate columns excluded when configured).
    pub wasserstein_mean_std: Option<f64>,
    pub wasserstein_median_std: Option<f64>,
    pub wasserstein_n_cols: usize,
    pub wasserstein_n_expected_cols: usize,
    pub n_collapsed_all_na_numeric: usize,
    pub rbf_mmd2: Option<f64>,
    pub pearson_corr_mae: Option<f64>,
    pub pearson_corr_frobenius: Option<f64>,
    pub spearman_corr_mae: Option<f64>,
    pub spearman_corr_frobenius: Option<f64>,
    pub ks_mean_d: Option<f64>,
    pub ks_median_d: Option<f64>,
    pub ks_p90_d: Option<f64>,
    pub ks_n_fdr_sig: usize,
    pub categorical_tvd_mean: Option<f64>,
    pub categorical_jsd_mean: Option<f64>,
    pub cramer_v_mean: Option<f64>,
    pub cat_n_fdr_sig: usize,
    pub total_tests_fdr: usize,
    pub n_expected_fdr_tests: usize,
    pub total_fdr_sig: usize,
    // Tie-aware core forensic discriminators (with indicators & observed-only).
    pub forensic_combined_auc_roc: Option<f64>,
    pub forensic_lr_auc_roc: Option<f64>,
    pub forensic_rf_auc_roc: Option<f64>,
    pub forensic_obs_only_lr_auc_roc: Option<f64>,
    pub forensic_obs_only_rf_auc_roc: Option<f64>,
    pub legacy_raw_token_marginal_tvd: Option<f64>,
    // Primary downstream utility: multivariable L2-regularized logistic regression.
    pub utility_lr_real_brier: Option<f64>,
    pub utility_lr_synth_brier: Option<f64>,
    pub utility_lr_real_log_loss: Option<f64>,
    pub utility_lr_synth_log_loss: Option<f64>,
    pub utility_lr_real_auc: Option<f64>,
    pub utility_lr_synth_auc: Option<f64>,
    pub utility_ref_pos: Option<usize>,
    pub utility_ref_neg: Option<usize>,
    // Secondary sensitivity utility: discrete Laplace-smoothed lookup table.
    pub utility_lookup_real_brier: Option<f64>,
    pub utility_lookup_synth_brier: Option<f64>,
    pub utility_lookup_real_log_loss: Option<f64>,
    pub utility_lookup_synth_log_loss: Option<f64>,
    pub utility_lookup_real_auc: Option<f64>,
    pub utility_lookup_synth_auc: Option<f64>,
    pub utility_real_labeled_rate: Option<f64>,
    pub utility_synth_labeled_rate: Option<f64>,
    // Coherence auditing, derivation accounting, and full-schema raw vs post-derived comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence_raw: Option<RowCoherenceReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence_post_derived: Option<RowCoherenceReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation_audit: Option<DerivationAuditSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_raw_w1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_raw_mmd2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_raw_spearman_mae: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_raw_lr_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_raw_rf_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_post_derived_w1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_post_derived_mmd2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_post_derived_spearman_mae: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_post_derived_lr_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_post_derived_rf_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_derived_lr_utility_brier: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_derived_lr_utility_log_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_derived_lr_utility_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub privacy: Option<PrivacyAuditReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_derived_full_exact_match_train: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator_metadata: Option<serde_json::Value>,
}

/// Per-rule status counts across benchmark draws for a candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct RuleStatusCounts {
    pub evaluated: usize,
    pub suppressed: usize,
    pub unevaluable: usize,
}

/// Summary of a soft plausibility diagnostic across non-suppressed benchmark draws.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SoftDiagnosticSummary {
    pub rule_id: String,
    pub evaluated_draws: usize,
    pub suppressed_draws: usize,
    pub unevaluable_draws: usize,
    pub violation_rate: Option<SummaryCi95>,
}

/// Real-vs-real null discriminator (1:1 size-matched subsamples), QI collision, and TRTR baselines.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RealVsRealNullSummary {
    pub n_splits: usize,
    pub n_balance_replicates: usize,
    pub lr_auc: Option<SummaryCi95>,
    pub rf_auc: Option<SummaryCi95>,
    pub obs_only_lr_auc: Option<SummaryCi95>,
    pub obs_only_rf_auc: Option<SummaryCi95>,
    pub null_lr_aucs_by_seed: BTreeMap<u64, f64>,
    pub null_rf_aucs_by_seed: BTreeMap<u64, f64>,
    pub qi_collision_real_ref_in_train: Option<SummaryCi95>,
    pub utility_real_labeled_rate: Option<SummaryCi95>,
    pub utility_lr_real_brier: Option<SummaryCi95>,
    pub utility_lr_real_log_loss: Option<SummaryCi95>,
    pub utility_lr_real_auc: Option<SummaryCi95>,
    pub utility_lookup_real_brier: Option<SummaryCi95>,
    pub utility_lookup_real_log_loss: Option<SummaryCi95>,
    pub utility_lookup_real_auc: Option<SummaryCi95>,
}

/// Paired repeated-split Nadeau-Bengio contrasts for one candidate against key baselines.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidatePairedContrasts {
    pub candidate_name: String,
    pub vs_trtr_lr_brier: Option<PairedContrastSummary>,
    pub vs_trtr_lr_log_loss: Option<PairedContrastSummary>,
    pub vs_trtr_lr_auc: Option<PairedContrastSummary>,
    pub vs_bootstrap_w1: Option<PairedContrastSummary>,
    pub vs_bootstrap_mmd2: Option<PairedContrastSummary>,
    pub vs_bootstrap_spearman_mae: Option<PairedContrastSummary>,
    pub vs_bootstrap_rf_auc: Option<PairedContrastSummary>,
    pub vs_bootstrap_dcr_size_matched: Option<PairedContrastSummary>,
    pub vs_bootstrap_mia_auc: Option<PairedContrastSummary>,
    pub vs_marginal_spearman_mae: Option<PairedContrastSummary>,
    pub vs_marginal_rf_auc: Option<PairedContrastSummary>,
    pub vs_null_lr_auc: Option<PairedContrastSummary>,
    pub vs_null_rf_auc: Option<PairedContrastSummary>,
    pub vs_interaction_dag_raw_proc: Option<PairedContrastSummary>,
    pub vs_interaction_dag_post_hard: Option<PairedContrastSummary>,
    pub vs_interaction_dag_rf_auc: Option<PairedContrastSummary>,
    pub vs_interaction_dag_obs_rf_auc: Option<PairedContrastSummary>,
    pub vs_interaction_dag_lr_auc: Option<PairedContrastSummary>,
}

/// Aggregated metric summary (Nadeau-Bengio corrected 95% CIs + median/IQR) for one candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateBenchmarkSummary {
    pub candidate_name: String,
    pub n_draws: usize,
    pub wasserstein_mean_std: Option<SummaryCi95>,
    pub wasserstein_median_std: Option<SummaryCi95>,
    pub wasserstein_n_cols: Option<SummaryCi95>,
    pub total_collapsed_all_na_numeric: usize,
    pub rbf_mmd2: Option<SummaryCi95>,
    pub pearson_corr_mae: Option<SummaryCi95>,
    pub spearman_corr_mae: Option<SummaryCi95>,
    pub ks_mean_d: Option<SummaryCi95>,
    pub categorical_tvd_mean: Option<SummaryCi95>,
    pub categorical_jsd_mean: Option<SummaryCi95>,
    pub total_tests_fdr: Option<SummaryCi95>,
    pub total_fdr_sig: Option<SummaryCi95>,
    pub forensic_combined_auc_roc: Option<SummaryCi95>,
    pub forensic_lr_auc_roc: Option<SummaryCi95>,
    pub forensic_rf_auc_roc: Option<SummaryCi95>,
    pub forensic_obs_only_lr_auc_roc: Option<SummaryCi95>,
    pub forensic_obs_only_rf_auc_roc: Option<SummaryCi95>,
    pub utility_lr_real_brier: Option<SummaryCi95>,
    pub utility_lr_synth_brier: Option<SummaryCi95>,
    pub utility_lr_real_log_loss: Option<SummaryCi95>,
    pub utility_lr_synth_log_loss: Option<SummaryCi95>,
    pub utility_lr_real_auc: Option<SummaryCi95>,
    pub utility_lr_synth_auc: Option<SummaryCi95>,
    pub utility_lookup_synth_brier: Option<SummaryCi95>,
    pub utility_lookup_synth_log_loss: Option<SummaryCi95>,
    pub utility_lookup_synth_auc: Option<SummaryCi95>,
    pub utility_synth_labeled_rate: Option<SummaryCi95>,
    pub raw_hard_violation_rate: Option<SummaryCi95>,
    pub raw_algebraic_violation_rate: Option<SummaryCi95>,
    pub raw_procedural_violation_rate: Option<SummaryCi95>,
    pub post_derived_hard_violation_rate: Option<SummaryCi95>,
    pub post_derived_algebraic_violation_rate: Option<SummaryCi95>,
    pub derivation_newly_missing_rate: Option<SummaryCi95>,
    pub full_raw_w1: Option<SummaryCi95>,
    pub full_post_derived_w1: Option<SummaryCi95>,
    pub full_raw_mmd2: Option<SummaryCi95>,
    pub full_post_derived_mmd2: Option<SummaryCi95>,
    pub full_raw_spearman_mae: Option<SummaryCi95>,
    pub full_post_derived_spearman_mae: Option<SummaryCi95>,
    pub full_raw_rf_auc: Option<SummaryCi95>,
    pub full_post_derived_rf_auc: Option<SummaryCi95>,
    pub exact_match_core_train: Option<SummaryCi95>,
    pub qi_collision_train: Option<SummaryCi95>,
    pub dcr_closer_to_train_share: Option<SummaryCi95>,
    pub dcr_closer_to_train_share_size_matched: Option<SummaryCi95>,
    pub nndr_train_mean: Option<SummaryCi95>,
    pub distance_mia_auc_roc: Option<SummaryCi95>,
    pub dcr_closer_to_train_share_size_matched_miss_pen: Option<SummaryCi95>,
    pub distance_mia_auc_roc_miss_pen: Option<SummaryCi95>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooled_derivation_totals: Option<DerivationAuditSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rule_status_counts: BTreeMap<String, RuleStatusCounts>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub soft_diagnostics_summary: Vec<SoftDiagnosticSummary>,
}

/// Complete aggregate-only `v0.2.0` benchmark suite manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkSuiteManifest {
    pub schema_version: String,
    pub protocol_id: String,
    pub contract_id: String,
    pub software_version: String,
    pub rustc_version: String,
    pub operating_system: String,
    pub architecture: String,
    pub dependency_lock_fingerprint: String,
    pub dataset_fingerprint: String,
    pub total_source_rows: usize,
    pub n_variables: usize,
    pub n_core_variables: usize,
    pub n_core_numeric_variables: usize,
    pub n_core_categorical_variables: usize,
    pub n_numeric_variables: usize,
    pub n_categorical_variables: usize,
    pub patient_grouped_split: bool,
    pub clinical_variable_order_configured: bool,
    pub uncertainty_method: String,
    pub test_to_train_ratio: f64,
    pub outer_split_seeds: Vec<u64>,
    pub inner_sample_seeds: Vec<u64>,
    pub split_group_audits: Vec<SplitGroupAudit>,
    pub suppressed_marginal_observed_split0: SuppressedCounts,
    pub real_vs_real_null_summary: RealVsRealNullSummary,
    pub summaries: Vec<CandidateBenchmarkSummary>,
    pub paired_contrasts: Vec<CandidatePairedContrasts>,
    pub draws: Vec<BenchmarkDrawRecord>,
    pub limitations: Vec<String>,
}

fn finite_vals(rows: &[Row], col: &str) -> Vec<f64> {
    rows.iter()
        .filter_map(|r| {
            let raw = r.get(col)?.trim();
            (!token_is_missing(raw))
                .then(|| raw.parse::<f64>().ok())
                .flatten()
                .filter(|v| v.is_finite())
        })
        .collect()
}

fn sample_sd(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
    var.sqrt()
}

fn sorted_quantile(vals: &[f64], q: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut s: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(f64::total_cmp);
    let idx = ((s.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(s[idx])
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64)
}

/// True uncanonicalized raw-token marginal TVD across all columns (including duplicate/derived
/// columns and formatting variants such as `"54.0"` vs `"54"`). Blank/`"NA"` collapse only to
/// `"MISSING:NA"`.
fn raw_token_marginal_tvd(synth: &[Row], reference: &[Row], cols: &[String]) -> Option<f64> {
    if synth.is_empty() || reference.is_empty() {
        return None;
    }
    let norm_raw = |raw: &str| -> String {
        let t = raw.trim();
        if token_is_missing(t) {
            "MISSING:NA".to_string()
        } else {
            format!("RAW:{t}")
        }
    };
    let nr = reference.len() as f64;
    let ns = synth.len() as f64;
    let mut tvds = Vec::with_capacity(cols.len());
    for col in cols {
        let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for r in reference {
            counts
                .entry(norm_raw(r.get(col).unwrap_or("")))
                .or_default()
                .0 += 1;
        }
        for s in synth {
            counts
                .entry(norm_raw(s.get(col).unwrap_or("")))
                .or_default()
                .1 += 1;
        }
        let l1: f64 = counts
            .values()
            .map(|&(cr, cs)| (cr as f64 / nr - cs as f64 / ns).abs())
            .sum();
        tvds.push(0.5 * l1);
    }
    mean_opt(&tvds)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn subsample_rows_deterministic(rows: &[Row], target_n: usize, seed: u64) -> Vec<Row> {
    if rows.len() <= target_n {
        return rows.to_vec();
    }
    let mut idx: Vec<usize> = (0..rows.len()).collect();
    let mut st = seed;
    for i in (1..idx.len()).rev() {
        let j = (splitmix64_next(&mut st) as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx.truncate(target_n);
    idx.into_iter().map(|i| rows[i].clone()).collect()
}

fn suppress_marginal_complementary(
    raw: &BTreeMap<String, usize>,
    total_rows: usize,
    min_count: usize,
) -> SuppressedCounts {
    let mut suppressed_count = 0usize;
    let mut counts = BTreeMap::new();
    for (k, &v) in raw {
        let small = min_count > 1 && ((v > 0 && v < min_count) || (total_rows > v && total_rows - v < min_count));
        if small {
            suppressed_count += 1;
            counts.insert(k.clone(), None);
        } else {
            counts.insert(k.clone(), Some(v));
        }
    }
    SuppressedCounts {
        min_count_suppression: min_count,
        suppressed_count,
        counts,
    }
}

fn summarize_candidate(
    name: &str,
    records: &[&BenchmarkDrawRecord],
    ratio: f64,
    pooled_derivation_totals: Option<DerivationAuditSummary>,
    unsuppressed_nmiss_rates: Option<&[f64]>,
) -> CandidateBenchmarkSummary {
    let f = |sel: fn(&BenchmarkDrawRecord) -> Option<f64>| -> Option<SummaryCi95> {
        let v: Vec<f64> = records.iter().filter_map(|r| sel(r)).collect();
        summarize_ci95_resampled(&v, ratio)
    };
    let mut rule_status_counts: BTreeMap<String, RuleStatusCounts> = BTreeMap::new();
    let mut soft_map: BTreeMap<String, (usize, usize, usize, Vec<f64>)> = BTreeMap::new();
    for rec in records {
        if let Some(cr) = &rec.coherence_raw {
            for r in &cr.per_rule {
                let entry = rule_status_counts.entry(r.rule_id.clone()).or_default();
                match r.status.as_str() {
                    "evaluated" => entry.evaluated += 1,
                    "suppressed_small_cell" => entry.suppressed += 1,
                    _ => entry.unevaluable += 1,
                }
            }
            for s in &cr.soft_diagnostics {
                let entry = soft_map.entry(s.rule_id.clone()).or_default();
                match s.status.as_str() {
                    "evaluated" => {
                        entry.0 += 1;
                        if let Some(vr) = s.violation_rate {
                            entry.3.push(vr);
                        }
                    }
                    "suppressed_small_cell" => entry.1 += 1,
                    _ => entry.2 += 1,
                }
            }
        }
    }
    let soft_diagnostics_summary: Vec<SoftDiagnosticSummary> = soft_map
        .into_iter()
        .map(|(rule_id, (ev, sup, un, vals))| SoftDiagnosticSummary {
            rule_id,
            evaluated_draws: ev,
            suppressed_draws: sup,
            unevaluable_draws: un,
            violation_rate: summarize_ci95_resampled(&vals, ratio),
        })
        .collect();
    CandidateBenchmarkSummary {
        candidate_name: name.to_string(),
        n_draws: records.len(),
        wasserstein_mean_std: f(|r| r.wasserstein_mean_std),
        wasserstein_median_std: f(|r| r.wasserstein_median_std),
        wasserstein_n_cols: f(|r| Some(r.wasserstein_n_cols as f64)),
        total_collapsed_all_na_numeric: records
            .iter()
            .map(|r| r.n_collapsed_all_na_numeric)
            .sum(),
        rbf_mmd2: f(|r| r.rbf_mmd2),
        pearson_corr_mae: f(|r| r.pearson_corr_mae),
        spearman_corr_mae: f(|r| r.spearman_corr_mae),
        ks_mean_d: f(|r| r.ks_mean_d),
        categorical_tvd_mean: f(|r| r.categorical_tvd_mean),
        categorical_jsd_mean: f(|r| r.categorical_jsd_mean),
        total_tests_fdr: f(|r| Some(r.total_tests_fdr as f64)),
        total_fdr_sig: f(|r| Some(r.total_fdr_sig as f64)),
        forensic_combined_auc_roc: f(|r| r.forensic_combined_auc_roc),
        forensic_lr_auc_roc: f(|r| r.forensic_lr_auc_roc),
        forensic_rf_auc_roc: f(|r| r.forensic_rf_auc_roc),
        forensic_obs_only_lr_auc_roc: f(|r| r.forensic_obs_only_lr_auc_roc),
        forensic_obs_only_rf_auc_roc: f(|r| r.forensic_obs_only_rf_auc_roc),
        utility_lr_real_brier: f(|r| r.utility_lr_real_brier),
        utility_lr_synth_brier: f(|r| r.utility_lr_synth_brier),
        utility_lr_real_log_loss: f(|r| r.utility_lr_real_log_loss),
        utility_lr_synth_log_loss: f(|r| r.utility_lr_synth_log_loss),
        utility_lr_real_auc: f(|r| r.utility_lr_real_auc),
        utility_lr_synth_auc: f(|r| r.utility_lr_synth_auc),
        utility_lookup_synth_brier: f(|r| r.utility_lookup_synth_brier),
        utility_lookup_synth_log_loss: f(|r| r.utility_lookup_synth_log_loss),
        utility_lookup_synth_auc: f(|r| r.utility_lookup_synth_auc),
        utility_synth_labeled_rate: f(|r| r.utility_synth_labeled_rate),
        raw_hard_violation_rate: f(|r| r.coherence_raw.as_ref().map(|c| c.row_hard_violation_rate)),
        raw_algebraic_violation_rate: f(|r| {
            r.coherence_raw
                .as_ref()
                .map(|c| c.row_algebraic_violation_rate)
        }),
        raw_procedural_violation_rate: f(|r| {
            r.coherence_raw
                .as_ref()
                .map(|c| c.row_procedural_violation_rate)
        }),
        post_derived_hard_violation_rate: f(|r| {
            r.coherence_post_derived
                .as_ref()
                .map(|c| c.row_hard_violation_rate)
        }),
        post_derived_algebraic_violation_rate: f(|r| {
            r.coherence_post_derived
                .as_ref()
                .map(|c| c.row_algebraic_violation_rate)
        }),
        derivation_newly_missing_rate: pooled_derivation_totals
            .as_ref()
            .and_then(|p| p.newly_missing_rate_among_observed)
            .and(unsuppressed_nmiss_rates)
            .and_then(|rs| summarize_ci95_resampled(rs, ratio)),
        full_raw_w1: f(|r| r.full_raw_w1),
        full_post_derived_w1: f(|r| r.full_post_derived_w1),
        full_raw_mmd2: f(|r| r.full_raw_mmd2),
        full_post_derived_mmd2: f(|r| r.full_post_derived_mmd2),
        full_raw_spearman_mae: f(|r| r.full_raw_spearman_mae),
        full_post_derived_spearman_mae: f(|r| r.full_post_derived_spearman_mae),
        full_raw_rf_auc: f(|r| r.full_raw_rf_auc),
        full_post_derived_rf_auc: f(|r| r.full_post_derived_rf_auc),
        exact_match_core_train: f(|r| r.privacy.as_ref().map(|p| p.exact_match_rate_core_train)),
        qi_collision_train: f(|r| r.privacy.as_ref().and_then(|p| p.qi_collision_rate_train)),
        dcr_closer_to_train_share: f(|r| r.privacy.as_ref().map(|p| p.dcr_closer_to_train_share)),
        dcr_closer_to_train_share_size_matched: f(|r| {
            r.privacy
                .as_ref()
                .map(|p| p.dcr_closer_to_train_share_size_matched)
        }),
        nndr_train_mean: f(|r| r.privacy.as_ref().map(|p| p.nndr_train_mean)),
        distance_mia_auc_roc: f(|r| r.privacy.as_ref().and_then(|p| p.distance_mia_auc_roc)),
        dcr_closer_to_train_share_size_matched_miss_pen: f(|r| {
            r.privacy
                .as_ref()
                .map(|p| p.dcr_closer_to_train_share_size_matched_miss_pen)
        }),
        distance_mia_auc_roc_miss_pen: f(|r| {
            r.privacy
                .as_ref()
                .and_then(|p| p.distance_mia_auc_roc_miss_pen)
        }),
        pooled_derivation_totals,
        rule_status_counts,
        soft_diagnostics_summary,
    }
}

fn paired_series(
    draws: &[BenchmarkDrawRecord],
    cand_a: &str,
    cand_b: &str,
    sel_a: fn(&BenchmarkDrawRecord) -> Option<f64>,
    sel_b: fn(&BenchmarkDrawRecord) -> Option<f64>,
    ratio: f64,
) -> Option<PairedContrastSummary> {
    let mut map_b: BTreeMap<(u64, u64), f64> = BTreeMap::new();
    for r in draws.iter().filter(|r| r.candidate_name == cand_b) {
        if let Some(v) = sel_b(r) {
            map_b.insert((r.outer_split_seed, r.sample_seed), v);
        }
    }
    let mut va = Vec::new();
    let mut vb = Vec::new();
    for r in draws.iter().filter(|r| r.candidate_name == cand_a) {
        if let (Some(a), Some(&b)) = (sel_a(r), map_b.get(&(r.outer_split_seed, r.sample_seed))) {
            va.push(a);
            vb.push(b);
        }
    }
    summarize_paired_contrast(&va, &vb, ratio)
}

struct FullSchemaMetrics {
    w1: Option<f64>,
    mmd2: Option<f64>,
    spearman_mae: Option<f64>,
    lr_auc: Option<f64>,
    rf_auc: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn compute_full_schema_metrics(
    train_rows: &[Row],
    ref_rows: &[Row],
    eval_rows: &[Row],
    all_vars: &[String],
    all_num_cols: &[String],
    all_train_sds: &BTreeMap<String, f64>,
    force_cat: &BTreeSet<String>,
    forensic_seeds: &[u64],
    label: &str,
) -> Result<FullSchemaMetrics, Error> {
    let mut w_vals = Vec::new();
    for col in all_num_cols {
        let rv = finite_vals(ref_rows, col);
        let sv = finite_vals(eval_rows, col);
        if !rv.is_empty() && !sv.is_empty() {
            w_vals.push(standardized_wasserstein_1d(&rv, &sv, all_train_sds[col])?);
        }
    }
    let (mmd_r, mmd_s) = build_mmd_feature_matrices(train_rows, ref_rows, eval_rows, all_num_cols);
    let mmd2 = (mmd_r.len() >= 2 && mmd_s.len() >= 2 && !all_num_cols.is_empty())
        .then(|| rbf_mmd_squared(&mmd_r, &mmd_s).ok())
        .flatten();
    let corr = compute_correlation_matrix_error(ref_rows, eval_rows, all_num_cols);
    let tr_c = ForensicCohort::from_candidate_rows_subset("tr-full", train_rows, Some(all_vars), force_cat)?;
    let rf_c = ForensicCohort::from_candidate_rows_subset("rf-full", ref_rows, Some(all_vars), force_cat)?;
    let ev_c = ForensicCohort::from_candidate_rows_subset(label, eval_rows, Some(all_vars), force_cat)?;
    let fm = orchestrate_forensic_suite_with_options(
        &tr_c,
        &ev_c,
        &rf_c,
        forensic_seeds,
        true,
        Some(force_cat),
    )?;
    Ok(FullSchemaMetrics {
        w1: mean_opt(&w_vals),
        mmd2,
        spearman_mae: corr.spearman_mae,
        lr_auc: fm.aggregate_metrics.logistic_regression.as_ref().map(|m| m.mean_auc_roc),
        rf_auc: fm.aggregate_metrics.random_forest.as_ref().map(|m| m.mean_auc_roc),
    })
}

/// Execute a repeated in-memory multi-metric benchmark across all supplied candidate generators.
pub fn run_benchmark_suite(
    all_rows: &[Row],
    candidates: &[&dyn CohortGenerator],
    config: &BenchmarkSuiteConfig,
    coherence_spec: Option<&RowCoherenceSpec>,
    patient_id_col: Option<&str>,
) -> Result<BenchmarkSuiteManifest, Error> {
    config.validate()?;
    if all_rows.len() < 10 {
        return Err(Error::Input("benchmark suite requires at least 10 rows".into()));
    }
    if candidates.len() != config.candidate_names.len() {
        return Err(Error::Input(
            "generator count does not match benchmark config candidate_names".into(),
        ));
    }
    if let Some(spec) = coherence_spec {
        if spec.contract_id != config.contract_id {
            return Err(Error::Input(format!(
                "coherence spec contract_id '{}' does not match benchmark contract_id '{}'",
                spec.contract_id, config.contract_id
            )));
        }
    }

    let (sample_train, sample_ref, _, _) = in_memory_split_rows_with_groups(
        all_rows,
        config.train_proportion,
        config.outer_split_seeds[0],
        patient_id_col,
    )?;
    let all_no_id_rows: Vec<Row> = all_rows
        .iter()
        .map(|r| match patient_id_col {
            Some(pid) => {
                let mut f = r.fields.clone();
                f.remove(pid);
                Row { fields: f }
            }
            None => r.clone(),
        })
        .collect();
    if let Some(spec) = coherence_spec {
        spec.validate_schema(&all_no_id_rows)?;
    }

    let variables: Vec<String> = sample_train[0].fields.keys().cloned().collect();
    let opt_var_order: Option<&[String]> = (!config.variable_order.is_empty())
        .then_some(config.variable_order.as_slice());
    if let Some(ord) = opt_var_order {
        let exp: HashSet<&str> = variables.iter().map(String::as_str).collect();
        let got: HashSet<&str> = ord.iter().map(String::as_str).collect();
        if ord.len() != variables.len() || exp != got {
            return Err(Error::Input(
                "benchmark config variable_order must be an exact permutation of dataset columns (excluding patient_id_column)".into(),
            ));
        }
    }

    let excluded_derived: HashSet<&str> = config
        .privacy_config
        .as_ref()
        .map(|p| p.exclude_derived_columns.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let core_variables: Vec<String> = variables
        .iter()
        .filter(|c| !excluded_derived.contains(c.as_str()))
        .cloned()
        .collect();
    let (all_numeric_cols, all_categorical_cols) =
        infer_numeric_and_categorical_cols(&all_no_id_rows, &variables);
    let (core_numeric_cols, core_categorical_cols) =
        infer_numeric_and_categorical_cols(&all_no_id_rows, &core_variables);
    let force_cat_all: BTreeSet<String> = all_categorical_cols.iter().cloned().collect();
    let force_cat_core: BTreeSet<String> = core_categorical_cols.iter().cloned().collect();

    let mut raw_marg_obs = BTreeMap::new();
    for v in &variables {
        let obs = sample_ref
            .iter()
            .filter(|r| !token_is_missing(r.get(v).unwrap_or("")))
            .count();
        raw_marg_obs.insert(v.clone(), obs);
    }

    let test_to_train_ratio = (1.0 - config.train_proportion) / config.train_proportion;
    let forensic_seeds = [11_u64, 22, 33, 44, 55];
    let mut draws_out = Vec::new();
    let mut split_group_audits = Vec::new();

    // Real-vs-real null discriminator (1:1 size-matched) & TRTR baselines across outer splits.
    let n_balance_replicates = 5usize;
    let mut null_lr_aucs = Vec::new();
    let mut null_rf_aucs = Vec::new();
    let mut null_obs_lr_aucs = Vec::new();
    let mut null_obs_rf_aucs = Vec::new();
    let mut null_lr_aucs_by_seed: BTreeMap<u64, f64> = BTreeMap::new();
    let mut null_rf_aucs_by_seed: BTreeMap<u64, f64> = BTreeMap::new();
    let mut null_qi_collisions = Vec::new();
    let mut null_real_labeled_rates = Vec::new();
    let mut null_lr_brier = Vec::new();
    let mut null_lr_ll = Vec::new();
    let mut null_lr_auc = Vec::new();
    let mut null_lk_brier = Vec::new();
    let mut null_lk_ll = Vec::new();
    let mut null_lk_auc = Vec::new();
    // Unsuppressed pooled derivation counters accumulated before per-draw suppression.
    #[derive(Default)]
    struct PooledDerivAcc {
        total_synth: usize,
        obs_before: usize,
        corrected: usize,
        newly_missing: usize,
        unchanged: usize,
        remained_missing: usize,
        per_draw_nmiss_rates: Vec<f64>,
        per_rule: BTreeMap<String, (String, usize, usize, usize, usize)>,
    }
    let mut pooled_deriv_map: BTreeMap<String, PooledDerivAcc> = BTreeMap::new();

    for &outer_seed in &config.outer_split_seeds {
        let (train_rows, ref_rows, train_groups, audit) = in_memory_split_rows_with_groups(
            all_rows,
            config.train_proportion,
            outer_seed,
            patient_id_col,
        )?;
        split_group_audits.push(audit);

        let ref_core = ForensicCohort::from_candidate_rows_subset(
            "ref-core",
            &ref_rows,
            Some(&core_variables),
            &force_cat_core,
        )?;

        // Balanced 1:1 real-vs-real null discriminator (average over deterministic subsamples
        // of size `ref_rows.len()` from `train_rows`, eliminating 70/30 imbalance bias).
        let mut rep_lr = Vec::with_capacity(n_balance_replicates);
        let mut rep_rf = Vec::with_capacity(n_balance_replicates);
        let mut rep_obs_lr = Vec::with_capacity(n_balance_replicates);
        let mut rep_obs_rf = Vec::with_capacity(n_balance_replicates);
        for rep in 0..n_balance_replicates {
            let sub_seed = outer_seed ^ ((rep as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let tr_sub_rows = subsample_rows_deterministic(&train_rows, ref_rows.len(), sub_seed);
            let tr_sub_core = ForensicCohort::from_candidate_rows_subset(
                format!("train-null-o{outer_seed}-r{rep}"),
                &tr_sub_rows,
                Some(&core_variables),
                &force_cat_core,
            )?;
            let null_fm = orchestrate_forensic_suite_with_options(
                &tr_sub_core,
                &tr_sub_core,
                &ref_core,
                &forensic_seeds,
                true,
                Some(&force_cat_core),
            )?;
            if let Some(m) = &null_fm.aggregate_metrics.logistic_regression {
                rep_lr.push(m.mean_auc_roc);
            }
            if let Some(m) = &null_fm.aggregate_metrics.random_forest {
                rep_rf.push(m.mean_auc_roc);
            }
            let null_fm_obs = orchestrate_forensic_suite_with_options(
                &tr_sub_core,
                &tr_sub_core,
                &ref_core,
                &forensic_seeds,
                false,
                Some(&force_cat_core),
            )?;
            if let Some(m) = &null_fm_obs.aggregate_metrics.logistic_regression {
                rep_obs_lr.push(m.mean_auc_roc);
            }
            if let Some(m) = &null_fm_obs.aggregate_metrics.random_forest {
                rep_obs_rf.push(m.mean_auc_roc);
            }
        }
        if let Some(v) = mean_opt(&rep_lr) {
            null_lr_aucs.push(v);
            null_lr_aucs_by_seed.insert(outer_seed, v);
        }
        if let Some(v) = mean_opt(&rep_rf) {
            null_rf_aucs.push(v);
            null_rf_aucs_by_seed.insert(outer_seed, v);
        }
        if let Some(v) = mean_opt(&rep_obs_lr) {
            null_obs_lr_aucs.push(v);
        }
        if let Some(v) = mean_opt(&rep_obs_rf) {
            null_obs_rf_aucs.push(v);
        }

        if let Some(pcfg) = &config.privacy_config {
            if let Ok(pr) = audit_empirical_privacy(&train_rows, &ref_rows, &ref_rows, &variables, pcfg) {
                if let Some(q) = pr.qi_collision_rate_real_ref_in_train {
                    null_qi_collisions.push(q);
                }
            }
        }
        if let Some(task) = &config.utility_brier {
            let ulr = compute_multivariable_lr_utility(&train_rows, &train_rows, &ref_rows, task);
            let denom = (ulr.ref_labeled + ulr.ref_unlabeled).max(1) as f64;
            null_real_labeled_rates.push(ulr.ref_labeled as f64 / denom);
            if let Some(v) = ulr.real_brier { null_lr_brier.push(v); }
            if let Some(v) = ulr.real_log_loss { null_lr_ll.push(v); }
            if let Some(v) = ulr.real_auc { null_lr_auc.push(v); }
            let ulk = compute_extended_utility(&train_rows, &train_rows, &ref_rows, task);
            if let Some(v) = ulk.real_brier { null_lk_brier.push(v); }
            if let Some(v) = ulk.real_log_loss { null_lk_ll.push(v); }
            if let Some(v) = ulk.real_auc { null_lk_auc.push(v); }
        }

        let train_core = ForensicCohort::from_candidate_rows_subset(
            "train-core",
            &train_rows,
            Some(&core_variables),
            &force_cat_core,
        )?;

        let core_train_sds: BTreeMap<String, f64> = core_numeric_cols
            .iter()
            .map(|c| (c.clone(), sample_sd(&finite_vals(&train_rows, c))))
            .collect();
        let all_train_sds: BTreeMap<String, f64> = all_numeric_cols
            .iter()
            .map(|c| (c.clone(), sample_sd(&finite_vals(&train_rows, c))))
            .collect();

        for (cand_name, generator) in config.candidate_names.iter().zip(candidates.iter()) {
            let fitted =
                generator.fit_with_context(&train_rows, train_groups.as_deref(), opt_var_order)?;
            let batch = generator.sample_batch(
                &fitted,
                config.sample_count_per_draw,
                &config.inner_sample_seeds,
            )?;
            for &s_seed in &config.inner_sample_seeds {
                let synth_rows = batch.get(&s_seed).ok_or_else(|| {
                    Error::Input(format!(
                        "candidate '{cand_name}' omitted seed {s_seed} on outer split {outer_seed}"
                    ))
                })?;

                // Core continuous Wasserstein-1 (tracking exact evaluated vs expected columns).
                let mut w_vals = Vec::new();
                let mut n_collapsed_all_na_numeric = 0usize;
                for col in &core_numeric_cols {
                    let rv = finite_vals(&ref_rows, col);
                    let sv = finite_vals(synth_rows, col);
                    if !rv.is_empty() && sv.is_empty() {
                        n_collapsed_all_na_numeric += 1;
                    } else if !rv.is_empty() && !sv.is_empty() {
                        w_vals.push(standardized_wasserstein_1d(&rv, &sv, core_train_sds[col])?);
                    }
                }
                let (mmd_r, mmd_s) = build_mmd_feature_matrices(
                    &train_rows,
                    &ref_rows,
                    synth_rows,
                    &core_numeric_cols,
                );
                let rbf_mmd2 =
                    (mmd_r.len() >= 2 && mmd_s.len() >= 2 && !core_numeric_cols.is_empty())
                        .then(|| rbf_mmd_squared(&mmd_r, &mmd_s).ok())
                        .flatten();
                let corr_err =
                    compute_correlation_matrix_error(&ref_rows, synth_rows, &core_numeric_cols);

                // Core categorical TVD and JSD (canonicalized tokens).
                let mut cat_tvds = Vec::new();
                let mut cat_jsds = Vec::new();
                for col in &core_categorical_cols {
                    let rt: Vec<String> = ref_rows
                        .iter()
                        .map(|r| r.get(col).unwrap_or("").to_string())
                        .collect();
                    let st: Vec<String> = synth_rows
                        .iter()
                        .map(|r| r.get(col).unwrap_or("").to_string())
                        .collect();
                    let (t, j) = categorical_tvd_and_jsd(&rt, &st);
                    cat_tvds.push(t);
                    cat_jsds.push(j);
                }

                // Core forensic discriminators: with indicators AND observed-values-only.
                let synth_core = ForensicCohort::from_candidate_rows_subset(
                    format!("{cand_name}-o{outer_seed}-s{s_seed}"),
                    synth_rows,
                    Some(&core_variables),
                    &force_cat_core,
                )?;
                let fman = orchestrate_forensic_suite_with_options(
                    &train_core,
                    &synth_core,
                    &ref_core,
                    &forensic_seeds,
                    true,
                    Some(&force_cat_core),
                )?;
                let fman_obs = orchestrate_forensic_suite_with_options(
                    &train_core,
                    &synth_core,
                    &ref_core,
                    &forensic_seeds,
                    false,
                    Some(&force_cat_core),
                )?;
                let ks_tests = &fman.aggregate_metrics.ks_tests;
                let chi_tests = &fman.aggregate_metrics.chi_squared_tests;
                let ks_ds: Vec<f64> = ks_tests.iter().map(|t| t.effect_size).collect();
                let cat_vs: Vec<f64> = chi_tests.iter().map(|t| t.effect_size).collect();

                let mut all_p = Vec::with_capacity(ks_tests.len() + chi_tests.len());
                for t in ks_tests {
                    all_p.push(t.p_value);
                }
                for t in chi_tests {
                    all_p.push(t.p_value);
                }
                let q_vals = benjamini_hochberg_fdr(&all_p);
                let n_ks = ks_tests.len();
                let ks_n_fdr_sig = q_vals[..n_ks]
                    .iter()
                    .filter(|q| q.is_finite() && **q < 0.05)
                    .count();
                let cat_n_fdr_sig = q_vals[n_ks..]
                    .iter()
                    .filter(|q| q.is_finite() && **q < 0.05)
                    .count();

                let legacy_tvd = config
                    .include_legacy_tvd
                    .then(|| raw_token_marginal_tvd(synth_rows, &ref_rows, &variables))
                    .flatten();

                let util_lr = config
                    .utility_brier
                    .as_ref()
                    .map(|task| compute_multivariable_lr_utility(&train_rows, synth_rows, &ref_rows, task));
                let util_lk = config
                    .utility_brier
                    .as_ref()
                    .map(|task| compute_extended_utility(&train_rows, synth_rows, &ref_rows, task));

                let privacy = if let Some(pcfg) = &config.privacy_config {
                    Some(audit_empirical_privacy(
                        &train_rows,
                        &ref_rows,
                        synth_rows,
                        &variables,
                        pcfg,
                    )?)
                } else {
                    None
                };

                // Coherence + derivation accounting + full-schema raw vs post-derived evaluation.
                let (
                    coherence_raw,
                    coherence_post_derived,
                    derivation_audit,
                    full_raw_w1,
                    full_raw_mmd2,
                    full_raw_spearman_mae,
                    full_raw_lr_auc,
                    full_raw_rf_auc,
                    full_post_derived_w1,
                    full_post_derived_mmd2,
                    full_post_derived_spearman_mae,
                    full_post_derived_lr_auc,
                    full_post_derived_rf_auc,
                    post_derived_lr_utility_brier,
                    post_derived_lr_utility_log_loss,
                    post_derived_lr_utility_auc,
                    post_derived_full_exact_match_train,
                ) = if let Some(spec) = coherence_spec {
                    let mut raw_rep = audit_row_coherence(synth_rows, spec)?;
                    let (derived_rows, mut d_audit) =
                        apply_deterministic_derivations_with_audit(synth_rows, spec)?;
                    // Accumulate unsuppressed pooled derivation totals per candidate before
                    // applying per-draw suppression.
                    {
                        let pe = pooled_deriv_map.entry(cand_name.clone()).or_default();
                        pe.total_synth += synth_rows.len();
                        pe.obs_before += d_audit.total_observed_targets_before.unwrap_or(0);
                        pe.corrected += d_audit.total_corrected_values.unwrap_or(0);
                        pe.newly_missing += d_audit.total_newly_missing_from_observed.unwrap_or(0);
                        pe.unchanged += d_audit.total_unchanged_valid.unwrap_or(0);
                        pe.remained_missing += d_audit.total_remained_missing.unwrap_or(0);
                        if let Some(rate) = d_audit.newly_missing_rate_among_observed {
                            pe.per_draw_nmiss_rates.push(rate);
                        }
                        for pr in &d_audit.per_rule {
                            let re = pe
                                .per_rule
                                .entry(pr.rule_id.clone())
                                .or_insert_with(|| (pr.target.clone(), 0, 0, 0, 0));
                            re.1 += pr.unchanged_valid.unwrap_or(0);
                            re.2 += pr.corrected_value.unwrap_or(0);
                            re.3 += pr.newly_missing_from_observed.unwrap_or(0);
                            re.4 += pr.remained_missing.unwrap_or(0);
                        }
                    }
                    let mut post_rep = audit_row_coherence(&derived_rows, spec)?;
                    if config.min_count_suppression > 1 {
                        raw_rep.suppress_small_cells(config.min_count_suppression);
                        post_rep.suppress_small_cells(config.min_count_suppression);
                        d_audit.suppress_small_cells(config.min_count_suppression, synth_rows.len());
                    }
                    let fm_raw = compute_full_schema_metrics(
                        &train_rows,
                        &ref_rows,
                        synth_rows,
                        &variables,
                        &all_numeric_cols,
                        &all_train_sds,
                        &force_cat_all,
                        &forensic_seeds,
                        &format!("{cand_name}-o{outer_seed}-fullraw"),
                    )?;
                    let fm_post = compute_full_schema_metrics(
                        &train_rows,
                        &ref_rows,
                        &derived_rows,
                        &variables,
                        &all_numeric_cols,
                        &all_train_sds,
                        &force_cat_all,
                        &forensic_seeds,
                        &format!("{cand_name}-o{outer_seed}-fullpost"),
                    )?;
                    let pd_util = config.utility_brier.as_ref().map(|task| {
                        compute_multivariable_lr_utility(&train_rows, &derived_rows, &ref_rows, task)
                    });
                    let pd_exact = if let Some(pcfg) = &config.privacy_config {
                        audit_empirical_privacy(&train_rows, &ref_rows, &derived_rows, &variables, pcfg)
                            .ok()
                            .map(|p| p.exact_match_rate_full_train)
                    } else {
                        None
                    };
                    (
                        Some(raw_rep),
                        Some(post_rep),
                        Some(d_audit),
                        fm_raw.w1,
                        fm_raw.mmd2,
                        fm_raw.spearman_mae,
                        fm_raw.lr_auc,
                        fm_raw.rf_auc,
                        fm_post.w1,
                        fm_post.mmd2,
                        fm_post.spearman_mae,
                        fm_post.lr_auc,
                        fm_post.rf_auc,
                        pd_util.as_ref().and_then(|u| u.synth_brier),
                        pd_util.as_ref().and_then(|u| u.synth_log_loss),
                        pd_util.as_ref().and_then(|u| u.synth_auc),
                        pd_exact,
                    )
                } else {
                    (
                        None, None, None, None, None, None, None, None, None, None, None, None,
                        None, None, None, None, None,
                    )
                };

                draws_out.push(BenchmarkDrawRecord {
                    candidate_name: cand_name.clone(),
                    outer_split_seed: outer_seed,
                    sample_seed: s_seed,
                    train_rows: train_rows.len(),
                    ref_rows: ref_rows.len(),
                    synth_rows: synth_rows.len(),
                    wasserstein_mean_std: mean_opt(&w_vals),
                    wasserstein_median_std: sorted_quantile(&w_vals, 0.50),
                    wasserstein_n_cols: w_vals.len(),
                    wasserstein_n_expected_cols: core_numeric_cols.len(),
                    n_collapsed_all_na_numeric,
                    rbf_mmd2,
                    pearson_corr_mae: corr_err.pearson_mae,
                    pearson_corr_frobenius: corr_err.pearson_frobenius,
                    spearman_corr_mae: corr_err.spearman_mae,
                    spearman_corr_frobenius: corr_err.spearman_frobenius,
                    ks_mean_d: mean_opt(&ks_ds),
                    ks_median_d: sorted_quantile(&ks_ds, 0.50),
                    ks_p90_d: sorted_quantile(&ks_ds, 0.90),
                    ks_n_fdr_sig,
                    categorical_tvd_mean: mean_opt(&cat_tvds),
                    categorical_jsd_mean: mean_opt(&cat_jsds),
                    cramer_v_mean: mean_opt(&cat_vs),
                    cat_n_fdr_sig,
                    total_tests_fdr: q_vals.len(),
                    n_expected_fdr_tests: core_variables.len(),
                    total_fdr_sig: ks_n_fdr_sig + cat_n_fdr_sig,
                    forensic_combined_auc_roc: fman.aggregate_metrics.combined_mean_auc_roc,
                    forensic_lr_auc_roc: fman
                        .aggregate_metrics
                        .logistic_regression
                        .as_ref()
                        .map(|m| m.mean_auc_roc),
                    forensic_rf_auc_roc: fman
                        .aggregate_metrics
                        .random_forest
                        .as_ref()
                        .map(|m| m.mean_auc_roc),
                    forensic_obs_only_lr_auc_roc: fman_obs
                        .aggregate_metrics
                        .logistic_regression
                        .as_ref()
                        .map(|m| m.mean_auc_roc),
                    forensic_obs_only_rf_auc_roc: fman_obs
                        .aggregate_metrics
                        .random_forest
                        .as_ref()
                        .map(|m| m.mean_auc_roc),
                    legacy_raw_token_marginal_tvd: legacy_tvd,
                    utility_lr_real_brier: util_lr.as_ref().and_then(|u| u.real_brier),
                    utility_lr_synth_brier: util_lr.as_ref().and_then(|u| u.synth_brier),
                    utility_lr_real_log_loss: util_lr.as_ref().and_then(|u| u.real_log_loss),
                    utility_lr_synth_log_loss: util_lr.as_ref().and_then(|u| u.synth_log_loss),
                    utility_lr_real_auc: util_lr.as_ref().and_then(|u| u.real_auc),
                    utility_lr_synth_auc: util_lr.as_ref().and_then(|u| u.synth_auc),
                    utility_ref_pos: util_lr.as_ref().and_then(|u| {
                        let mc = config.min_count_suppression;
                        let pos = u.ref_positive_count;
                        let neg = u.ref_negative_count;
                        let small = mc > 1 && ((pos > 0 && pos < mc) || (neg > 0 && neg < mc));
                        (!small).then_some(pos)
                    }),
                    utility_ref_neg: util_lr.as_ref().and_then(|u| {
                        let mc = config.min_count_suppression;
                        let pos = u.ref_positive_count;
                        let neg = u.ref_negative_count;
                        let small = mc > 1 && ((pos > 0 && pos < mc) || (neg > 0 && neg < mc));
                        (!small).then_some(neg)
                    }),
                    utility_lookup_real_brier: util_lk.as_ref().and_then(|u| u.real_brier),
                    utility_lookup_synth_brier: util_lk.as_ref().and_then(|u| u.synth_brier),
                    utility_lookup_real_log_loss: util_lk.as_ref().and_then(|u| u.real_log_loss),
                    utility_lookup_synth_log_loss: util_lk.as_ref().and_then(|u| u.synth_log_loss),
                    utility_lookup_real_auc: util_lk.as_ref().and_then(|u| u.real_auc),
                    utility_lookup_synth_auc: util_lk.as_ref().and_then(|u| u.synth_auc),
                    utility_real_labeled_rate: util_lr.as_ref().map(|u| {
                        u.ref_labeled as f64 / (u.ref_labeled + u.ref_unlabeled).max(1) as f64
                    }),
                    utility_synth_labeled_rate: util_lr
                        .as_ref()
                        .map(|u| u.synth_labeled as f64 / u.synth_total.max(1) as f64),
                    coherence_raw,
                    coherence_post_derived,
                    derivation_audit,
                    full_raw_w1,
                    full_raw_mmd2,
                    full_raw_spearman_mae,
                    full_raw_lr_auc,
                    full_raw_rf_auc,
                    full_post_derived_w1,
                    full_post_derived_mmd2,
                    full_post_derived_spearman_mae,
                    full_post_derived_lr_auc,
                    full_post_derived_rf_auc,
                    post_derived_lr_utility_brier,
                    post_derived_lr_utility_log_loss,
                    post_derived_lr_utility_auc,
                    privacy,
                    post_derived_full_exact_match_train,
                    generator_metadata: generator.last_run_metadata(),
                });
            }
        }
    }

    let mut summaries = Vec::with_capacity(config.candidate_names.len());
    let mut paired_contrasts = Vec::with_capacity(config.candidate_names.len());
    let paired_vs_null = |cand_name: &str,
                          null_map: &BTreeMap<u64, f64>,
                          sel: fn(&BenchmarkDrawRecord) -> Option<f64>|
     -> Option<PairedContrastSummary> {
        let mut va = Vec::new();
        let mut vb = Vec::new();
        for r in draws_out.iter().filter(|r| r.candidate_name == cand_name) {
            if let (Some(a), Some(&b)) = (sel(r), null_map.get(&r.outer_split_seed)) {
                va.push(a);
                vb.push(b);
            }
        }
        summarize_paired_contrast(&va, &vb, test_to_train_ratio)
    };
    for name in &config.candidate_names {
        let recs: Vec<&BenchmarkDrawRecord> = draws_out
            .iter()
            .filter(|r| r.candidate_name == *name)
            .collect();
        let (pooled_derivation_totals, unsuppressed_nmiss_rates) =
            match pooled_deriv_map.remove(name) {
                Some(acc) => {
                    let per_rule = acc
                        .per_rule
                        .into_iter()
                        .map(|(rule_id, (target, u, c, n, m))| {
                            crate::row_coherence::RuleDerivationCounts {
                                rule_id,
                                target,
                                unchanged_valid: Some(u),
                                corrected_value: Some(c),
                                newly_missing_from_observed: Some(n),
                                remained_missing: Some(m),
                            }
                        })
                        .collect();
                    let mut sum = DerivationAuditSummary {
                        total_observed_targets_before: Some(acc.obs_before),
                        total_corrected_values: Some(acc.corrected),
                        total_newly_missing_from_observed: Some(acc.newly_missing),
                        total_unchanged_valid: Some(acc.unchanged),
                        total_remained_missing: Some(acc.remained_missing),
                        newly_missing_rate_among_observed: Some(if acc.obs_before == 0 {
                            0.0
                        } else {
                            acc.newly_missing as f64 / acc.obs_before as f64
                        }),
                        suppressed_min_count: None,
                        per_rule,
                    };
                    if config.min_count_suppression > 1 {
                        sum.suppress_small_cells(config.min_count_suppression, acc.total_synth);
                    }
                    (Some(sum), Some(acc.per_draw_nmiss_rates))
                }
                None => (None, None),
            };
        summaries.push(summarize_candidate(
            name,
            &recs,
            test_to_train_ratio,
            pooled_derivation_totals,
            unsuppressed_nmiss_rates.as_deref(),
        ));
        paired_contrasts.push(CandidatePairedContrasts {
            candidate_name: name.clone(),
            vs_trtr_lr_brier: paired_series(
                &draws_out, name, name,
                |r| r.utility_lr_synth_brier, |r| r.utility_lr_real_brier, test_to_train_ratio,
            ),
            vs_trtr_lr_log_loss: paired_series(
                &draws_out, name, name,
                |r| r.utility_lr_synth_log_loss, |r| r.utility_lr_real_log_loss, test_to_train_ratio,
            ),
            vs_trtr_lr_auc: paired_series(
                &draws_out, name, name,
                |r| r.utility_lr_synth_auc, |r| r.utility_lr_real_auc, test_to_train_ratio,
            ),
            vs_bootstrap_w1: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.wasserstein_mean_std, |r| r.wasserstein_mean_std, test_to_train_ratio,
            ),
            vs_bootstrap_mmd2: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.rbf_mmd2, |r| r.rbf_mmd2, test_to_train_ratio,
            ),
            vs_bootstrap_spearman_mae: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.spearman_corr_mae, |r| r.spearman_corr_mae, test_to_train_ratio,
            ),
            vs_bootstrap_rf_auc: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.forensic_rf_auc_roc, |r| r.forensic_rf_auc_roc, test_to_train_ratio,
            ),
            vs_bootstrap_dcr_size_matched: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.privacy.as_ref().map(|p| p.dcr_closer_to_train_share_size_matched),
                |r| r.privacy.as_ref().map(|p| p.dcr_closer_to_train_share_size_matched),
                test_to_train_ratio,
            ),
            vs_bootstrap_mia_auc: paired_series(
                &draws_out, name, "row-bootstrap",
                |r| r.privacy.as_ref().and_then(|p| p.distance_mia_auc_roc),
                |r| r.privacy.as_ref().and_then(|p| p.distance_mia_auc_roc),
                test_to_train_ratio,
            ),
            vs_marginal_spearman_mae: paired_series(
                &draws_out, name, "marginal",
                |r| r.spearman_corr_mae, |r| r.spearman_corr_mae, test_to_train_ratio,
            ),
            vs_marginal_rf_auc: paired_series(
                &draws_out, name, "marginal",
                |r| r.forensic_rf_auc_roc, |r| r.forensic_rf_auc_roc, test_to_train_ratio,
            ),
            vs_null_lr_auc: paired_vs_null(name, &null_lr_aucs_by_seed, |r| r.forensic_lr_auc_roc),
            vs_null_rf_auc: paired_vs_null(name, &null_rf_aucs_by_seed, |r| r.forensic_rf_auc_roc),
            vs_interaction_dag_raw_proc: paired_series(
                &draws_out, name, "interaction-dag",
                |r| r.coherence_raw.as_ref().map(|c| c.row_procedural_violation_rate),
                |r| r.coherence_raw.as_ref().map(|c| c.row_procedural_violation_rate),
                test_to_train_ratio,
            ),
            vs_interaction_dag_post_hard: paired_series(
                &draws_out, name, "interaction-dag",
                |r| r.coherence_post_derived.as_ref().map(|c| c.row_hard_violation_rate),
                |r| r.coherence_post_derived.as_ref().map(|c| c.row_hard_violation_rate),
                test_to_train_ratio,
            ),
            vs_interaction_dag_rf_auc: paired_series(
                &draws_out, name, "interaction-dag",
                |r| r.forensic_rf_auc_roc, |r| r.forensic_rf_auc_roc, test_to_train_ratio,
            ),
            vs_interaction_dag_obs_rf_auc: paired_series(
                &draws_out, name, "interaction-dag",
                |r| r.forensic_obs_only_rf_auc_roc, |r| r.forensic_obs_only_rf_auc_roc,
                test_to_train_ratio,
            ),
            vs_interaction_dag_lr_auc: paired_series(
                &draws_out, name, "interaction-dag",
                |r| r.forensic_lr_auc_roc, |r| r.forensic_lr_auc_roc, test_to_train_ratio,
            ),
        });
    }

    let real_vs_real_null_summary = RealVsRealNullSummary {
        n_splits: config.outer_split_seeds.len(),
        n_balance_replicates,
        lr_auc: summarize_ci95_resampled(&null_lr_aucs, test_to_train_ratio),
        rf_auc: summarize_ci95_resampled(&null_rf_aucs, test_to_train_ratio),
        obs_only_lr_auc: summarize_ci95_resampled(&null_obs_lr_aucs, test_to_train_ratio),
        obs_only_rf_auc: summarize_ci95_resampled(&null_obs_rf_aucs, test_to_train_ratio),
        null_lr_aucs_by_seed,
        null_rf_aucs_by_seed,
        qi_collision_real_ref_in_train: summarize_ci95_resampled(&null_qi_collisions, test_to_train_ratio),
        utility_real_labeled_rate: summarize_ci95_resampled(&null_real_labeled_rates, test_to_train_ratio),
        utility_lr_real_brier: summarize_ci95_resampled(&null_lr_brier, test_to_train_ratio),
        utility_lr_real_log_loss: summarize_ci95_resampled(&null_lr_ll, test_to_train_ratio),
        utility_lr_real_auc: summarize_ci95_resampled(&null_lr_auc, test_to_train_ratio),
        utility_lookup_real_brier: summarize_ci95_resampled(&null_lk_brier, test_to_train_ratio),
        utility_lookup_real_log_loss: summarize_ci95_resampled(&null_lk_ll, test_to_train_ratio),
        utility_lookup_real_auc: summarize_ci95_resampled(&null_lk_auc, test_to_train_ratio),
    };

    let sw = software_identity()?;
    Ok(BenchmarkSuiteManifest {
        schema_version: config.schema_version.clone(),
        protocol_id: config.protocol_id.clone(),
        contract_id: config.contract_id.clone(),
        software_version: sw.package_version,
        rustc_version: sw.rustc,
        operating_system: sw.operating_system,
        architecture: sw.architecture,
        dependency_lock_fingerprint: sw.dependency_lock_fingerprint,
        dataset_fingerprint: yaml_fingerprint(&all_rows)?,
        total_source_rows: all_rows.len(),
        n_variables: variables.len(),
        n_core_variables: core_variables.len(),
        n_core_numeric_variables: core_numeric_cols.len(),
        n_core_categorical_variables: core_categorical_cols.len(),
        n_numeric_variables: all_numeric_cols.len(),
        n_categorical_variables: all_categorical_cols.len(),
        patient_grouped_split: patient_id_col.is_some(),
        clinical_variable_order_configured: opt_var_order.is_some(),
        uncertainty_method: "nadeau_bengio_2003_resampled_t_ci95".into(),
        test_to_train_ratio,
        outer_split_seeds: config.outer_split_seeds.clone(),
        inner_sample_seeds: config.inner_sample_seeds.clone(),
        split_group_audits,
        suppressed_marginal_observed_split0: suppress_marginal_complementary(
            &raw_marg_obs,
            sample_ref.len(),
            config.min_count_suppression,
        ),
        real_vs_real_null_summary,
        summaries,
        paired_contrasts,
        draws: draws_out,
        limitations: vec![
            "Internal repeated-split technical benchmark only; uncertainty intervals use Nadeau-Bengio (2003) variance correction conditional on this finite cohort and do not represent population-level external validation.".into(),
            "Nonsignificant univariate tests (even after BH-FDR) do not establish statistical equivalence, especially in sparse subgroups with low power; categorical binary 'indistinguishable' verdicts have been removed.".into(),
            "Lower discriminator AUC-ROC (compared against the real-vs-real null baseline) indicates lower linear/tree separability; it does not establish clinical plausibility, causal validity, or formal privacy safety.".into(),
            "Empirical distance-based privacy proxies (QI collisions, Gower DCR, NNDR, distance-MIA) do not establish differential privacy or statutory regulatory compliance.".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate::{ForestCandidate, MarginalCandidate, RowBootstrapCandidate};

    #[test]
    fn repeated_in_memory_benchmark_suite_runs_and_suppresses_small_cells() {
        let mut rows = Vec::new();
        for i in 0..40 {
            let grp = if i % 2 == 0 { "FD" } else { "SC" };
            let loc = if i % 3 == 0 { "Post" } else { "Ant" };
            let occ = if i % 5 == 0 {
                "NA"
            } else if i % 2 == 0 {
                "Complete"
            } else {
                "Incomplete"
            };
            let sparse = if i < 3 { "2.5" } else { "NA" };
            rows.push(Row::from_pairs([
                ("age", format!("{}", 40 + i).as_str()),
                ("diam", format!("{:.2}", 3.0 + (i % 7) as f64 * 0.4).as_str()),
                ("grp", grp),
                ("loc", loc),
                ("occ", occ),
                ("sparse", sparse),
            ]));
        }
        let cfg = BenchmarkSuiteConfig {
            schema_version: "2".into(),
            protocol_id: "unit-test-v2".into(),
            contract_id: "unit-test".into(),
            candidate_names: vec!["marginal".into(), "row-bootstrap".into(), "forest".into()],
            outer_split_seeds: vec![42, 101],
            train_proportion: 0.70,
            sample_count_per_draw: 30,
            inner_sample_seeds: vec![11],
            min_count_suppression: 5,
            variable_order: vec![
                "age".into(),
                "diam".into(),
                "grp".into(),
                "loc".into(),
                "occ".into(),
                "sparse".into(),
            ],
            utility_brier: Some(UtilityBrierConfig {
                task_name: "occ".into(),
                predictor: "grp".into(),
                additional_predictors: vec!["loc".into()],
                lr_predictors: vec!["age".into(), "diam".into(), "grp".into(), "loc".into()],
                l2_lambda: 1.0,
                target: "occ".into(),
                positive_values: vec!["Incomplete".into()],
                negative_values: vec!["Complete".into()],
                alpha: 1.0,
                predictor_available_before_target: true,
            }),
            privacy_config: Some(PrivacyAuditConfig::default()),
            include_legacy_tvd: true,
        };
        let m = MarginalCandidate;
        let b = RowBootstrapCandidate;
        let f = ForestCandidate;
        let gens: Vec<&dyn CohortGenerator> = vec![&m, &b, &f];
        let man = run_benchmark_suite(&rows, &gens, &cfg, None, None).unwrap();
        assert_eq!(man.summaries.len(), 3);
        assert_eq!(man.draws.len(), 6);
        assert_eq!(man.split_group_audits.len(), 2);
        assert_eq!(man.split_group_audits[0].overlapping_patients, 0);
        assert!(man.real_vs_real_null_summary.rf_auc.is_some());
        assert!(man.suppressed_marginal_observed_split0.suppressed_count >= 1);
        let boot_sum = man
            .summaries
            .iter()
            .find(|s| s.candidate_name == "row-bootstrap")
            .unwrap();
        assert!(boot_sum.exact_match_core_train.as_ref().unwrap().mean > 0.99);
        assert!(boot_sum.utility_lr_synth_auc.is_some());
    }
}
