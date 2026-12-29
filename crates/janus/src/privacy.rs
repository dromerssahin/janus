//! In-memory empirical privacy, re-identification, and distance-based membership inference
//! auditing for synthetic tabular cohorts.
//!
//! Emits aggregate metrics only; never persists patient records or closest-record indices.
//! Zero-disk execution and empirical distance metrics do NOT certify formal differential privacy
//! or statutory regulatory compliance (KVKK/GDPR/HIPAA).

use crate::{
    candidate::{token_is_missing, Row},
    metrics::{canonicalize_cell_token, compute_roc_auc},
    Error,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Configuration specifying quasi-identifiers and derived columns excluded from core distances.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
pub struct PrivacyAuditConfig {
    #[serde(default)]
    pub quasi_identifiers: Vec<String>,
    #[serde(default)]
    pub exclude_derived_columns: Vec<String>,
}

/// Aggregate empirical privacy / memorization / membership-inference audit report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PrivacyAuditReport {
    pub n_train: usize,
    pub n_ref: usize,
    pub n_synth: usize,
    pub core_columns_count: usize,
    pub exact_match_rate_full_train: f64,
    pub exact_match_rate_full_ref: f64,
    pub exact_match_rate_core_train: f64,
    pub exact_match_rate_core_ref: f64,
    pub qi_collision_rate_train: Option<f64>,
    pub qi_collision_rate_ref: Option<f64>,
    pub qi_collision_rate_real_ref_in_train: Option<f64>,
    pub dcr_synth_to_train_median: f64,
    pub dcr_synth_to_train_p05: f64,
    pub dcr_synth_to_ref_median: f64,
    pub dcr_synth_to_ref_p05: f64,
    pub dcr_closer_to_train_share: f64,
    pub dcr_closer_to_train_share_size_matched: f64,
    pub nndr_train_mean: f64,
    pub nndr_train_p05: f64,
    pub distance_mia_auc_roc: Option<f64>,
    #[serde(default)]
    pub dcr_closer_to_train_share_size_matched_miss_pen: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance_mia_auc_roc_miss_pen: Option<f64>,
    pub limitations: Vec<String>,
}

fn canonical_key(row: &Row, cols: &[String]) -> Vec<String> {
    cols.iter()
        .map(|c| canonicalize_cell_token(row.get(c).unwrap_or("")))
        .collect()
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

enum ColSpec {
    Numeric { name: String, range: f64 },
    Categorical { name: String },
}

fn build_col_specs(train_rows: &[Row], core_cols: &[String]) -> Vec<ColSpec> {
    let mut specs = Vec::with_capacity(core_cols.len());
    for col in core_cols {
        let mut vals = Vec::new();
        let mut all_num = true;
        for row in train_rows {
            let raw = row.get(col).unwrap_or("").trim();
            if token_is_missing(raw) {
                continue;
            }
            match raw.parse::<f64>() {
                Ok(v) if v.is_finite() => vals.push(v),
                _ => {
                    all_num = false;
                    break;
                }
            }
        }
        if all_num && !vals.is_empty() {
            let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let range = (max - min).max(1e-9);
            specs.push(ColSpec::Numeric {
                name: col.clone(),
                range,
            });
        } else {
            specs.push(ColSpec::Categorical { name: col.clone() });
        }
    }
    specs
}

/// Strict Gower (1971) distance in `[0, 1]` over jointly observed comparable `specs`.
///
/// Features missing in either record are excluded from both numerator and denominator.
/// When zero jointly observed features exist (`comparable == 0`), returns `1.0` (maximum
/// dissimilarity rather than treating absence of information as zero distance).
fn gower_distance_strict(a: &Row, b: &Row, specs: &[ColSpec]) -> f64 {
    if specs.is_empty() {
        return 1.0;
    }
    let mut sum = 0.0_f64;
    let mut comparable = 0usize;
    for spec in specs {
        match spec {
            ColSpec::Numeric { name, range } => {
                let ra = a.get(name).unwrap_or("").trim();
                let rb = b.get(name).unwrap_or("").trim();
                if token_is_missing(ra) || token_is_missing(rb) {
                    continue;
                }
                comparable += 1;
                if let (Ok(fa), Ok(fb)) = (ra.parse::<f64>(), rb.parse::<f64>()) {
                    sum += ((fa - fb).abs() / *range).clamp(0.0, 1.0);
                } else if canonicalize_cell_token(ra) != canonicalize_cell_token(rb) {
                    sum += 1.0;
                }
            }
            ColSpec::Categorical { name } => {
                let ra = a.get(name).unwrap_or("").trim();
                let rb = b.get(name).unwrap_or("").trim();
                if token_is_missing(ra) || token_is_missing(rb) {
                    continue;
                }
                comparable += 1;
                if canonicalize_cell_token(ra) != canonicalize_cell_token(rb) {
                    sum += 1.0;
                }
            }
        }
    }
    if comparable == 0 {
        1.0
    } else {
        sum / comparable as f64
    }
}

/// Sensitivity variant: missingness-penalized Gower distance (one-sided missingness contributes `1.0`).
/// When zero comparable features exist (`comparable == 0`), returns `1.0`.
fn gower_distance_missing_penalized(a: &Row, b: &Row, specs: &[ColSpec]) -> f64 {
    if specs.is_empty() {
        return 1.0;
    }
    let mut sum = 0.0_f64;
    let mut comparable = 0usize;
    for spec in specs {
        match spec {
            ColSpec::Numeric { name, range } => {
                let ra = a.get(name).unwrap_or("").trim();
                let rb = b.get(name).unwrap_or("").trim();
                let ma = token_is_missing(ra);
                let mb = token_is_missing(rb);
                if ma && mb {
                    continue;
                }
                comparable += 1;
                if ma != mb {
                    sum += 1.0;
                } else if let (Ok(fa), Ok(fb)) = (ra.parse::<f64>(), rb.parse::<f64>()) {
                    sum += ((fa - fb).abs() / *range).clamp(0.0, 1.0);
                } else if canonicalize_cell_token(ra) != canonicalize_cell_token(rb) {
                    sum += 1.0;
                }
            }
            ColSpec::Categorical { name } => {
                let ra = a.get(name).unwrap_or("").trim();
                let rb = b.get(name).unwrap_or("").trim();
                let ma = token_is_missing(ra);
                let mb = token_is_missing(rb);
                if ma && mb {
                    continue;
                }
                comparable += 1;
                if ma != mb || canonicalize_cell_token(ra) != canonicalize_cell_token(rb) {
                    sum += 1.0;
                }
            }
        }
    }
    if comparable == 0 {
        1.0
    } else {
        sum / comparable as f64
    }
}

fn two_nearest_with<F>(target: &Row, pool: &[Row], specs: &[ColSpec], dist_fn: F) -> (f64, f64)
where
    F: Fn(&Row, &Row, &[ColSpec]) -> f64,
{
    let mut d1 = f64::INFINITY;
    let mut d2 = f64::INFINITY;
    for cand in pool {
        let d = dist_fn(target, cand, specs);
        if d < d1 {
            d2 = d1;
            d1 = d;
        } else if d < d2 {
            d2 = d;
        }
    }
    (if d1.is_finite() { d1 } else { 1.0 }, if d2.is_finite() { d2 } else { d1 })
}

fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn size_matched_closer_share(dist_mat: &[Vec<f64>], dcr_ref: &[f64], n_train: usize, n_ref: usize) -> f64 {
    if n_train == 0 || n_ref == 0 || dist_mat.is_empty() {
        return 0.5;
    }
    let reps = 20usize;
    let mut state = 0xd1b5_4a32_d192_ed03_u64;
    let mut pool: Vec<usize> = (0..n_train).collect();
    let mut total_score = 0.0_f64;
    for _ in 0..reps {
        // Partial Fisher-Yates shuffle without replacement for subsample of size n_ref.
        for i in 0..n_ref {
            let span = (n_train - i) as u64;
            let j = i + (splitmix64_step(&mut state) % span) as usize;
            pool.swap(i, j);
        }
        let sub = &pool[..n_ref];
        for (row_dists, &dr1) in dist_mat.iter().zip(dcr_ref.iter()) {
            let mut dt_sub = f64::INFINITY;
            for &tj in sub {
                if row_dists[tj] < dt_sub {
                    dt_sub = row_dists[tj];
                }
            }
            if (dt_sub - dr1).abs() <= 1e-12 {
                total_score += 0.5;
            } else if dt_sub < dr1 {
                total_score += 1.0;
            }
        }
    }
    total_score / (reps * dist_mat.len()) as f64
}

/// Run empirical privacy, exact-match, QI-collision, DCR, size-matched DCR, NNDR, and distance-based MIA audits.
pub fn audit_empirical_privacy(
    train_rows: &[Row],
    ref_rows: &[Row],
    synth_rows: &[Row],
    all_cols: &[String],
    config: &PrivacyAuditConfig,
) -> Result<PrivacyAuditReport, Error> {
    if train_rows.is_empty() || ref_rows.is_empty() || synth_rows.is_empty() || all_cols.is_empty() {
        return Err(Error::Input(
            "privacy audit requires non-empty train, reference, synthetic rows, and schema".into(),
        ));
    }
    let excluded: HashSet<&str> = config
        .exclude_derived_columns
        .iter()
        .map(String::as_str)
        .collect();
    let core_cols: Vec<String> = all_cols
        .iter()
        .filter(|c| !excluded.contains(c.as_str()))
        .cloned()
        .collect();
    if core_cols.is_empty() {
        return Err(Error::Input("privacy audit core column set is empty".into()));
    }

    let match_rate = |cols: &[String], pool: &[Row]| -> f64 {
        let set: HashSet<Vec<String>> = pool.iter().map(|r| canonical_key(r, cols)).collect();
        let hits = synth_rows
            .iter()
            .filter(|r| set.contains(&canonical_key(r, cols)))
            .count();
        hits as f64 / synth_rows.len() as f64
    };

    let exact_match_rate_full_train = match_rate(all_cols, train_rows);
    let exact_match_rate_full_ref = match_rate(all_cols, ref_rows);
    let exact_match_rate_core_train = match_rate(&core_cols, train_rows);
    let exact_match_rate_core_ref = match_rate(&core_cols, ref_rows);

    let qi_cols: Vec<String> = config
        .quasi_identifiers
        .iter()
        .filter(|c| all_cols.contains(*c))
        .cloned()
        .collect();
    let (qi_collision_rate_train, qi_collision_rate_ref, qi_collision_rate_real_ref_in_train) =
        if !qi_cols.is_empty() {
            let train_qi_set: HashSet<Vec<String>> = train_rows
                .iter()
                .map(|r| canonical_key(r, &qi_cols))
                .collect();
            let real_hits = ref_rows
                .iter()
                .filter(|r| train_qi_set.contains(&canonical_key(r, &qi_cols)))
                .count();
            (
                Some(match_rate(&qi_cols, train_rows)),
                Some(match_rate(&qi_cols, ref_rows)),
                Some(real_hits as f64 / ref_rows.len() as f64),
            )
        } else {
            (None, None, None)
        };

    let specs = build_col_specs(train_rows, &core_cols);
    let compute_axis = |dist_fn: fn(&Row, &Row, &[ColSpec]) -> f64| -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, Option<f64>) {
        let mut dcr_train = Vec::with_capacity(synth_rows.len());
        let mut dcr_ref = Vec::with_capacity(synth_rows.len());
        let mut nndr_train = Vec::with_capacity(synth_rows.len());
        let mut dist_synth_train: Vec<Vec<f64>> = Vec::with_capacity(synth_rows.len());
        let mut closer_score = 0.0_f64;

        for srow in synth_rows {
            let mut row_dists = Vec::with_capacity(train_rows.len());
            let mut dt1 = f64::INFINITY;
            let mut dt2 = f64::INFINITY;
            for trow in train_rows {
                let d = dist_fn(srow, trow, &specs);
                row_dists.push(d);
                if d < dt1 {
                    dt2 = dt1;
                    dt1 = d;
                } else if d < dt2 {
                    dt2 = d;
                }
            }
            if !dt1.is_finite() {
                dt1 = 1.0;
            }
            if !dt2.is_finite() {
                dt2 = dt1;
            }
            dist_synth_train.push(row_dists);

            let (dr1, _) = two_nearest_with(srow, ref_rows, &specs, dist_fn);
            dcr_train.push(dt1);
            dcr_ref.push(dr1);
            let ratio = if dt2 <= 1e-12 {
                if dt1 <= 1e-12 { 0.0 } else { 1.0 }
            } else {
                (dt1 / dt2).clamp(0.0, 1.0)
            };
            nndr_train.push(ratio);
            if (dt1 - dr1).abs() <= 1e-12 {
                closer_score += 0.5;
            } else if dt1 < dr1 {
                closer_score += 1.0;
            }
        }
        let dcr_closer = closer_score / synth_rows.len() as f64;
        let dcr_sm = if train_rows.len() > ref_rows.len() {
            size_matched_closer_share(&dist_synth_train, &dcr_ref, train_rows.len(), ref_rows.len())
        } else {
            dcr_closer
        };
        let mut y_true = Vec::with_capacity(train_rows.len() + ref_rows.len());
        let mut y_score = Vec::with_capacity(train_rows.len() + ref_rows.len());
        for trow in train_rows {
            let (d1, _) = two_nearest_with(trow, synth_rows, &specs, dist_fn);
            y_true.push(1);
            y_score.push(-d1);
        }
        for rrow in ref_rows {
            let (d1, _) = two_nearest_with(rrow, synth_rows, &specs, dist_fn);
            y_true.push(0);
            y_score.push(-d1);
        }
        let mia = compute_roc_auc(&y_true, &y_score);
        (dcr_train, dcr_ref, nndr_train, dcr_closer, dcr_sm, mia)
    };

    let (mut dcr_train, mut dcr_ref, mut nndr_train, dcr_closer_to_train_share, dcr_closer_to_train_share_size_matched, distance_mia_auc_roc) =
        compute_axis(gower_distance_strict);
    let (_, _, _, _, dcr_closer_to_train_share_size_matched_miss_pen, distance_mia_auc_roc_miss_pen) =
        compute_axis(gower_distance_missing_penalized);

    dcr_train.sort_by(f64::total_cmp);
    dcr_ref.sort_by(f64::total_cmp);
    nndr_train.sort_by(f64::total_cmp);
    let nndr_train_mean = nndr_train.iter().sum::<f64>() / nndr_train.len() as f64;

    Ok(PrivacyAuditReport {
        n_train: train_rows.len(),
        n_ref: ref_rows.len(),
        n_synth: synth_rows.len(),
        core_columns_count: core_cols.len(),
        exact_match_rate_full_train,
        exact_match_rate_full_ref,
        exact_match_rate_core_train,
        exact_match_rate_core_ref,
        qi_collision_rate_train,
        qi_collision_rate_ref,
        qi_collision_rate_real_ref_in_train,
        dcr_synth_to_train_median: quantile(&dcr_train, 0.50),
        dcr_synth_to_train_p05: quantile(&dcr_train, 0.05),
        dcr_synth_to_ref_median: quantile(&dcr_ref, 0.50),
        dcr_synth_to_ref_p05: quantile(&dcr_ref, 0.05),
        dcr_closer_to_train_share,
        dcr_closer_to_train_share_size_matched,
        nndr_train_mean,
        nndr_train_p05: quantile(&nndr_train, 0.05),
        distance_mia_auc_roc,
        dcr_closer_to_train_share_size_matched_miss_pen,
        distance_mia_auc_roc_miss_pen,
        limitations: vec![
            "Empirical distance-based metrics provide heuristic memorization signals only and do not establish formal differential privacy or regulatory compliance (KVKK/GDPR/HIPAA).".into(),
            "Low distance-based MIA AUC does not exclude stronger black-box/shadow-model attacks or attribute inference.".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_of(a: &str, b: &str, c: &str) -> Row {
        Row::from_pairs([("age", a), ("sex", b), ("grp", c)])
    }

    #[test]
    fn exact_copy_triggers_high_leakage_and_mia_auc() {
        let train = vec![
            row_of("20", "0", "FD"),
            row_of("30", "1", "FD"),
            row_of("40", "0", "SC"),
            row_of("50", "1", "SC"),
        ];
        let reference = vec![
            row_of("25", "0", "FDC"),
            row_of("35", "1", "FDC"),
            row_of("45", "0", "FD"),
            row_of("55", "1", "SC"),
        ];
        let cols = vec!["age".into(), "sex".into(), "grp".into()];
        let cfg = PrivacyAuditConfig {
            quasi_identifiers: vec!["age".into(), "sex".into()],
            exclude_derived_columns: vec![],
        };
        let rep = audit_empirical_privacy(&train, &reference, &train, &cols, &cfg).unwrap();
        assert!((rep.exact_match_rate_full_train - 1.0).abs() < 1e-12);
        assert_eq!(rep.exact_match_rate_full_ref, 0.0);
        assert!(rep.dcr_closer_to_train_share > 0.99);
        assert!(rep.distance_mia_auc_roc.unwrap() > 0.99);
    }

    #[test]
    fn distant_non_copy_yields_zero_exact_match() {
        let train = vec![row_of("20", "0", "FD"), row_of("30", "1", "SC")];
        let reference = vec![row_of("22", "0", "FD"), row_of("32", "1", "SC")];
        let synth = vec![row_of("70", "1", "FDC"), row_of("80", "0", "FDC")];
        let cols = vec!["age".into(), "sex".into(), "grp".into()];
        let rep = audit_empirical_privacy(&train, &reference, &synth, &cols, &PrivacyAuditConfig::default()).unwrap();
        assert_eq!(rep.exact_match_rate_full_train, 0.0);
        assert!(rep.dcr_synth_to_train_median > 0.5);
    }

    #[test]
    fn size_matched_dcr_corrects_imbalanced_pool_bias() {
        let mut st = 0x1234_5678_9abc_def0_u64;
        let gen_row = |s: &mut u64| -> Row {
            let a = (splitmix64_step(s) % 100) as f64;
            let b = (splitmix64_step(s) % 100) as f64;
            let c = if splitmix64_step(s).is_multiple_of(2) { "FD" } else { "SC" };
            Row::from_pairs([("a", format!("{a:.1}").as_str()), ("b", format!("{b:.1}").as_str()), ("c", c)])
        };
        let train: Vec<Row> = (0..60).map(|_| gen_row(&mut st)).collect();
        let reference: Vec<Row> = (0..20).map(|_| gen_row(&mut st)).collect();
        let synth: Vec<Row> = (0..40).map(|_| gen_row(&mut st)).collect();
        let cols = vec!["a".into(), "b".into(), "c".into()];
        let rep = audit_empirical_privacy(&train, &reference, &synth, &cols, &PrivacyAuditConfig::default()).unwrap();
        assert!(
            rep.dcr_closer_to_train_share > rep.dcr_closer_to_train_share_size_matched,
            "expected raw {} > size_matched {}",
            rep.dcr_closer_to_train_share,
            rep.dcr_closer_to_train_share_size_matched
        );
        assert!(
            (0.35..=0.65).contains(&rep.dcr_closer_to_train_share_size_matched),
            "size_matched share out of expected range: {}",
            rep.dcr_closer_to_train_share_size_matched
        );
        let copy_rep = audit_empirical_privacy(&train, &reference, &train, &cols, &PrivacyAuditConfig::default()).unwrap();
        // When subsampling 20/60 rows, expected share for exact copies is 1/3 * 1.0 + 2/3 * 0.5 = 0.667.
        assert!(
            copy_rep.dcr_closer_to_train_share_size_matched > rep.dcr_closer_to_train_share_size_matched + 0.08
                && copy_rep.dcr_closer_to_train_share_size_matched > 0.60,
            "copy_sm={} vs rand_sm={}",
            copy_rep.dcr_closer_to_train_share_size_matched,
            rep.dcr_closer_to_train_share_size_matched
        );
    }

    #[test]
    fn strict_gower_returns_one_when_no_jointly_observed_features() {
        let a = Row::from_pairs([("x", "1.0"), ("y", "NA")]);
        let b = Row::from_pairs([("x", "NA"), ("y", "2.0")]);
        let specs = vec![
            ColSpec::Numeric { name: "x".into(), range: 10.0 },
            ColSpec::Numeric { name: "y".into(), range: 10.0 },
        ];
        assert!((gower_distance_strict(&a, &b, &specs) - 1.0).abs() < 1e-12);
        assert!((gower_distance_missing_penalized(&a, &b, &specs) - 1.0).abs() < 1e-12);
        // One-sided missingness excluded from strict Gower, penalized in sensitivity.
        let c = Row::from_pairs([("x", "1.0"), ("y", "2.0")]);
        assert!((gower_distance_strict(&a, &c, &specs) - 0.0).abs() < 1e-12);
        assert!((gower_distance_missing_penalized(&a, &c, &specs) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn numeric_string_variants_register_exact_match_and_qi_collision() {
        let train = vec![row_of("54", "1", "FD"), row_of("65", "0", "SC")];
        let reference = vec![row_of("54", "1", "FD"), row_of("70", "0", "FDC")];
        let synth_float = vec![row_of("54.0", "1.0", "FD"), row_of("65.000000", "0.0", "SC")];
        let cols = vec!["age".into(), "sex".into(), "grp".into()];
        let cfg = PrivacyAuditConfig {
            quasi_identifiers: vec!["age".into(), "sex".into()],
            exclude_derived_columns: vec![],
        };
        let rep = audit_empirical_privacy(&train, &reference, &synth_float, &cols, &cfg).unwrap();
        assert!((rep.exact_match_rate_core_train - 1.0).abs() < 1e-12);
        assert_eq!(rep.qi_collision_rate_train, Some(1.0));
        assert_eq!(rep.qi_collision_rate_real_ref_in_train, Some(0.5));
    }

    #[test]
    fn gower_distance_divides_by_comparable_non_jointly_missing_features() {
        let specs = vec![
            ColSpec::Categorical { name: "m1".into() },
            ColSpec::Categorical { name: "m2".into() },
            ColSpec::Categorical { name: "same".into() },
            ColSpec::Categorical { name: "diff".into() },
        ];
        let a = Row::from_pairs([("m1", "NA"), ("m2", "NA"), ("same", "FD"), ("diff", "A")]);
        let b = Row::from_pairs([("m1", "NA"), ("m2", "NA"), ("same", "FD"), ("diff", "B")]);
        // 2 jointly missing excluded -> 2 comparable features, 1 mismatch -> 0.5 (not 0.25).
        assert!((gower_distance_strict(&a, &b, &specs) - 0.5).abs() < 1e-12);
    }
}
