//! Continuous and categorical fidelity metrics, multiple-testing corrections,
//! extended downstream utility scoring, and small-cell count suppression.
//!
//! All computations operate strictly in memory on aggregate slices or [`Row`] collections.

use crate::{
    candidate::{token_is_missing, Row, UtilityBrierConfig},
    Error,
};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, StudentsT};
use std::collections::{BTreeMap, BTreeSet};

/// Exact one-dimensional empirical Wasserstein-1 (Earth Mover's) distance between two finite samples.
///
/// Computes `∫ |F_real(x) - F_synth(x)| dx` directly across the sorted union of observed values.
pub fn wasserstein_1d(real: &[f64], synthetic: &[f64]) -> Result<f64, Error> {
    let mut r: Vec<f64> = real.iter().copied().filter(|x| x.is_finite()).collect();
    let mut s: Vec<f64> = synthetic.iter().copied().filter(|x| x.is_finite()).collect();
    if r.is_empty() || s.is_empty() {
        return Err(Error::Input(
            "wasserstein_1d requires non-empty finite real and synthetic samples".into(),
        ));
    }
    r.sort_by(f64::total_cmp);
    s.sort_by(f64::total_cmp);

    let n_r = r.len() as f64;
    let n_s = s.len() as f64;
    let mut i = 0usize;
    let mut j = 0usize;
    let mut prev_x = r[0].min(s[0]);
    let mut area = 0.0_f64;

    while i < r.len() || j < s.len() {
        let next_x = match (r.get(i), s.get(j)) {
            (Some(&rv), Some(&sv)) => rv.min(sv),
            (Some(&rv), None) => rv,
            (None, Some(&sv)) => sv,
            (None, None) => break,
        };
        let cdf_r = i as f64 / n_r;
        let cdf_s = j as f64 / n_s;
        area += (cdf_r - cdf_s).abs() * (next_x - prev_x);
        while i < r.len() && r[i] == next_x {
            i += 1;
        }
        while j < s.len() && s[j] == next_x {
            j += 1;
        }
        prev_x = next_x;
    }
    Ok(area)
}

/// Standardized 1D Wasserstein-1 distance divided by a reference scale standard deviation.
///
/// When `scale_sd <= 1e-12`, returns `0.0` if both distributions are constant and equal (within
/// `1e-12`), otherwise returns the raw unscaled distance so non-zero shifts remain visible.
pub fn standardized_wasserstein_1d(
    real: &[f64],
    synthetic: &[f64],
    scale_sd: f64,
) -> Result<f64, Error> {
    let raw = wasserstein_1d(real, synthetic)?;
    if scale_sd.is_finite() && scale_sd > 1e-12 {
        Ok(raw / scale_sd)
    } else if raw <= 1e-12 {
        Ok(0.0)
    } else {
        Ok(raw)
    }
}

fn sq_euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Canonicalize a cell token across string/integer/float representations so `"54"`, `"54.0"`,
/// and `"54.000000"` map identically to `"NUM:54"`, and missing tokens map to `"MISSING:NA"`.
pub fn canonicalize_cell_token(raw: &str) -> String {
    let t = raw.trim();
    if token_is_missing(t) {
        return "MISSING:NA".to_string();
    }
    if let Ok(v) = t.parse::<f64>() {
        if v.is_finite() {
            let v_norm = if v == 0.0 { 0.0 } else { v };
            let rounded = (v_norm * 1e6).round() / 1e6;
            if rounded.abs() < (i64::MAX as f64 / 2.0) && (rounded - rounded.round()).abs() <= 1e-9
            {
                return format!("NUM:{}", rounded.round() as i64);
            }
            let s = format!("{rounded:.6}");
            let trimmed = s.trim_end_matches('0').trim_end_matches('.');
            return format!("NUM:{trimmed}");
        }
    }
    format!("OBS:{t}")
}

/// Deterministic balanced sample of up to `max_per_side` rows from each cohort for RBF MMD
/// median-heuristic bandwidth estimation, preventing `synthetic` exclusion when `real.len() >= 160`.
fn median_heuristic_bandwidth(real: &[Vec<f64>], synthetic: &[Vec<f64>]) -> f64 {
    let max_per_side = 80usize;
    let mut pooled: Vec<&[f64]> = Vec::with_capacity(max_per_side * 2);
    fn push_balanced<'a>(slice: &'a [Vec<f64>], max_per_side: usize, out: &mut Vec<&'a [f64]>) {
        if slice.len() <= max_per_side {
            for v in slice {
                out.push(v.as_slice());
            }
        } else {
            for k in 0..max_per_side {
                let idx = k * (slice.len() - 1) / (max_per_side - 1);
                out.push(slice[idx].as_slice());
            }
        }
    }
    push_balanced(real, max_per_side, &mut pooled);
    push_balanced(synthetic, max_per_side, &mut pooled);
    let mut dists = Vec::new();
    for i in 0..pooled.len() {
        for j in (i + 1)..pooled.len() {
            let d = sq_euclidean(pooled[i], pooled[j]).sqrt();
            if d > 0.0 && d.is_finite() {
                dists.push(d);
            }
        }
    }
    if dists.is_empty() {
        return 1.0;
    }
    dists.sort_by(f64::total_cmp);
    let mid = dists.len() / 2;
    if dists.len() % 2 == 1 {
        dists[mid]
    } else {
        0.5 * (dists[mid - 1] + dists[mid])
    }
}

/// Unbiased multi-scale RBF-kernel Maximum Mean Discrepancy squared (`MMD^2`).
///
/// Averages unbiased U-statistic `MMD^2` across three median-heuristic bandwidth multipliers
/// `[0.5h, h, 2.0h]`. Because this is an unbiased U-statistic estimator, small negative values
/// near zero can occur under finite-sample null equivalence.
/// Returns an error if either sample has fewer than 2 rows or mismatched dimensions.
pub fn rbf_mmd_squared(real: &[Vec<f64>], synthetic: &[Vec<f64>]) -> Result<f64, Error> {
    if real.len() < 2 || synthetic.len() < 2 {
        return Err(Error::Input(
            "rbf_mmd_squared requires at least 2 real and 2 synthetic vectors".into(),
        ));
    }
    let dim = real[0].len();
    if dim == 0
        || real.iter().any(|v| v.len() != dim || v.iter().any(|x| !x.is_finite()))
        || synthetic
            .iter()
            .any(|v| v.len() != dim || v.iter().any(|x| !x.is_finite()))
    {
        return Err(Error::Input(
            "rbf_mmd_squared requires non-empty equal-length finite vectors".into(),
        ));
    }

    let h = median_heuristic_bandwidth(real, synthetic);
    let scales = [0.5 * h, h, 2.0 * h];
    let n = real.len() as f64;
    let m = synthetic.len() as f64;

    let mut total_mmd2 = 0.0_f64;
    for sigma in scales {
        let gamma = 1.0 / (2.0 * sigma * sigma).max(1e-12);
        let mut k_xx = 0.0;
        for i in 0..real.len() {
            for j in (i + 1)..real.len() {
                k_xx += (-gamma * sq_euclidean(&real[i], &real[j])).exp();
            }
        }
        let mut k_yy = 0.0;
        for i in 0..synthetic.len() {
            for j in (i + 1)..synthetic.len() {
                k_yy += (-gamma * sq_euclidean(&synthetic[i], &synthetic[j])).exp();
            }
        }
        let mut k_xy = 0.0;
        for rv in real {
            for sv in synthetic {
                k_xy += (-gamma * sq_euclidean(rv, sv)).exp();
            }
        }
        let term_x = 2.0 * k_xx / (n * (n - 1.0));
        let term_y = 2.0 * k_yy / (m * (m - 1.0));
        let term_xy = 2.0 * k_xy / (n * m);
        total_mmd2 += term_x + term_y - term_xy;
    }
    Ok(total_mmd2 / scales.len() as f64)
}

/// Pairwise-complete correlation matrix discrepancy summary (Pearson and Spearman).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CorrelationMatrixError {
    pub pearson_mae: Option<f64>,
    pub pearson_frobenius: Option<f64>,
    pub spearman_mae: Option<f64>,
    pub spearman_frobenius: Option<f64>,
    pub n_pairs: usize,
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let n = xs.len();
    if n < 3 || n != ys.len() {
        return None;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return None;
    }
    Some((num / denom).clamp(-1.0, 1.0))
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut ranks = vec![0.0_f64; values.len()];
    let mut pos = 0;
    while pos < idx.len() {
        let mut end = pos + 1;
        while end < idx.len() && values[idx[end]] == values[idx[pos]] {
            end += 1;
        }
        let avg = 0.5 * ((pos + 1) + end) as f64;
        for &orig in &idx[pos..end] {
            ranks[orig] = avg;
        }
        pos = end;
    }
    ranks
}

fn spearman_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 3 || xs.len() != ys.len() {
        return None;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_corr(&rx, &ry)
}

fn extract_paired_finite(rows: &[Row], col_a: &str, col_b: &str) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for row in rows {
        let ra = row.get(col_a).unwrap_or("").trim();
        let rb = row.get(col_b).unwrap_or("").trim();
        if token_is_missing(ra) || token_is_missing(rb) {
            continue;
        }
        if let (Ok(a), Ok(b)) = (ra.parse::<f64>(), rb.parse::<f64>()) {
            if a.is_finite() && b.is_finite() {
                xs.push(a);
                ys.push(b);
            }
        }
    }
    (xs, ys)
}

/// Compute pairwise-complete Pearson and Spearman correlation-matrix discrepancies across
/// all pairs of `numeric_cols` having >= 3 jointly observed finite rows and non-zero variance
/// in both real and synthetic cohorts.
pub fn compute_correlation_matrix_error(
    real_rows: &[Row],
    synth_rows: &[Row],
    numeric_cols: &[String],
) -> CorrelationMatrixError {
    let mut p_diffs = Vec::new();
    let mut s_diffs = Vec::new();
    for i in 0..numeric_cols.len() {
        for j in (i + 1)..numeric_cols.len() {
            let (rx, ry) = extract_paired_finite(real_rows, &numeric_cols[i], &numeric_cols[j]);
            let (sx, sy) = extract_paired_finite(synth_rows, &numeric_cols[i], &numeric_cols[j]);
            if let (Some(pr), Some(ps)) = (pearson_corr(&rx, &ry), pearson_corr(&sx, &sy)) {
                p_diffs.push(pr - ps);
            }
            if let (Some(sr), Some(ss)) = (spearman_corr(&rx, &ry), spearman_corr(&sx, &sy)) {
                s_diffs.push(sr - ss);
            }
        }
    }
    let summarize = |diffs: &[f64]| -> (Option<f64>, Option<f64>) {
        if diffs.is_empty() {
            return (None, None);
        }
        let mae = diffs.iter().map(|d| d.abs()).sum::<f64>() / diffs.len() as f64;
        // Upper + lower triangle symmetry -> factor of 2 inside Frobenius norm.
        let frob = (2.0 * diffs.iter().map(|d| d * d).sum::<f64>()).sqrt();
        (Some(mae), Some(frob))
    };
    let (pearson_mae, pearson_frobenius) = summarize(&p_diffs);
    let (spearman_mae, spearman_frobenius) = summarize(&s_diffs);
    CorrelationMatrixError {
        pearson_mae,
        pearson_frobenius,
        spearman_mae,
        spearman_frobenius,
        n_pairs: p_diffs.len().max(s_diffs.len()),
    }
}

/// Categorical Total Variation Distance (`[0, 1]`) and base-2 Jensen-Shannon Divergence (`[0, 1]`).
///
/// Blank tokens and ASCII case-insensitive `"NA"` collapse into an explicit `"MISSING:NA"` level
/// so missingness proportions are audited explicitly rather than silently dropped.
pub fn categorical_tvd_and_jsd(real_tokens: &[String], synth_tokens: &[String]) -> (f64, f64) {
    if real_tokens.is_empty() || synth_tokens.is_empty() {
        return (0.0, 0.0);
    }
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for t in real_tokens {
        counts.entry(canonicalize_cell_token(t)).or_default().0 += 1;
    }
    for t in synth_tokens {
        counts.entry(canonicalize_cell_token(t)).or_default().1 += 1;
    }
    let nr = real_tokens.len() as f64;
    let ns = synth_tokens.len() as f64;
    let mut tvd = 0.0;
    let mut jsd = 0.0;
    for &(cr, cs) in counts.values() {
        let p = cr as f64 / nr;
        let q = cs as f64 / ns;
        let m = 0.5 * (p + q);
        tvd += (p - q).abs();
        if p > 0.0 {
            jsd += 0.5 * p * (p / m).log2();
        }
        if q > 0.0 {
            jsd += 0.5 * q * (q / m).log2();
        }
    }
    (0.5 * tvd, jsd.clamp(0.0, 1.0))
}

/// Exact step-up Benjamini-Hochberg false discovery rate (FDR) adjusted q-values.
///
/// Non-finite p-values remain `NaN` and are excluded from the rank count `m`.
pub fn benjamini_hochberg_fdr(p_values: &[f64]) -> Vec<f64> {
    let mut finite_idx: Vec<usize> = p_values
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_finite())
        .map(|(i, _)| i)
        .collect();
    let mut adjusted = vec![f64::NAN; p_values.len()];
    let m = finite_idx.len();
    if m == 0 {
        return adjusted;
    }
    finite_idx.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));

    let mut running_min = 1.0_f64;
    for rev in (0..m).rev() {
        let idx = finite_idx[rev];
        let rank = (rev + 1) as f64;
        let raw_q = p_values[idx].clamp(0.0, 1.0) * (m as f64) / rank;
        running_min = running_min.min(raw_q).clamp(0.0, 1.0);
        adjusted[idx] = running_min;
    }
    adjusted
}

/// Exact tie-aware Mann-Whitney U ROC-AUC (`None` if fewer than 2 classes are present).
pub fn compute_roc_auc(y_true: &[u8], y_score: &[f64]) -> Option<f64> {
    if y_true.len() != y_score.len() || y_true.is_empty() {
        return None;
    }
    let n_pos = y_true.iter().filter(|&&y| y == 1).count();
    let n_neg = y_true.iter().filter(|&&y| y == 0).count();
    if n_pos == 0 || n_neg == 0 || n_pos + n_neg != y_true.len() {
        return None;
    }
    let ranks = average_ranks(y_score);
    let rank_sum_pos: f64 = y_true
        .iter()
        .zip(ranks.iter())
        .filter(|(&y, _)| y == 1)
        .map(|(_, &r)| r)
        .sum();
    let u = rank_sum_pos - (n_pos as f64 * (n_pos as f64 + 1.0) * 0.5);
    Some((u / (n_pos as f64 * n_neg as f64)).clamp(0.0, 1.0))
}

/// Extended downstream predictive utility metrics comparing TRTR (`real_*`) and TSTR (`synth_*`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExtendedUtilityMetrics {
    pub task_name: String,
    pub real_brier: Option<f64>,
    pub synth_brier: Option<f64>,
    pub real_log_loss: Option<f64>,
    pub synth_log_loss: Option<f64>,
    pub real_auc: Option<f64>,
    pub synth_auc: Option<f64>,
    pub train_labeled: usize,
    pub synth_labeled: usize,
    pub synth_total: usize,
    pub ref_labeled: usize,
    pub ref_unlabeled: usize,
    pub ref_positive_count: usize,
    pub ref_negative_count: usize,
}

fn score_utility_model(
    fit_rows: &[Row],
    ref_rows: &[Row],
    task: &UtilityBrierConfig,
) -> (usize, usize, Option<f64>, Option<f64>, Option<f64>) {
    let label_of = |row: &Row| -> Option<u8> {
        let raw = row.get(&task.target).unwrap_or("").trim();
        if token_is_missing(raw) {
            return None;
        }
        if task.positive_values.iter().any(|p| p.trim() == raw) {
            Some(1)
        } else if task.negative_values.iter().any(|n| n.trim() == raw) {
            Some(0)
        } else {
            None
        }
    };
    let predictor_key = |row: &Row| -> Vec<String> {
        std::iter::once(&task.predictor)
            .chain(task.additional_predictors.iter())
            .map(|p| {
                let raw = row.get(p).unwrap_or("").trim();
                if token_is_missing(raw) {
                    "MISSING:NA".to_string()
                } else {
                    format!("OBS:{raw}")
                }
            })
            .collect()
    };

    let mut state_counts: BTreeMap<Vec<String>, (usize, usize)> = BTreeMap::new();
    let mut total_labeled = 0usize;
    let mut total_positive = 0usize;
    for row in fit_rows {
        if let Some(y) = label_of(row) {
            let entry = state_counts.entry(predictor_key(row)).or_default();
            entry.0 += 1;
            entry.1 += usize::from(y);
            total_labeled += 1;
            total_positive += usize::from(y);
        }
    }

    let mut y_true = Vec::new();
    let mut y_prob = Vec::new();
    for row in ref_rows {
        if let Some(y) = label_of(row) {
            let (count, positives) = state_counts
                .get(&predictor_key(row))
                .copied()
                .unwrap_or((total_labeled, total_positive));
            let prob = (positives as f64 + task.alpha) / (count as f64 + 2.0 * task.alpha);
            y_true.push(y);
            y_prob.push(prob);
        }
    }

    let ref_labeled = y_true.len();
    if total_labeled == 0 || ref_labeled == 0 {
        return (total_labeled, ref_labeled, None, None, None);
    }

    let brier = y_true
        .iter()
        .zip(y_prob.iter())
        .map(|(&y, &p)| (p - f64::from(y)).powi(2))
        .sum::<f64>()
        / ref_labeled as f64;
    let eps = 1e-12_f64;
    let log_loss = -y_true
        .iter()
        .zip(y_prob.iter())
        .map(|(&y, &p)| {
            let pc = p.clamp(eps, 1.0 - eps);
            if y == 1 {
                pc.ln()
            } else {
                (1.0 - pc).ln()
            }
        })
        .sum::<f64>()
        / ref_labeled as f64;
    let auc = compute_roc_auc(&y_true, &y_prob);
    (total_labeled, ref_labeled, Some(brier), Some(log_loss), auc)
}

/// Evaluate TRTR (`train_rows -> ref_rows`) and TSTR (`synth_rows -> ref_rows`) Brier, log-loss,
/// and ROC-AUC on `task` using the discrete Laplace-smoothed lookup model (sensitivity baseline),
/// strictly excluding missing outcome labels without imputation.
pub fn compute_extended_utility(
    train_rows: &[Row],
    synth_rows: &[Row],
    ref_rows: &[Row],
    task: &UtilityBrierConfig,
) -> ExtendedUtilityMetrics {
    let (train_labeled, ref_labeled, real_brier, real_log_loss, real_auc) =
        score_utility_model(train_rows, ref_rows, task);
    let (synth_labeled, _, synth_brier, synth_log_loss, synth_auc) =
        score_utility_model(synth_rows, ref_rows, task);
    let (ref_pos, ref_neg) = count_ref_classes(ref_rows, task);
    ExtendedUtilityMetrics {
        task_name: task.task_name.clone(),
        real_brier,
        synth_brier,
        real_log_loss,
        synth_log_loss,
        real_auc,
        synth_auc,
        train_labeled,
        synth_labeled,
        synth_total: synth_rows.len(),
        ref_labeled,
        ref_unlabeled: ref_rows.len().saturating_sub(ref_labeled),
        ref_positive_count: ref_pos,
        ref_negative_count: ref_neg,
    }
}

fn label_of_task(row: &Row, task: &UtilityBrierConfig) -> Option<u8> {
    let raw = row.get(&task.target).unwrap_or("").trim();
    if token_is_missing(raw) {
        return None;
    }
    if task.positive_values.iter().any(|p| p.trim() == raw) {
        Some(1)
    } else if task.negative_values.iter().any(|n| n.trim() == raw) {
        Some(0)
    } else {
        None
    }
}

fn count_ref_classes(ref_rows: &[Row], task: &UtilityBrierConfig) -> (usize, usize) {
    let mut pos = 0usize;
    let mut neg = 0usize;
    for r in ref_rows {
        match label_of_task(r, task) {
            Some(1) => pos += 1,
            Some(0) => neg += 1,
            _ => {}
        }
    }
    (pos, neg)
}

fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut pivot_row = i;
        let mut pivot_val = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            let v = row[i].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if pivot_val < 1e-14 || !pivot_val.is_finite() {
            return None;
        }
        a.swap(i, pivot_row);
        b.swap(i, pivot_row);
        let diag = a[i][i];
        for r in (i + 1)..n {
            let factor = a[r][i] / diag;
            a[r][i] = 0.0;
            let pivot_row_vals = a[i].clone();
            for (c, &pv) in pivot_row_vals.iter().enumerate().skip(i + 1) {
                a[r][c] -= factor * pv;
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        let val = sum / a[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn score_multivariable_lr_model(
    fit_rows: &[Row],
    ref_rows: &[Row],
    task: &UtilityBrierConfig,
) -> (usize, usize, Option<f64>, Option<f64>, Option<f64>) {
    let predictors: Vec<String> = if task.lr_predictors.is_empty() {
        std::iter::once(&task.predictor)
            .chain(task.additional_predictors.iter())
            .cloned()
            .collect()
    } else {
        task.lr_predictors.clone()
    };

    let mut fit_labeled_rows = Vec::new();
    let mut y_fit = Vec::new();
    for r in fit_rows {
        if let Some(y) = label_of_task(r, task) {
            fit_labeled_rows.push(r);
            y_fit.push(f64::from(y));
        }
    }
    let mut ref_labeled_rows = Vec::new();
    let mut y_ref = Vec::new();
    for r in ref_rows {
        if let Some(y) = label_of_task(r, task) {
            ref_labeled_rows.push(r);
            y_ref.push(y);
        }
    }
    let n_fit = fit_labeled_rows.len();
    let n_ref = ref_labeled_rows.len();
    if n_fit < 2 || n_ref == 0 {
        return (n_fit, n_ref, None, None, None);
    }

    // Handle degenerate single-class fit_rows by returning Laplace-smoothed constant prior.
    let n_pos_fit = y_fit.iter().filter(|&&y| y > 0.5).count();
    if n_pos_fit == 0 || n_pos_fit == n_fit {
        let prob = (n_pos_fit as f64 + task.alpha) / (n_fit as f64 + 2.0 * task.alpha);
        let brier = y_ref
            .iter()
            .map(|&y| (prob - f64::from(y)).powi(2))
            .sum::<f64>()
            / n_ref as f64;
        let eps = 1e-12_f64;
        let pc = prob.clamp(eps, 1.0 - eps);
        let log_loss = -y_ref
            .iter()
            .map(|&y| if y == 1 { pc.ln() } else { (1.0 - pc).ln() })
            .sum::<f64>()
            / n_ref as f64;
        let probs = vec![prob; n_ref];
        return (n_fit, n_ref, Some(brier), Some(log_loss), compute_roc_auc(&y_ref, &probs));
    }

    // Build feature encoders strictly from fit_labeled_rows (zero leakage from ref_rows).
    enum EncSpec {
        Numeric { col: String, mean: f64, sd: f64, add_missing_ind: bool },
        Categorical { col: String, non_ref_levels: Vec<String> },
    }
    let mut encoders = Vec::new();
    for col in &predictors {
        let mut all_num = true;
        let mut vals = Vec::new();
        let mut any_missing = false;
        let mut distinct_num = BTreeSet::new();
        for r in &fit_labeled_rows {
            let raw = r.get(col).unwrap_or("").trim();
            if token_is_missing(raw) {
                any_missing = true;
                continue;
            }
            match raw.parse::<f64>() {
                Ok(v) if v.is_finite() => {
                    vals.push(v);
                    if distinct_num.len() <= 3 {
                        distinct_num.insert(canonicalize_cell_token(raw));
                    }
                }
                _ => {
                    all_num = false;
                    break;
                }
            }
        }
        if all_num && distinct_num.len() > 2 && !vals.is_empty() {
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = if vals.len() < 2 {
                1.0
            } else {
                let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
                let s = var.sqrt();
                if s > 1e-9 { s } else { 1.0 }
            };
            encoders.push(EncSpec::Numeric {
                col: col.clone(),
                mean,
                sd,
                add_missing_ind: any_missing,
            });
        } else {
            let mut levels = BTreeSet::new();
            for r in &fit_labeled_rows {
                levels.insert(canonicalize_cell_token(r.get(col).unwrap_or("")));
            }
            if levels.len() > 1 {
                let non_ref_levels: Vec<String> = levels.into_iter().skip(1).collect();
                encoders.push(EncSpec::Categorical {
                    col: col.clone(),
                    non_ref_levels,
                });
            }
        }
    }

    let encode_row = |row: &Row| -> Vec<f64> {
        let mut x = vec![1.0_f64]; // unpenalized intercept
        for enc in &encoders {
            match enc {
                EncSpec::Numeric { col, mean, sd, add_missing_ind } => {
                    let raw = row.get(col).unwrap_or("").trim();
                    let parsed = (!token_is_missing(raw))
                        .then(|| raw.parse::<f64>().ok())
                        .flatten()
                        .filter(|v| v.is_finite());
                    match parsed {
                        Some(v) => {
                            x.push(((v - mean) / sd).clamp(-10.0, 10.0));
                            if *add_missing_ind {
                                x.push(0.0);
                            }
                        }
                        None => {
                            x.push(0.0);
                            if *add_missing_ind {
                                x.push(1.0);
                            }
                        }
                    }
                }
                EncSpec::Categorical { col, non_ref_levels } => {
                    let tok = canonicalize_cell_token(row.get(col).unwrap_or(""));
                    for lvl in non_ref_levels {
                        x.push(if tok == *lvl { 1.0 } else { 0.0 });
                    }
                }
            }
        }
        x
    };

    let x_fit: Vec<Vec<f64>> = fit_labeled_rows.iter().map(|r| encode_row(r)).collect();
    let x_ref: Vec<Vec<f64>> = ref_labeled_rows.iter().map(|r| encode_row(r)).collect();
    let p = x_fit[0].len();
    let lambda = task.l2_lambda.max(1e-4);
    let nf = n_fit as f64;

    let objective = |w: &[f64]| -> f64 {
        let mut loss = 0.0_f64;
        for (xi, &yi) in x_fit.iter().zip(y_fit.iter()) {
            let z: f64 = xi.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let softplus = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            };
            loss += softplus - yi * z;
        }
        let reg: f64 = w.iter().skip(1).map(|wi| wi * wi).sum();
        loss / nf + 0.5 * (lambda / nf) * reg
    };

    let mut w = vec![0.0_f64; p];
    // Initialize intercept at empirical log-odds.
    let p0 = ((n_pos_fit as f64) + 0.5) / (nf + 1.0);
    w[0] = (p0 / (1.0 - p0)).ln();

    for _iter in 0..50 {
        let mut grad = vec![0.0_f64; p];
        let mut hess = vec![vec![0.0_f64; p]; p];
        for (xi, &yi) in x_fit.iter().zip(y_fit.iter()) {
            let z: f64 = xi.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let prob = sigmoid(z);
            let diff = prob - yi;
            let wt = (prob * (1.0 - prob)).max(1e-8);
            for j in 0..p {
                grad[j] += xi[j] * diff;
                let xj_wt = xi[j] * wt;
                for k in j..p {
                    hess[j][k] += xj_wt * xi[k];
                }
            }
        }
        for j in 0..p {
            grad[j] /= nf;
            for (k, &hjk) in hess[j].clone().iter().enumerate().skip(j) {
                let scaled = hjk / nf;
                hess[j][k] = scaled;
                hess[k][j] = scaled;
            }
            if j == 0 {
                hess[0][0] += 1e-8;
            } else {
                grad[j] += (lambda / nf) * w[j];
                hess[j][j] += lambda / nf;
            }
        }
        let neg_grad: Vec<f64> = grad.iter().map(|g| -g).collect();
        let Some(step) = solve_linear_system(hess, neg_grad) else {
            break;
        };
        let step_norm = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        if !step_norm.is_finite() || step_norm < 1e-8 {
            break;
        }
        let cur_obj = objective(&w);
        let dir_deriv: f64 = grad.iter().zip(step.iter()).map(|(g, s)| g * s).sum();
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        while alpha >= 1e-6 {
            let cand: Vec<f64> = w.iter().zip(step.iter()).map(|(wi, si)| wi + alpha * si).collect();
            let cand_obj = objective(&cand);
            if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-4 * alpha * dir_deriv {
                w = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let y_prob: Vec<f64> = x_ref
        .iter()
        .map(|xi| sigmoid(xi.iter().zip(w.iter()).map(|(a, b)| a * b).sum()))
        .collect();
    let brier = y_ref
        .iter()
        .zip(y_prob.iter())
        .map(|(&y, &pr)| (pr - f64::from(y)).powi(2))
        .sum::<f64>()
        / n_ref as f64;
    let eps = 1e-12_f64;
    let log_loss = -y_ref
        .iter()
        .zip(y_prob.iter())
        .map(|(&y, &pr)| {
            let pc = pr.clamp(eps, 1.0 - eps);
            if y == 1 { pc.ln() } else { (1.0 - pc).ln() }
        })
        .sum::<f64>()
        / n_ref as f64;
    let auc = compute_roc_auc(&y_ref, &y_prob);
    (n_fit, n_ref, Some(brier), Some(log_loss), auc)
}

/// Evaluate TRTR (`train_rows -> ref_rows`) and TSTR (`synth_rows -> ref_rows`) using
/// multivariable L2-regularized logistic regression (standardized numeric + missingness
/// indicators + one-hot categorical predictors fit strictly inside each training cohort).
pub fn compute_multivariable_lr_utility(
    train_rows: &[Row],
    synth_rows: &[Row],
    ref_rows: &[Row],
    task: &UtilityBrierConfig,
) -> ExtendedUtilityMetrics {
    let (train_labeled, ref_labeled, real_brier, real_log_loss, real_auc) =
        score_multivariable_lr_model(train_rows, ref_rows, task);
    let (synth_labeled, _, synth_brier, synth_log_loss, synth_auc) =
        score_multivariable_lr_model(synth_rows, ref_rows, task);
    let (ref_pos, ref_neg) = count_ref_classes(ref_rows, task);
    ExtendedUtilityMetrics {
        task_name: task.task_name.clone(),
        real_brier,
        synth_brier,
        real_log_loss,
        synth_log_loss,
        real_auc,
        synth_auc,
        train_labeled,
        synth_labeled,
        synth_total: synth_rows.len(),
        ref_labeled,
        ref_unlabeled: ref_rows.len().saturating_sub(ref_labeled),
        ref_positive_count: ref_pos,
        ref_negative_count: ref_neg,
    }
}

/// Summary statistics with two-sided 95% t-interval (Nadeau-Bengio corrected when
/// `test_to_train_ratio > 0`) plus median and IQR across repeated outer splits.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SummaryCi95 {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub se_nb: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub median: f64,
    pub iqr_low: f64,
    pub iqr_high: f64,
}

fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute summary statistics with standard Student-t 95% CI (for independent observations).
pub fn summarize_ci95(values: &[f64]) -> Option<SummaryCi95> {
    summarize_ci95_resampled(values, 0.0)
}

/// Compute summary statistics with Nadeau-Bengio (2003) resampling-corrected 95% Student-t CI:
/// `SE_NB = s * sqrt(1/K + n_test/n_train)` with `df = K - 1`.
pub fn summarize_ci95_resampled(values: &[f64], test_to_train_ratio: f64) -> Option<SummaryCi95> {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let n = vals.len();
    if n == 0 {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mean = vals.iter().sum::<f64>() / n as f64;
    let median = sorted_percentile(&vals, 0.50);
    let iqr_low = sorted_percentile(&vals, 0.25);
    let iqr_high = sorted_percentile(&vals, 0.75);
    if n == 1 {
        return Some(SummaryCi95 {
            n,
            mean,
            sd: 0.0,
            se_nb: 0.0,
            ci95_low: mean,
            ci95_high: mean,
            median,
            iqr_low,
            iqr_high,
        });
    }
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let sd = var.sqrt();
    let t_crit = StudentsT::new(0.0, 1.0, (n - 1) as f64)
        .map(|dist| dist.inverse_cdf(0.975))
        .unwrap_or(1.959_963_984_540_054);
    let se_nb = sd * (1.0 / (n as f64) + test_to_train_ratio.max(0.0)).sqrt();
    let half = t_crit * se_nb;
    Some(SummaryCi95 {
        n,
        mean,
        sd,
        se_nb,
        ci95_low: mean - half,
        ci95_high: mean + half,
        median,
        iqr_low,
        iqr_high,
    })
}

/// Paired repeated-split contrast (`candidate - baseline`) with Nadeau-Bengio (2003) SE and CI.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PairedContrastSummary {
    pub n_pairs: usize,
    pub mean_diff: f64,
    pub sd_diff: f64,
    pub se_nb: f64,
    pub ci95_nb_low: f64,
    pub ci95_nb_high: f64,
    pub n_negative: usize,
    pub n_positive: usize,
    pub nb_t_stat: Option<f64>,
    pub nb_p_value: Option<f64>,
}

/// Compute Nadeau-Bengio paired contrast (`cand[k] - baseline[k]`) across matched splits.
pub fn summarize_paired_contrast(
    cand_vals: &[f64],
    baseline_vals: &[f64],
    test_to_train_ratio: f64,
) -> Option<PairedContrastSummary> {
    let diffs: Vec<f64> = cand_vals
        .iter()
        .zip(baseline_vals.iter())
        .filter_map(|(&c, &b)| (c.is_finite() && b.is_finite()).then_some(c - b))
        .collect();
    let n = diffs.len();
    if n == 0 {
        return None;
    }
    let mean_diff = diffs.iter().sum::<f64>() / n as f64;
    let n_negative = diffs.iter().filter(|&&d| d < -1e-12).count();
    let n_positive = diffs.iter().filter(|&&d| d > 1e-12).count();
    if n == 1 {
        return Some(PairedContrastSummary {
            n_pairs: n,
            mean_diff,
            sd_diff: 0.0,
            se_nb: 0.0,
            ci95_nb_low: mean_diff,
            ci95_nb_high: mean_diff,
            n_negative,
            n_positive,
            nb_t_stat: None,
            nb_p_value: None,
        });
    }
    let var = diffs.iter().map(|d| (d - mean_diff).powi(2)).sum::<f64>() / (n - 1) as f64;
    let sd_diff = var.sqrt();
    let se_nb = sd_diff * (1.0 / (n as f64) + test_to_train_ratio.max(0.0)).sqrt();
    let dist = StudentsT::new(0.0, 1.0, (n - 1) as f64).ok()?;
    let t_crit = dist.inverse_cdf(0.975);
    let half = t_crit * se_nb;
    let (nb_t_stat, nb_p_value) = if se_nb > 1e-12 {
        let t = mean_diff / se_nb;
        let p = (2.0 * (1.0 - dist.cdf(t.abs()))).clamp(0.0, 1.0);
        (Some(t), Some(p))
    } else {
        (None, Some(if mean_diff.abs() <= 1e-12 { 1.0 } else { 0.0 }))
    };
    Some(PairedContrastSummary {
        n_pairs: n,
        mean_diff,
        sd_diff,
        se_nb,
        ci95_nb_low: mean_diff - half,
        ci95_nb_high: mean_diff + half,
        n_negative,
        n_positive,
        nb_t_stat,
        nb_p_value,
    })
}

/// Denominator map with cells strictly below `min_count_suppression` masked as `None`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SuppressedCounts {
    pub min_count_suppression: usize,
    pub suppressed_count: usize,
    pub counts: BTreeMap<String, Option<usize>>,
}

/// Suppress small denominator counts (`< min_count`) to prevent small-cell disclosure in manifests.
pub fn suppress_small_counts(raw: &BTreeMap<String, usize>, min_count: usize) -> SuppressedCounts {
    let mut suppressed_count = 0usize;
    let mut counts = BTreeMap::new();
    for (k, &v) in raw {
        if v < min_count {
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

/// Partition schema columns into continuous numeric and categorical (including binary `<= 2`
/// distinct-value numeric columns such as `0`/`1` `sex`) using non-missing tokens in `rows`.
pub fn infer_numeric_and_categorical_cols(
    rows: &[Row],
    variables: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut numeric = Vec::new();
    let mut categorical = Vec::new();
    for var in variables {
        let mut saw_obs = false;
        let mut all_num = true;
        let mut distinct = BTreeSet::new();
        for row in rows {
            let raw = row.get(var).unwrap_or("").trim();
            if token_is_missing(raw) {
                continue;
            }
            saw_obs = true;
            if !raw.parse::<f64>().is_ok_and(f64::is_finite) {
                all_num = false;
                break;
            }
            if distinct.len() <= 3 {
                distinct.insert(canonicalize_cell_token(raw));
            }
        }
        if saw_obs && all_num && distinct.len() > 2 {
            numeric.push(var.clone());
        } else {
            categorical.push(var.clone());
        }
    }
    (numeric, categorical)
}

/// Build standardized numeric + binary missingness-indicator feature vectors for RBF MMD.
///
/// Missing continuous entries are set to `0.0` (the training mean after z-scoring) and flagged
/// explicitly in a companion `1.0`/`0.0` indicator dimension so missingness shift is captured.
pub fn build_mmd_feature_matrices(
    train_rows: &[Row],
    real_rows: &[Row],
    synth_rows: &[Row],
    numeric_cols: &[String],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut means = Vec::with_capacity(numeric_cols.len());
    let mut sds = Vec::with_capacity(numeric_cols.len());
    let mut has_missing = Vec::with_capacity(numeric_cols.len());
    let mut seen_missing: BTreeSet<String> = BTreeSet::new();

    for col in numeric_cols {
        let mut vals = Vec::new();
        for row in train_rows {
            let raw = row.get(col).unwrap_or("").trim();
            if token_is_missing(raw) {
                seen_missing.insert(col.clone());
            } else if let Ok(v) = raw.parse::<f64>() {
                if v.is_finite() {
                    vals.push(v);
                }
            }
        }
        for row in real_rows.iter().chain(synth_rows.iter()) {
            if token_is_missing(row.get(col).unwrap_or("").trim()) {
                seen_missing.insert(col.clone());
                break;
            }
        }
        let mean = if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        };
        let sd = if vals.len() < 2 {
            1.0
        } else {
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
            let s = var.sqrt();
            if s > 1e-12 { s } else { 1.0 }
        };
        means.push(mean);
        sds.push(sd);
        has_missing.push(seen_missing.contains(col));
    }

    let encode = |rows: &[Row]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|row| {
                let mut vec = Vec::with_capacity(numeric_cols.len() * 2);
                for (i, col) in numeric_cols.iter().enumerate() {
                    let raw = row.get(col).unwrap_or("").trim();
                    let parsed = (!token_is_missing(raw))
                        .then(|| raw.parse::<f64>().ok())
                        .flatten()
                        .filter(|v| v.is_finite());
                    match parsed {
                        Some(v) => {
                            vec.push((v - means[i]) / sds[i]);
                            if has_missing[i] {
                                vec.push(0.0);
                            }
                        }
                        None => {
                            vec.push(0.0);
                            if has_missing[i] {
                                vec.push(1.0);
                            }
                        }
                    }
                }
                vec
            })
            .collect()
    };

    (encode(real_rows), encode(synth_rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasserstein_1d_exact_shift_and_identity() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![3.0, 4.0, 5.0, 6.0];
        assert!((wasserstein_1d(&a, &a).unwrap()).abs() < 1e-12);
        assert!((wasserstein_1d(&a, &b).unwrap() - 2.0).abs() < 1e-12);
        assert!((standardized_wasserstein_1d(&a, &b, 2.0).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rbf_mmd_separates_shifted_distributions() {
        let real: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64 * 0.1, 0.0]).collect();
        let same = real.clone();
        let shifted: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64 * 0.1 + 5.0, 5.0]).collect();
        let mmd_same = rbf_mmd_squared(&real, &same).unwrap();
        let mmd_shift = rbf_mmd_squared(&real, &shifted).unwrap();
        assert!(mmd_same < 0.05, "expected near-zero mmd, got {mmd_same}");
        assert!(mmd_shift > 0.5, "expected large mmd for shift, got {mmd_shift}");
    }

    #[test]
    fn categorical_tvd_and_jsd_handle_na_and_bounds() {
        let r = vec!["A".into(), "A".into(), "NA".into(), "".into()];
        let s = vec!["A".into(), "B".into(), "NA".into(), "NA".into()];
        let (tvd, jsd) = categorical_tvd_and_jsd(&r, &s);
        assert!((tvd - 0.25).abs() < 1e-12);
        assert!(jsd > 0.0 && jsd <= 1.0);
        let (tvd0, jsd0) = categorical_tvd_and_jsd(&r, &r);
        assert!(tvd0.abs() < 1e-12 && jsd0.abs() < 1e-12);
    }

    #[test]
    fn bh_fdr_matches_reference_step_up() {
        let p = vec![0.01, 0.04, 0.03, 0.20];
        let q = benjamini_hochberg_fdr(&p);
        assert!((q[0] - 0.04).abs() < 1e-12);
        assert!((q[1] - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert!((q[2] - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert!((q[3] - 0.20).abs() < 1e-12);
    }

    #[test]
    fn roc_auc_handles_perfect_random_and_ties() {
        assert_eq!(compute_roc_auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]), Some(1.0));
        assert_eq!(compute_roc_auc(&[0, 0, 1, 1], &[0.5, 0.5, 0.5, 0.5]), Some(0.5));
        assert_eq!(compute_roc_auc(&[0, 0, 1, 1], &[0.9, 0.8, 0.2, 0.1]), Some(0.0));
        assert_eq!(compute_roc_auc(&[1, 1], &[0.2, 0.8]), None);
    }

    #[test]
    fn suppress_small_counts_masks_below_threshold() {
        let mut raw = BTreeMap::new();
        raw.insert("a__b".into(), 4);
        raw.insert("c__d".into(), 5);
        raw.insert("e__f".into(), 38);
        let sup = suppress_small_counts(&raw, 5);
        assert_eq!(sup.suppressed_count, 1);
        assert_eq!(sup.counts["a__b"], None);
        assert_eq!(sup.counts["c__d"], Some(5));
        assert_eq!(sup.counts["e__f"], Some(38));
    }

    #[test]
    fn canonicalize_cell_token_unifies_int_and_float_strings() {
        assert_eq!(canonicalize_cell_token("54"), canonicalize_cell_token("54.0"));
        assert_eq!(canonicalize_cell_token("1"), canonicalize_cell_token("1.000000"));
        assert_eq!(canonicalize_cell_token("-0.0"), canonicalize_cell_token("0"));
        assert_eq!(canonicalize_cell_token("NA"), "MISSING:NA");
    }

    #[test]
    fn infer_cols_treats_binary_numeric_as_categorical() {
        let rows = vec![
            Row::from_pairs([("sex", "0"), ("age", "40")]),
            Row::from_pairs([("sex", "1"), ("age", "50")]),
            Row::from_pairs([("sex", "0"), ("age", "60")]),
        ];
        let vars = vec!["age".into(), "sex".into()];
        let (num, cat) = infer_numeric_and_categorical_cols(&rows, &vars);
        assert_eq!(num, vec!["age"]);
        assert_eq!(cat, vec!["sex"]);
    }

    #[test]
    fn median_bandwidth_includes_synthetic_when_real_exceeds_160() {
        let real: Vec<Vec<f64>> = (0..200).map(|i| vec![(i % 5) as f64]).collect();
        let synth_close = real[..50].to_vec();
        let synth_far: Vec<Vec<f64>> = (0..50).map(|i| vec![50.0 + i as f64]).collect();
        let bw_close = median_heuristic_bandwidth(&real, &synth_close);
        let bw_far = median_heuristic_bandwidth(&real, &synth_far);
        assert!(bw_far > bw_close * 5.0, "bw_close={bw_close}, bw_far={bw_far}");
    }

    #[test]
    fn nadeau_bengio_ci_widens_relative_to_naive_student_t() {
        let vals = [0.20, 0.25, 0.18, 0.30, 0.22, 0.28, 0.24, 0.21, 0.27, 0.25];
        let naive = summarize_ci95(&vals).unwrap();
        let nb = summarize_ci95_resampled(&vals, 0.30 / 0.70).unwrap();
        assert!(nb.se_nb > naive.se_nb * 2.0);
        let contrast = summarize_paired_contrast(&[0.5, 0.6, 0.7], &[0.4, 0.4, 0.4], 0.3 / 0.7).unwrap();
        assert_eq!(contrast.n_positive, 3);
        assert_eq!(contrast.n_negative, 0);
        assert!(contrast.mean_diff > 0.19);
    }

    #[test]
    fn multivariable_lr_utility_separates_mixed_features_with_missingness() {
        let mut train = Vec::new();
        let mut reference = Vec::new();
        for i in 0..80 {
            let y = if i % 2 == 0 { "Pos" } else { "Neg" };
            let x1 = if i % 2 == 0 { 2.0 + (i % 5) as f64 * 0.2 } else { -2.0 - (i % 5) as f64 * 0.2 };
            let x2 = if i % 7 == 0 { "NA".to_string() } else { format!("{:.2}", x1 * 0.5 + (i % 3) as f64 * 0.1) };
            let cat = if i % 2 == 0 { "A" } else { "B" };
            let row = Row::from_pairs([
                ("x1", format!("{x1:.2}").as_str()),
                ("x2", x2.as_str()),
                ("cat", cat),
                ("y", y),
            ]);
            if i < 56 { train.push(row); } else { reference.push(row); }
        }
        let task = UtilityBrierConfig {
            task_name: "mixed_sep".into(),
            predictor: "cat".into(),
            additional_predictors: vec![],
            lr_predictors: vec!["x1".into(), "x2".into(), "cat".into()],
            l2_lambda: 1.0,
            target: "y".into(),
            positive_values: vec!["Pos".into()],
            negative_values: vec!["Neg".into()],
            alpha: 1.0,
            predictor_available_before_target: true,
        };
        let u = compute_multivariable_lr_utility(&train, &train, &reference, &task);
        assert!(u.real_auc.unwrap() > 0.95, "got {:?}", u.real_auc);
        assert!(u.real_brier.unwrap() < 0.08, "got {:?}", u.real_brier);
        assert!(u.real_log_loss.unwrap() < 0.30, "got {:?}", u.real_log_loss);
        assert_eq!(u.ref_positive_count, 12);
        assert_eq!(u.ref_negative_count, 12);
    }

    #[test]
    fn correlation_matrix_error_returns_none_when_no_eligible_pairs() {
        let real = vec![
            Row::from_pairs([("a", "1.0"), ("b", "NA")]),
            Row::from_pairs([("a", "1.0"), ("b", "NA")]),
        ];
        let cols = vec!["a".into(), "b".into()];
        let err = compute_correlation_matrix_error(&real, &real, &cols);
        assert_eq!(err.n_pairs, 0);
        assert_eq!(err.pearson_mae, None);
        assert_eq!(err.pearson_frobenius, None);
        assert_eq!(err.spearman_mae, None);
        assert_eq!(err.spearman_frobenius, None);
    }
}
