use crate::Error;
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2, Axis};
use ndarray_stats::CorrelationExt;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DistributionalTest {
    pub variable_name: String,
    pub test_type: String,
    pub p_value: f64,
    pub statistic: f64,
    pub effect_size: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CorrelationDistance {
    pub frobenius_norm: f64,
    pub normalized_distance: f64,
    pub n_variables: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TemporalPatterns {
    pub sequence_entropy_real: f64,
    pub sequence_entropy_synthetic: f64,
    pub timing_ks_pvalue: f64,
    pub timing_ks_statistic: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiscriminatorMetrics {
    pub auc_roc: f64,
    pub accuracy: f64,
    pub precision: f64,
    pub recall: f64,
    pub n_train: usize,
    pub n_test: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ForensicReport {
    pub dataset_fingerprint_real: String,
    pub dataset_fingerprint_synthetic: String,
    pub seed: u64,
    pub distributional_tests: Vec<DistributionalTest>,
    pub correlation_distance: CorrelationDistance,
    pub temporal_patterns: Option<TemporalPatterns>,
    pub discriminator: DiscriminatorMetrics,
    pub timestamp: String,
}

impl ForensicReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Two-sample Kolmogorov-Smirnov test for continuous variables.
pub fn kolmogorov_smirnov_test(
    variable_name: &str,
    real: &[f64],
    synthetic: &[f64],
) -> Result<DistributionalTest, Error> {
    let mut r: Vec<f64> = real.iter().copied().filter(|x| x.is_finite()).collect();
    let mut s: Vec<f64> = synthetic
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    if r.is_empty() || s.is_empty() {
        return Err(Error::Input(format!(
            "KS test requires non-empty finite samples for '{variable_name}'"
        )));
    }
    r.sort_by(|a, b| a.total_cmp(b));
    s.sort_by(|a, b| a.total_cmp(b));

    let n1 = r.len() as f64;
    let n2 = s.len() as f64;
    let mut i = 0usize;
    let mut j = 0usize;
    let mut d = 0.0_f64;

    while i < r.len() && j < s.len() {
        let val = if r[i] <= s[j] { r[i] } else { s[j] };
        while i < r.len() && r[i] == val {
            i += 1;
        }
        while j < s.len() && s[j] == val {
            j += 1;
        }
        let cdf1 = i as f64 / n1;
        let cdf2 = j as f64 / n2;
        d = d.max((cdf1 - cdf2).abs());
    }

    let p_value = if d == 0.0 {
        1.0
    } else {
        let en = ((n1 * n2) / (n1 + n2)).sqrt();
        let lambda = (en + 0.12 + 0.11 / en) * d;
        let mut sum = 0.0;
        for k in 1..=100 {
            let kf = k as f64;
            let term = (-2.0 * kf * kf * lambda * lambda).exp();
            if k % 2 == 1 {
                sum += term;
            } else {
                sum -= term;
            }
            if term < 1e-12 {
                break;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    };

    Ok(DistributionalTest {
        variable_name: variable_name.to_string(),
        test_type: "kolmogorov_smirnov".to_string(),
        p_value,
        statistic: d,
        effect_size: d,
    })
}

/// Two-sample Chi-squared test of homogeneity for categorical variables.
pub fn chi_squared_test(
    variable_name: &str,
    real: &[String],
    synthetic: &[String],
) -> Result<DistributionalTest, Error> {
    if real.is_empty() || synthetic.is_empty() {
        return Err(Error::Input(format!(
            "Chi-squared test requires non-empty samples for '{variable_name}'"
        )));
    }

    let mut real_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut synth_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut categories: BTreeSet<&str> = BTreeSet::new();

    for v in real {
        *real_counts.entry(v.as_str()).or_insert(0) += 1;
        categories.insert(v.as_str());
    }
    for v in synthetic {
        *synth_counts.entry(v.as_str()).or_insert(0) += 1;
        categories.insert(v.as_str());
    }

    let n_r = real.len() as f64;
    let n_s = synthetic.len() as f64;
    let n_total = n_r + n_s;

    let mut chi2 = 0.0;
    for cat in &categories {
        let r_c = *real_counts.get(cat).unwrap_or(&0) as f64;
        let s_c = *synth_counts.get(cat).unwrap_or(&0) as f64;
        let t_c = r_c + s_c;
        if t_c > 0.0 {
            let e_r = n_r * t_c / n_total;
            let e_s = n_s * t_c / n_total;
            if e_r > 0.0 {
                chi2 += (r_c - e_r).powi(2) / e_r;
            }
            if e_s > 0.0 {
                chi2 += (s_c - e_s).powi(2) / e_s;
            }
        }
    }

    let df = categories.len().saturating_sub(1).max(1) as f64;
    let p_value = if chi2 == 0.0 {
        1.0
    } else {
        let dist = ChiSquared::new(df)
            .map_err(|e| Error::Input(format!("chi-squared distribution error: {e}")))?;
        (1.0 - dist.cdf(chi2)).clamp(0.0, 1.0)
    };
    let cramers_v = (chi2 / n_total).sqrt();

    Ok(DistributionalTest {
        variable_name: variable_name.to_string(),
        test_type: "chi_squared".to_string(),
        p_value,
        statistic: chi2,
        effect_size: cramers_v,
    })
}

/// Compare Pearson correlation matrices of continuous variables (rows=samples, cols=variables).
pub fn correlation_distance(
    real_matrix: &Array2<f64>,
    synthetic_matrix: &Array2<f64>,
) -> Result<CorrelationDistance, Error> {
    let n_vars = real_matrix.ncols();
    if n_vars == 0 || synthetic_matrix.ncols() != n_vars {
        return Err(Error::Input(
            "correlation_distance requires non-zero matching column counts".into(),
        ));
    }
    if real_matrix.nrows() < 2 || synthetic_matrix.nrows() < 2 {
        return Err(Error::Input(
            "correlation_distance requires at least 2 rows per dataset".into(),
        ));
    }

    let c_real = real_matrix
        .t()
        .pearson_correlation()
        .map_err(|e| Error::Input(format!("real correlation failed: {e}")))?;
    let c_synth = synthetic_matrix
        .t()
        .pearson_correlation()
        .map_err(|e| Error::Input(format!("synthetic correlation failed: {e}")))?;

    let diff = &c_real - &c_synth;
    let frobenius_norm = diff
        .mapv(|x| if x.is_finite() { x * x } else { 0.0 })
        .sum()
        .sqrt();
    let normalized_distance = frobenius_norm / ((n_vars * n_vars) as f64).sqrt();

    Ok(CorrelationDistance {
        frobenius_norm,
        normalized_distance,
        n_variables: n_vars,
    })
}

fn shannon_entropy(sequences: &[Vec<String>]) -> f64 {
    if sequences.is_empty() {
        return 0.0;
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for seq in sequences {
        let key = seq.join("->");
        *counts.entry(key).or_insert(0) += 1;
    }
    let total = sequences.len() as f64;
    let mut entropy = 0.0;
    for count in counts.values() {
        let p = *count as f64 / total;
        if p > 0.0 {
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// Temporal pattern tests: sequence Shannon entropy and inter-event timing K-S test.
pub fn temporal_pattern_tests(
    real_sequences: &[Vec<String>],
    synthetic_sequences: &[Vec<String>],
    real_deltas: &[f64],
    synthetic_deltas: &[f64],
) -> Result<TemporalPatterns, Error> {
    let ks = kolmogorov_smirnov_test("inter_event_timing", real_deltas, synthetic_deltas)?;
    Ok(TemporalPatterns {
        sequence_entropy_real: shannon_entropy(real_sequences),
        sequence_entropy_synthetic: shannon_entropy(synthetic_sequences),
        timing_ks_pvalue: ks.p_value,
        timing_ks_statistic: ks.statistic,
    })
}

/// Train logistic regression discriminator (80/20 split, fixed seed) on numeric features.
/// Label: 0 = real, 1 = synthetic.
pub fn train_discriminator(
    real_features: &Array2<f64>,
    synthetic_features: &Array2<f64>,
    seed: u64,
) -> Result<DiscriminatorMetrics, Error> {
    let n_real = real_features.nrows();
    let n_synth = synthetic_features.nrows();
    let n_cols = real_features.ncols();
    if n_real == 0 || n_synth == 0 || n_cols == 0 || synthetic_features.ncols() != n_cols {
        return Err(Error::Input(
            "discriminator requires non-empty feature matrices with matching columns".into(),
        ));
    }

    let total = n_real + n_synth;
    let combined_x =
        ndarray::concatenate(Axis(0), &[real_features.view(), synthetic_features.view()])
            .map_err(|e| Error::Input(format!("failed to concatenate features: {e}")))?;
    let mut labels = Vec::with_capacity(total);
    labels.extend(std::iter::repeat_n(0usize, n_real));
    labels.extend(std::iter::repeat_n(1usize, n_synth));

    let mut indices: Vec<usize> = (0..total).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    indices.shuffle(&mut rng);

    let n_train = ((total as f64) * 0.8).round() as usize;
    let n_train = n_train.clamp(1, total.saturating_sub(1));
    let n_test = total - n_train;
    if n_test == 0 {
        return Err(Error::Input(
            "discriminator requires at least 2 samples for 80/20 split".into(),
        ));
    }

    let train_idx = &indices[..n_train];
    let test_idx = &indices[n_train..];

    let x_train = combined_x.select(Axis(0), train_idx);
    let y_train = Array1::from_iter(train_idx.iter().map(|&i| labels[i]));
    let x_test = combined_x.select(Axis(0), test_idx);
    let y_test: Vec<usize> = test_idx.iter().map(|&i| labels[i]).collect();

    let train_ds = Dataset::new(x_train, y_train);
    let model = LogisticRegression::default()
        .max_iterations(200)
        .fit(&train_ds)
        .map_err(|e| Error::Input(format!("logistic regression fit failed: {e}")))?;

    let probs = model.predict_probabilities(&x_test);
    let preds = model.predict(&x_test);

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut tn = 0usize;
    let mut fn_ = 0usize;
    for (pred, &truth) in preds.iter().zip(y_test.iter()) {
        match (*pred, truth) {
            (1, 1) => tp += 1,
            (1, 0) => fp += 1,
            (0, 0) => tn += 1,
            (0, 1) => fn_ += 1,
            _ => {}
        }
    }

    let accuracy = (tp + tn) as f64 / n_test as f64;
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.0
    };
    let auc_roc = compute_auc_roc(probs.as_slice().unwrap_or(&[]), &y_test);

    Ok(DiscriminatorMetrics {
        auc_roc,
        accuracy,
        precision,
        recall,
        n_train,
        n_test,
    })
}

fn compute_auc_roc(scores: &[f64], labels: &[usize]) -> f64 {
    let n_pos = labels.iter().filter(|&&y| y == 1).count() as f64;
    let n_neg = labels.iter().filter(|&&y| y == 0).count() as f64;
    if n_pos == 0.0 || n_neg == 0.0 || scores.len() != labels.len() {
        return 0.5;
    }

    let mut pairs: Vec<(f64, usize)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut prev_tp = 0.0;
    let mut prev_fp = 0.0;
    let mut auc = 0.0;

    for (_, label) in pairs {
        if label == 1 {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        auc += (fp - prev_fp) * (tp + prev_tp) / 2.0;
        prev_tp = tp;
        prev_fp = fp;
    }

    auc / (n_pos * n_neg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn test_ks_identical_distributions() {
        let sample = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let res = kolmogorov_smirnov_test("age", &sample, &sample).unwrap();
        assert!((res.p_value - 1.0).abs() < 1e-9);
        assert_eq!(res.statistic, 0.0);
    }

    #[test]
    fn test_ks_different_distributions() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut sample_a = Vec::with_capacity(200);
        let mut sample_b = Vec::with_capacity(200);
        // Box-Muller for N(0,1) vs N(1,1)
        for _ in 0..100 {
            let u1: f64 = rng.gen_range(1e-6..1.0);
            let u2: f64 = rng.gen_range(0.0..1.0);
            let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let z1 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).sin();
            sample_a.push(z0);
            sample_a.push(z1);
            sample_b.push(z0 + 1.0);
            sample_b.push(z1 + 1.0);
        }
        let res = kolmogorov_smirnov_test("biomarker", &sample_a, &sample_b).unwrap();
        assert!(res.p_value < 0.05, "expected p < 0.05, got {}", res.p_value);
    }

    #[test]
    fn test_chisq_identical_categorical() {
        let cats: Vec<String> = vec!["A", "A", "B", "B", "C", "C"]
            .into_iter()
            .map(String::from)
            .collect();
        let res = chi_squared_test("sex", &cats, &cats).unwrap();
        assert!((res.p_value - 1.0).abs() < 1e-9);
        assert!((res.statistic - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_correlation_distance_zero() {
        let mat = Array2::from_shape_vec(
            (4, 3),
            vec![1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 6.0, 8.0, 4.0, 8.0, 9.0],
        )
        .unwrap();
        let dist = correlation_distance(&mat, &mat).unwrap();
        assert!(dist.frobenius_norm < 1e-12);
        assert!(dist.normalized_distance < 1e-12);
        assert_eq!(dist.n_variables, 3);
    }

    #[test]
    fn test_discriminator_random_labels() {
        let mut rng = StdRng::seed_from_u64(123);
        let n = 200;
        let mut real_vec = Vec::with_capacity(n * 3);
        let mut synth_vec = Vec::with_capacity(n * 3);
        for _ in 0..(n * 3) {
            real_vec.push(rng.gen_range(-1.0..1.0));
            synth_vec.push(rng.gen_range(-1.0..1.0));
        }
        let real = Array2::from_shape_vec((n, 3), real_vec).unwrap();
        let synth = Array2::from_shape_vec((n, 3), synth_vec).unwrap();
        let metrics = train_discriminator(&real, &synth, 99).unwrap();
        assert!(
            (metrics.auc_roc - 0.5).abs() < 0.15,
            "expected AUC near 0.5 for indistinguishable random features, got {}",
            metrics.auc_roc
        );
    }
}
