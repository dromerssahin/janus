//! Versioned CSV boundary for canonical event datasets.
use crate::{validate, Event, Fixture, Observation, Study};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    error::Error,
    path::Path,
};

/// Explicit input mapping. Every event is represented by a CSV row; absence is
/// represented by no row, while a missing observation has a missing reason.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CsvMapping {
    pub schema_version: String,
    pub study: Study,
    pub pre_deidentified: bool,
    pub permitted_data_use: String,
    pub data_use_permitted: bool,
    pub columns: BTreeMap<String, String>,
}

/// Minimal flat cohort schema for aggregate-only descriptive reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatCohortConfig {
    pub schema_version: String,
    pub allocation_column: String,
    pub allocation_values: Vec<String>,
    #[serde(default = "default_flat_seed")]
    pub split_seed: u64,
    #[serde(default = "default_flat_proportion")]
    pub development_proportion: f64,
    #[serde(default)]
    pub expected_source_columns: Vec<String>,
    pub thresholds: FlatThresholds,
    #[serde(default = "flat_bootstrap_replicates")]
    pub bootstrap_replicates: usize,
    #[serde(default = "flat_bootstrap_confidence")]
    pub bootstrap_confidence_level: f64,
    pub variables: Vec<FlatVariable>,
}

fn flat_bootstrap_replicates() -> usize {
    500
}
fn flat_bootstrap_confidence() -> f64 {
    0.95
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatThresholds {
    pub max_missingness_rate_difference: f64,
    pub max_categorical_tvd: f64,
    pub max_numeric_quantile_difference: f64,
}

fn default_flat_seed() -> u64 {
    41
}
fn default_flat_proportion() -> f64 {
    0.8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatVariable {
    pub column: String,
    pub kind: String,
    #[serde(default = "default_flat_missing_policy")]
    pub missing_policy: String,
    #[serde(default)]
    pub structural_absence_values: Vec<String>,
    #[serde(default)]
    pub allowed_values: Vec<String>,
}

fn default_flat_missing_policy() -> String {
    "missing".into()
}

#[derive(Debug, Serialize)]
pub struct FlatGroupReport {
    pub group: String,
    pub patients: usize,
    pub variables: Vec<FlatVariableReport>,
}

#[derive(Debug, Serialize, Clone)]
pub struct FlatVariableReport {
    pub variable: String,
    pub kind: String,
    pub observed: usize,
    pub missing: usize,
    pub structurally_absent: usize,
    pub category_counts: BTreeMap<String, usize>,
    pub quantiles: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Serialize)]
pub struct FlatCohortReport {
    pub schema_version: String,
    pub allocation_column: String,
    pub total_patients: usize,
    pub split: FlatSplitReport,
    pub groups: Vec<FlatGroupReport>,
    pub partitions: Vec<FlatPartitionReport>,
    pub generated: Vec<FlatGroupReport>,
    pub generated_vs_holdout: Vec<FlatGeneratedMetric>,
    pub fidelity: Vec<FlatFidelityGroup>,
    pub benchmark: FlatBenchmarkResult,
    pub limitations: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct FlatGeneratedMetric {
    pub allocation: String,
    pub variable: String,
    pub kind: String,
    pub generated_observed: usize,
    pub holdout_observed: usize,
    pub generated_missing: usize,
    pub holdout_missing: usize,
    pub missingness_rate_difference: Option<f64>,
    pub categorical_tvd: Option<f64>,
    pub absolute_quantile_differences: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Serialize)]
pub struct FlatFidelityGroup {
    pub group: String,
    pub variables: Vec<FlatFidelityMetric>,
}

#[derive(Debug, Serialize)]
pub struct FlatFidelityMetric {
    pub variable: String,
    pub kind: String,
    pub development_observed: usize,
    pub holdout_observed: usize,
    pub development_missing: usize,
    pub holdout_missing: usize,
    pub missingness_rate_absolute_difference: Option<f64>,
    pub categorical_total_variation_distance: Option<f64>,
    pub absolute_quantile_differences: BTreeMap<String, Option<f64>>,
    pub status: String,
    pub bootstrap_intervals: BTreeMap<String, Option<(f64, f64)>>,
    pub valid_bootstrap_replicates: BTreeMap<String, usize>,
}

#[derive(Debug, Serialize)]
pub struct FlatBenchmarkResult {
    pub method: String,
    pub uncertainty: String,
    pub passed: usize,
    pub failed: usize,
    pub unavailable: usize,
    pub thresholds: FlatThresholds,
}

#[derive(Debug, Serialize)]
pub struct FlatPartitionReport {
    pub partition: String,
    pub patients: usize,
    pub groups: Vec<FlatGroupReport>,
}

#[derive(Debug, Serialize)]
pub struct FlatCohortManifest {
    pub schema_version: String,
    pub source_fingerprint: String,
    pub config_fingerprint: String,
    pub report_fingerprint: String,
    pub artifacts: Vec<String>,
    pub limitations: Vec<String>,
}

pub fn flat_fingerprint(path: &Path) -> Result<String, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let hash = bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    Ok(format!("fnv1a64:{hash:016x}"))
}

#[derive(Debug, Serialize)]
pub struct FlatSplitReport {
    pub seed: u64,
    pub development_proportion: f64,
    pub development_patients: usize,
    pub holdout_patients: usize,
    pub groups: BTreeMap<String, (usize, usize)>,
    pub algorithm: String,
}

/// Summarize a flat CSV without retaining or emitting patient identifiers/rows.
pub fn describe_flat_csv(
    path: &Path,
    config: &FlatCohortConfig,
) -> Result<FlatCohortReport, Box<dyn Error>> {
    use std::collections::BTreeSet;
    if config.schema_version != "1"
        || config.allocation_values.len() != 2
        || !config.development_proportion.is_finite()
        || !(0.0..1.0).contains(&config.development_proportion)
        || !config
            .thresholds
            .max_missingness_rate_difference
            .is_finite()
        || !(0.0..=1.0).contains(&config.thresholds.max_missingness_rate_difference)
        || !config.thresholds.max_categorical_tvd.is_finite()
        || !(0.0..=1.0).contains(&config.thresholds.max_categorical_tvd)
        || !config
            .thresholds
            .max_numeric_quantile_difference
            .is_finite()
        || config.thresholds.max_numeric_quantile_difference < 0.0
        || !(100..=10000).contains(&config.bootstrap_replicates)
        || !config.bootstrap_confidence_level.is_finite()
        || !(0.5..1.0).contains(&config.bootstrap_confidence_level)
    {
        return Err("flat cohort schema v1 requires exactly two allocation groups".into());
    }
    let values: BTreeSet<_> = config.allocation_values.iter().collect();
    if values.len() != 2 || config.variables.is_empty() {
        return Err("allocation groups must be distinct and variables nonempty".into());
    }
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    if headers.iter().collect::<HashSet<_>>().len() != headers.len() {
        return Err("duplicate flat CSV headers".into());
    }
    if !config.expected_source_columns.is_empty()
        && (config
            .expected_source_columns
            .iter()
            .collect::<HashSet<_>>()
            .len()
            != config.expected_source_columns.len()
            || config.expected_source_columns.len() != headers.len()
            || config
                .expected_source_columns
                .iter()
                .any(|column| !headers.iter().any(|header| header == column)))
    {
        return Err("source columns do not match the declared flat cohort schema".into());
    }
    let group_index = headers
        .iter()
        .position(|h| h == config.allocation_column)
        .ok_or("allocation column missing")?;
    let indexes: Vec<_> = config
        .variables
        .iter()
        .map(|v| {
            if !["categorical", "numeric"].contains(&v.kind.as_str())
                || v.column == config.allocation_column
                || !["missing", "categorical_tokens"].contains(&v.missing_policy.as_str())
                || (v.missing_policy == "missing" && !v.structural_absence_values.is_empty())
                || (v.missing_policy == "categorical_tokens"
                    && v.structural_absence_values.is_empty())
                || (v.missing_policy == "categorical_tokens" && v.kind != "categorical")
                || (v.kind == "categorical" && v.allowed_values.is_empty())
                || (v.kind == "numeric" && !v.allowed_values.is_empty())
            {
                return Err(format!("invalid flat variable declaration: {}", v.column).into());
            }
            headers
                .iter()
                .position(|h| h == v.column)
                .ok_or_else(|| format!("missing column: {}", v.column).into())
        })
        .collect::<Result<_, Box<dyn Error>>>()?;
    let id_index = headers
        .iter()
        .position(|h| h == "no")
        .ok_or("flat cohort requires a stable row key column named no")?;
    let mut rows: BTreeMap<String, Vec<(String, Vec<String>)>> = config
        .allocation_values
        .iter()
        .map(|g| (g.clone(), Vec::new()))
        .collect();
    let mut seen_ids = HashSet::new();
    let mut seen_rows = 0usize;
    for record in reader.records() {
        let record = record?;
        seen_rows += 1;
        let id = record.get(id_index).unwrap_or("").trim();
        if id.is_empty() || !seen_ids.insert(id.to_owned()) {
            return Err("flat cohort row identifier is empty or duplicated".into());
        }
        let group = record.get(group_index).unwrap_or("").trim();
        let row = rows
            .get_mut(group)
            .ok_or_else(|| format!("unknown or empty allocation group: {group}"))?;
        let values: Vec<String> = indexes
            .iter()
            .map(|i| record.get(*i).unwrap_or("").trim().to_owned())
            .collect();
        for (index, variable) in config.variables.iter().enumerate() {
            let value = &values[index];
            if variable.kind == "categorical"
                && !value.is_empty()
                && value != "NA"
                && !variable.structural_absence_values.contains(value)
                && !variable.allowed_values.contains(value)
            {
                return Err(format!("undeclared category for {}", variable.column).into());
            }
        }
        row.push((id.to_owned(), values));
    }
    if seen_rows == 0 {
        return Err("flat cohort contains no rows".into());
    }
    let total_patients = rows.values().map(Vec::len).sum();
    let mut groups = Vec::new();
    let mut development_groups = Vec::new();
    let mut holdout_groups = Vec::new();
    let mut split_groups = BTreeMap::new();
    let mut partition_values: BTreeMap<String, [Vec<Vec<String>>; 2]> = BTreeMap::new();
    let mut synthetic_values: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    let mut development_patients = 0;
    let mut holdout_patients = 0;
    for (group, data) in rows {
        let mut ranked: Vec<_> = data
            .iter()
            .map(|(id, _)| (flat_hash(config.split_seed, id), id.clone()))
            .collect();
        ranked.sort();
        let dev_count = ((ranked.len() as f64) * config.development_proportion).round() as usize;
        let development_ids: HashSet<_> = ranked
            .iter()
            .take(dev_count)
            .map(|(_, id)| id.as_str())
            .collect();
        let development_rows: Vec<&Vec<String>> = data
            .iter()
            .filter(|(id, _)| development_ids.contains(id.as_str()))
            .map(|(_, row)| row)
            .collect();
        development_patients += dev_count;
        holdout_patients += ranked.len() - dev_count;
        split_groups.insert(group.clone(), (dev_count, ranked.len() - dev_count));
        let mut variables = Vec::new();
        let mut partition_variables = [Vec::new(), Vec::new()];
        let mut partition_rows = [Vec::new(), Vec::new()];
        for (j, variable) in config.variables.iter().enumerate() {
            let absent_value = |v: &str| variable.structural_absence_values.iter().any(|x| x == v);
            let absent_count = data.iter().filter(|(_, r)| absent_value(&r[j])).count();
            let observed: Vec<_> = data
                .iter()
                .map(|(_, r)| r[j].as_str())
                .filter(|v| !v.is_empty() && *v != "NA" && !absent_value(v))
                .collect();
            let missing = data
                .iter()
                .filter(|(_, r)| r[j].is_empty() || r[j] == "NA")
                .count();
            let mut category_counts = BTreeMap::new();
            let mut numbers = Vec::new();
            for value in &observed {
                if variable.kind == "numeric" {
                    let number: f64 = value
                        .parse()
                        .map_err(|_| format!("invalid numeric value for {}", variable.column))?;
                    if !number.is_finite() {
                        return Err(
                            format!("non-finite numeric value for {}", variable.column).into()
                        );
                    }
                    numbers.push(number);
                } else {
                    *category_counts.entry((*value).to_owned()).or_insert(0) += 1;
                }
            }
            numbers.sort_by(f64::total_cmp);
            let quantile = |p: f64| -> Option<f64> {
                if numbers.is_empty() {
                    return None;
                }
                let pos = p * (numbers.len() - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                Some(numbers[lo] + (numbers[hi] - numbers[lo]) * (pos - lo as f64))
            };
            let quantiles = if variable.kind == "numeric" {
                [
                    ("q25", quantile(0.25)),
                    ("median", quantile(0.5)),
                    ("q75", quantile(0.75)),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect()
            } else {
                BTreeMap::new()
            };
            variables.push(FlatVariableReport {
                variable: variable.column.clone(),
                kind: variable.kind.clone(),
                observed: observed.len(),
                missing,
                structurally_absent: absent_count,
                category_counts,
                quantiles,
            });
            for (part, selected) in [true, false].into_iter().enumerate() {
                let subset: Vec<_> = data
                    .iter()
                    .filter(|(id, _)| development_ids.contains(id.as_str()) == selected)
                    .collect();
                partition_rows[part].extend(subset.iter().map(|(_, row)| row.clone()));
                let vals: Vec<_> = subset
                    .iter()
                    .map(|(_, row)| row[j].as_str())
                    .filter(|v| {
                        !v.is_empty()
                            && *v != "NA"
                            && !variable.structural_absence_values.iter().any(|x| x == *v)
                    })
                    .collect();
                let mut cats = BTreeMap::new();
                let mut nums = Vec::new();
                for value in &vals {
                    if variable.kind == "numeric" {
                        nums.push(value.parse::<f64>().map_err(|_| {
                            format!("invalid numeric value for {}", variable.column)
                        })?);
                    } else {
                        *cats.entry((*value).to_owned()).or_insert(0) += 1;
                    }
                }
                nums.sort_by(f64::total_cmp);
                let q = |p: f64| {
                    if nums.is_empty() {
                        None
                    } else {
                        let x = p * (nums.len() - 1) as f64;
                        let lo = x.floor() as usize;
                        let hi = x.ceil() as usize;
                        Some(nums[lo] + (nums[hi] - nums[lo]) * (x - lo as f64))
                    }
                };
                let quantiles = if variable.kind == "numeric" {
                    [("q25", q(0.25)), ("median", q(0.5)), ("q75", q(0.75))]
                        .into_iter()
                        .map(|(k, v)| (k.to_owned(), v))
                        .collect()
                } else {
                    BTreeMap::new()
                };
                let absent = subset
                    .iter()
                    .filter(|(_, row)| {
                        variable
                            .structural_absence_values
                            .iter()
                            .any(|v| v == &row[j])
                    })
                    .count();
                partition_variables[part].push(FlatVariableReport {
                    variable: variable.column.clone(),
                    kind: variable.kind.clone(),
                    observed: vals.len(),
                    missing: subset
                        .iter()
                        .filter(|(_, row)| row[j].is_empty() || row[j] == "NA")
                        .count(),
                    structurally_absent: absent,
                    category_counts: cats,
                    quantiles,
                });
            }
        }
        let group_size = data.len();
        groups.push(FlatGroupReport {
            group,
            patients: group_size,
            variables,
        });
        let group_name = groups.last().unwrap().group.clone();
        development_groups.push(FlatGroupReport {
            group: group_name.clone(),
            patients: dev_count,
            variables: partition_variables[0].clone(),
        });
        holdout_groups.push(FlatGroupReport {
            group: group_name.clone(),
            patients: group_size - dev_count,
            variables: partition_variables[1].clone(),
        });
        partition_values.insert(group_name.clone(), partition_rows);
        if development_rows.is_empty() && !holdout_groups.last().unwrap().patients.eq(&0) {
            return Err("empty development group cannot support empirical generation".into());
        }
        let mut synth_state = config.split_seed ^ flat_hash(config.split_seed, &group_name);
        let synthetic = (0..holdout_groups.last().unwrap().patients)
            .map(|_| {
                synth_state = synth_state.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = synth_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                development_rows[(z as usize) % development_rows.len()].clone()
            })
            .collect();
        synthetic_values.insert(group_name, synthetic);
    }
    let mut fidelity = Vec::new();
    for (dev_group, test_group) in development_groups.iter().zip(&holdout_groups) {
        let mut metrics = Vec::new();
        for (dev, test) in dev_group.variables.iter().zip(&test_group.variables) {
            let dev_n = dev.observed + dev.missing;
            let test_n = test.observed + test.missing;
            let missingness = if dev_n > 0 && test_n > 0 {
                Some(
                    (dev.missing as f64 / dev_n as f64 - test.missing as f64 / test_n as f64).abs(),
                )
            } else {
                None
            };
            let tvd = if dev.kind == "categorical" && dev.observed > 0 && test.observed > 0 {
                let domain: BTreeSet<_> = dev
                    .category_counts
                    .keys()
                    .chain(test.category_counts.keys())
                    .collect();
                Some(
                    0.5 * domain
                        .iter()
                        .map(|value| {
                            let a = *dev.category_counts.get(*value).unwrap_or(&0) as f64
                                / dev.observed as f64;
                            let b = *test.category_counts.get(*value).unwrap_or(&0) as f64
                                / test.observed as f64;
                            (a - b).abs()
                        })
                        .sum::<f64>(),
                )
            } else {
                None
            };
            let mut quantile_differences = BTreeMap::new();
            for key in ["q25", "median", "q75"] {
                let difference = match (
                    dev.quantiles.get(key).copied().flatten(),
                    test.quantiles.get(key).copied().flatten(),
                ) {
                    (Some(a), Some(b)) => Some((a - b).abs()),
                    _ => None,
                };
                quantile_differences.insert(key.to_owned(), difference);
            }
            let mut applicable = vec![missingness];
            if dev.kind == "categorical" {
                applicable.push(tvd);
            } else {
                applicable.extend(quantile_differences.values().copied());
            }
            let status = if applicable.iter().any(Option::is_none) {
                "unavailable"
            } else if missingness
                .is_some_and(|v| v > config.thresholds.max_missingness_rate_difference)
                || tvd.is_some_and(|v| v > config.thresholds.max_categorical_tvd)
                || quantile_differences
                    .values()
                    .flatten()
                    .any(|v| *v > config.thresholds.max_numeric_quantile_difference)
            {
                "fail"
            } else {
                "pass"
            };
            let rows = partition_values
                .get(&dev_group.group)
                .expect("partition rows retained");
            let variable_index = config
                .variables
                .iter()
                .position(|v| v.column == dev.variable)
                .expect("configured variable");
            let (bootstrap_intervals, valid_bootstrap_replicates) = flat_bootstrap_intervals(
                &rows[0],
                &rows[1],
                variable_index,
                &config.variables[variable_index],
                config.bootstrap_replicates,
                config.bootstrap_confidence_level,
                config.split_seed ^ flat_hash(config.split_seed, &dev_group.group),
            );
            metrics.push(FlatFidelityMetric {
                variable: dev.variable.clone(),
                kind: dev.kind.clone(),
                development_observed: dev.observed,
                holdout_observed: test.observed,
                development_missing: dev.missing,
                holdout_missing: test.missing,
                missingness_rate_absolute_difference: missingness,
                categorical_total_variation_distance: tvd,
                absolute_quantile_differences: quantile_differences,
                status: status.into(),
                bootstrap_intervals,
                valid_bootstrap_replicates,
            });
        }
        fidelity.push(FlatFidelityGroup {
            group: dev_group.group.clone(),
            variables: metrics,
        });
    }
    let statuses = fidelity
        .iter()
        .flat_map(|group| group.variables.iter().map(|metric| metric.status.as_str()));
    let mut passed = 0;
    let mut failed = 0;
    let mut unavailable = 0;
    for status in statuses {
        match status {
            "pass" => passed += 1,
            "fail" => failed += 1,
            _ => unavailable += 1,
        }
    }
    let generated: Vec<_> = synthetic_values
        .iter()
        .map(|(group, rows)| summarize_flat_rows(group, rows, &config.variables))
        .collect();
    let mut generated_vs_holdout = Vec::new();
    for generated_group in &generated {
        let holdout_group = holdout_groups
            .iter()
            .find(|g| g.group == generated_group.group)
            .expect("matching holdout group");
        for (a, b) in generated_group
            .variables
            .iter()
            .zip(&holdout_group.variables)
        {
            let an = a.observed + a.missing;
            let bn = b.observed + b.missing;
            let missing = if an > 0 && bn > 0 {
                Some(a.missing as f64 / an as f64 - b.missing as f64 / bn as f64)
            } else {
                None
            };
            let tvd = if a.kind == "categorical" && a.observed > 0 && b.observed > 0 {
                let domain: BTreeSet<_> = a
                    .category_counts
                    .keys()
                    .chain(b.category_counts.keys())
                    .collect();
                Some(
                    0.5 * domain
                        .iter()
                        .map(|v| {
                            (a.category_counts.get(*v).copied().unwrap_or(0) as f64
                                / a.observed as f64
                                - b.category_counts.get(*v).copied().unwrap_or(0) as f64
                                    / b.observed as f64)
                                .abs()
                        })
                        .sum::<f64>(),
                )
            } else {
                None
            };
            let quantiles = ["q25", "median", "q75"]
                .into_iter()
                .map(|k| {
                    (
                        k.to_owned(),
                        match (
                            a.quantiles.get(k).copied().flatten(),
                            b.quantiles.get(k).copied().flatten(),
                        ) {
                            (Some(x), Some(y)) => Some((x - y).abs()),
                            _ => None,
                        },
                    )
                })
                .collect();
            generated_vs_holdout.push(FlatGeneratedMetric {
                allocation: generated_group.group.clone(),
                variable: a.variable.clone(),
                kind: a.kind.clone(),
                generated_observed: a.observed,
                holdout_observed: b.observed,
                generated_missing: a.missing,
                holdout_missing: b.missing,
                missingness_rate_difference: missing,
                categorical_tvd: tvd,
                absolute_quantile_differences: quantiles,
            });
        }
    }
    Ok(FlatCohortReport { schema_version: "1".into(), allocation_column: config.allocation_column.clone(), total_patients,
        split: FlatSplitReport { seed: config.split_seed, development_proportion: config.development_proportion, development_patients, holdout_patients, groups: split_groups, algorithm: "FNV-1a 64-bit seeded row-key hash with SplitMix64 finalizer; rank within allocation group and assign rounded proportion to development".into() }, groups,
        partitions: vec![FlatPartitionReport { partition:"development".into(), patients:development_patients, groups:development_groups }, FlatPartitionReport { partition:"holdout".into(), patients:holdout_patients, groups:holdout_groups }], generated, generated_vs_holdout, fidelity,
        benchmark: FlatBenchmarkResult { method: "development-fitted empirical complete-patient-row bootstrap generator compared with untouched holdout, stratified by allocation".into(), uncertainty: format!("{}-replicate patient bootstrap for development/holdout metrics; {:.1}% percentile intervals; seed derived from split seed; generated-vs-holdout metrics are point estimates", config.bootstrap_replicates, config.bootstrap_confidence_level*100.0), passed, failed, unavailable, thresholds: config.thresholds.clone() },
        limitations: vec!["Descriptive group summaries only; no treatment-effect or causal estimate.".into(), "The empirical row-resampling generator preserves observed dependencies but cannot create unseen values or correct source biases.".into(), "Blank and NA tokens are counted as missing; structural absence requires separately adjudicated rules.".into(), "Thresholds are descriptive workflow diagnostics, not clinical standards.".into(), "Bootstrap intervals describe sampling variability conditional on this cohort and split; small strata can be unstable.".into(), "Generated records remain transient; only aggregate synthetic-to-holdout summaries are emitted.".into(), "Rows and identifiers are not included in this report.".into()] })
}

fn summarize_flat_rows(
    group: &str,
    rows: &[Vec<String>],
    variables: &[FlatVariable],
) -> FlatGroupReport {
    let summaries = variables
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let observed: Vec<_> = rows
                .iter()
                .map(|r| r[i].as_str())
                .filter(|x| {
                    !x.is_empty()
                        && *x != "NA"
                        && !v.structural_absence_values.iter().any(|a| a == *x)
                })
                .collect();
            let missing = rows
                .iter()
                .filter(|r| r[i].is_empty() || r[i] == "NA")
                .count();
            let structurally_absent = rows
                .iter()
                .filter(|r| v.structural_absence_values.contains(&r[i]))
                .count();
            let mut categories = BTreeMap::new();
            let mut numbers = Vec::new();
            for value in &observed {
                if v.kind == "categorical" {
                    *categories.entry((*value).to_owned()).or_insert(0) += 1;
                } else if let Ok(n) = value.parse::<f64>() {
                    numbers.push(n);
                }
            }
            numbers.sort_by(f64::total_cmp);
            let quantile = |p: f64| {
                if numbers.is_empty() {
                    None
                } else {
                    let x = p * (numbers.len() - 1) as f64;
                    let lo = x.floor() as usize;
                    let hi = x.ceil() as usize;
                    Some(numbers[lo] + (numbers[hi] - numbers[lo]) * (x - lo as f64))
                }
            };
            let quantiles = if v.kind == "numeric" {
                [
                    ("q25", quantile(0.25)),
                    ("median", quantile(0.5)),
                    ("q75", quantile(0.75)),
                ]
                .into_iter()
                .map(|(k, x)| (k.to_owned(), x))
                .collect()
            } else {
                BTreeMap::new()
            };
            FlatVariableReport {
                variable: v.column.clone(),
                kind: v.kind.clone(),
                observed: observed.len(),
                missing,
                structurally_absent,
                category_counts: categories,
                quantiles,
            }
        })
        .collect();
    FlatGroupReport {
        group: group.into(),
        patients: rows.len(),
        variables: summaries,
    }
}

fn flat_hash(seed: u64, id: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in seed.to_le_bytes().iter().chain(id.as_bytes()) {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d049bb133111eb);
    hash ^ (hash >> 31)
}

type FlatBootstrapIntervals = BTreeMap<String, Option<(f64, f64)>>;
type FlatBootstrapValidCounts = BTreeMap<String, usize>;

fn flat_bootstrap_intervals(
    development: &[Vec<String>],
    holdout: &[Vec<String>],
    index: usize,
    variable: &FlatVariable,
    replicates: usize,
    confidence: f64,
    mut state: u64,
) -> (FlatBootstrapIntervals, FlatBootstrapValidCounts) {
    let mut samples: BTreeMap<String, Vec<f64>> = ["missingness", "tvd", "q25", "median", "q75"]
        .into_iter()
        .map(|key| (key.to_owned(), Vec::new()))
        .collect();
    let mut valid = BTreeMap::new();
    for _ in 0..replicates {
        let sample = |rows: &[Vec<String>], state: &mut u64| -> Vec<usize> {
            if rows.is_empty() {
                return Vec::new();
            }
            (0..rows.len())
                .map(|_| {
                    *state = state.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = *state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    z ^= z >> 31;
                    (z as usize) % rows.len()
                })
                .collect()
        };
        let a = sample(development, &mut state);
        let b = sample(holdout, &mut state);
        let va = flat_observed_values(development, &a, index, variable);
        let vb = flat_observed_values(holdout, &b, index, variable);
        if !a.is_empty() && !b.is_empty() {
            let observed_eligible = |rows: &[Vec<String>], ids: &[usize]| {
                ids.iter()
                    .filter(|i| {
                        !variable
                            .structural_absence_values
                            .contains(&rows[**i][index])
                    })
                    .count()
            };
            let da = observed_eligible(development, &a);
            let db = observed_eligible(holdout, &b);
            if da > 0 && db > 0 {
                let ma = a
                    .iter()
                    .filter(|i| {
                        let v = &development[**i][index];
                        (v.is_empty() || v == "NA")
                            && !variable.structural_absence_values.contains(v)
                    })
                    .count() as f64
                    / da as f64;
                let mb = b
                    .iter()
                    .filter(|i| {
                        let v = &holdout[**i][index];
                        (v.is_empty() || v == "NA")
                            && !variable.structural_absence_values.contains(v)
                    })
                    .count() as f64
                    / db as f64;
                samples
                    .get_mut("missingness")
                    .unwrap()
                    .push((ma - mb).abs());
            }
        }
        if variable.kind == "categorical" && !va.is_empty() && !vb.is_empty() {
            let domain: BTreeSet<_> = va.iter().chain(&vb).collect();
            let distance = 0.5
                * domain
                    .iter()
                    .map(|v| {
                        (va.iter().filter(|x| *x == *v).count() as f64 / va.len() as f64
                            - vb.iter().filter(|x| *x == *v).count() as f64 / vb.len() as f64)
                            .abs()
                    })
                    .sum::<f64>();
            samples.get_mut("tvd").unwrap().push(distance);
        }
        if variable.kind == "numeric" && !va.is_empty() && !vb.is_empty() {
            let quantile = |vals: &[&str], p: f64| -> Option<f64> {
                let mut n: Vec<f64> = vals.iter().filter_map(|v| v.parse().ok()).collect();
                if n.is_empty() {
                    return None;
                }
                n.sort_by(f64::total_cmp);
                let x = p * (n.len() - 1) as f64;
                let lo = x.floor() as usize;
                let hi = x.ceil() as usize;
                Some(n[lo] + (n[hi] - n[lo]) * (x - lo as f64))
            };
            for (key, p) in [("q25", 0.25), ("median", 0.5), ("q75", 0.75)] {
                if let (Some(x), Some(y)) = (quantile(&va, p), quantile(&vb, p)) {
                    samples.get_mut(key).unwrap().push((x - y).abs());
                }
            }
        }
    }
    for (key, values) in samples.iter_mut() {
        valid.insert(key.clone(), values.len());
    }
    let intervals = samples
        .into_iter()
        .map(|(key, mut values)| {
            let result = if values.len() == replicates {
                values.sort_by(f64::total_cmp);
                let alpha = (1.0 - confidence) / 2.0;
                let q = |p: f64| {
                    let pos = p * (values.len() - 1) as f64;
                    let lo = pos.floor() as usize;
                    let hi = pos.ceil() as usize;
                    values[lo] + (values[hi] - values[lo]) * (pos - lo as f64)
                };
                Some((q(alpha), q(1.0 - alpha)))
            } else {
                None
            };
            (key, result)
        })
        .collect();
    (intervals, valid)
}

fn flat_observed_values<'a>(
    rows: &'a [Vec<String>],
    indices: &[usize],
    column: usize,
    variable: &FlatVariable,
) -> Vec<&'a str> {
    indices
        .iter()
        .map(|i| rows[*i][column].as_str())
        .filter(|value| {
            !value.is_empty()
                && *value != "NA"
                && !variable
                    .structural_absence_values
                    .iter()
                    .any(|absent| absent == *value)
        })
        .collect()
}

type ObservationFields = Option<(i64, Option<i64>, Option<String>)>;
type EpisodeObservations = BTreeMap<(String, String), ObservationFields>;

const REQUIRED: &[&str] = &[
    "patient_id",
    "episode_id",
    "source_event_id",
    "variable",
    "value",
    "missing_reason",
    "event_day",
    "recording_day",
    "provenance",
];
const OBSERVATION: &[&str] = &[
    "observation_start_day",
    "observation_end_day",
    "censoring_reason",
];

/// Validate the versioned mapping and its governance declarations.
pub fn validate_mapping(mapping: &CsvMapping) -> Result<(), Box<dyn Error>> {
    if mapping.schema_version != "1"
        || !mapping.pre_deidentified
        || !mapping.data_use_permitted
        || mapping.permitted_data_use.trim().is_empty()
    {
        return Err(
            "mapping requires version 1, pre-deidentified input and permitted data-use declaration"
                .into(),
        );
    }
    if mapping.columns.keys().any(|k| {
        !REQUIRED.contains(&k.as_str())
            && !OBSERVATION.contains(&k.as_str())
            && k != "value_present"
    }) || (OBSERVATION
        .iter()
        .any(|key| mapping.columns.contains_key(*key))
        && OBSERVATION
            .iter()
            .any(|key| !mapping.columns.contains_key(*key)))
        || REQUIRED
            .iter()
            .any(|key| !mapping.columns.contains_key(*key))
    {
        return Err(
            "mapping must specify required event columns and all observation columns together"
                .into(),
        );
    }
    let mapped: HashSet<_> = mapping.columns.values().collect();
    if mapped.len() != mapping.columns.len() || mapped.iter().any(|v| v.trim().is_empty()) {
        return Err("mapped columns must be nonempty and distinct".into());
    }
    Ok(())
}

/// Read and validate the complete input before publishing any artifacts.
pub fn read_csv(path: &Path, mapping: &CsvMapping) -> Result<Fixture, Box<dyn Error>> {
    validate_mapping(mapping)?;
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let mut seen = HashSet::new();
    for header in &headers {
        let normalized: String = header
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if [
            "name",
            "firstname",
            "lastname",
            "fullname",
            "patientname",
            "dob",
            "dateofbirth",
            "birthdate",
            "ssn",
            "socialsecuritynumber",
            "email",
            "phone",
            "address",
            "medicalrecordnumber",
            "mrn",
            "emailaddress",
            "phonenumber",
            "telephone",
            "streetaddress",
            "address1",
            "address2",
            "nationalid",
            "passport",
            "passportnumber",
        ]
        .contains(&normalized.as_str())
        {
            return Err(format!("direct identifier column rejected: {header}").into());
        }
        if !seen.insert(header) {
            return Err(format!("duplicate CSV column: {header}").into());
        }
    }
    let mut indexes = BTreeMap::new();
    for (key, name) in &mapping.columns {
        let index = headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| format!("missing CSV column: {name}"))?;
        indexes.insert(key.as_str(), index);
    }
    let mut events = Vec::new();
    let mut observations: EpisodeObservations = BTreeMap::new();
    for row in reader.records() {
        let row = row?;
        let get = |key: &str| row.get(indexes[key]).unwrap_or("");
        let required = |key: &str| -> Result<String, Box<dyn Error>> {
            let value = get(key);
            if value.trim().is_empty() {
                return Err(format!("empty {key}").into());
            }
            Ok(value.to_owned())
        };
        let optional = |key: &str| {
            let value = get(key);
            if value.is_empty() {
                None
            } else {
                Some(value.to_owned())
            }
        };
        if mapping.columns.contains_key("observation_start_day") {
            let start = optional("observation_start_day");
            let end = optional("observation_end_day");
            let reason = optional("censoring_reason");
            let obs = if let Some(start) = start {
                Some((start.parse()?, end.map(|v| v.parse()).transpose()?, reason))
            } else {
                if end.is_some() || reason.is_some() {
                    return Err("observation fields require start day".into());
                }
                None
            };
            let key = (required("patient_id")?, required("episode_id")?);
            if let Some(previous) = observations.insert(key, obs.clone()) {
                if previous != obs {
                    return Err("inconsistent episode observation metadata".into());
                }
            }
        }
        let value = if mapping.columns.contains_key("value_present") {
            match get("value_present") {
                "true" => Some(get("value").to_owned()),
                "false" if get("value").is_empty() => None,
                _ => {
                    return Err(
                        "value_present must be true or false and false requires an empty value"
                            .into(),
                    )
                }
            }
        } else {
            optional("value")
        };
        events.push(Event {
            patient_id: required("patient_id")?,
            episode_id: required("episode_id")?,
            id: required("source_event_id")?,
            variable: required("variable")?,
            value,
            missing: optional("missing_reason"),
            event_day: required("event_day")?.parse()?,
            recording_day: required("recording_day")?.parse()?,
            provenance: required("provenance")?,
        });
    }
    events.sort_by(|a, b| {
        (&a.patient_id, &a.episode_id, &a.id).cmp(&(&b.patient_id, &b.episode_id, &b.id))
    });
    let observations: Vec<Observation> = observations
        .into_iter()
        .filter_map(|((patient_id, episode_id), o)| {
            o.map(|(start_day, end_day, censoring_reason)| Observation {
                patient_id,
                episode_id,
                start_day,
                end_day,
                censoring_reason,
            })
        })
        .collect();
    let fixture = Fixture {
        schema_version: if observations.is_empty() { "1" } else { "2" }.into(),
        events,
        observations,
    };
    validate(&mapping.study, &fixture)?;
    validate_identifiers(&fixture)?;
    Ok(fixture)
}

fn validate_identifiers(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    for event in &fixture.events {
        if [
            &event.patient_id,
            &event.episode_id,
            &event.id,
            &event.variable,
        ]
        .iter()
        .any(|v| v.trim().is_empty())
            || event.missing.as_ref().is_some_and(|v| v.trim().is_empty())
        {
            return Err("event identifiers, variable and missing reason must be nonempty".into());
        }
    }
    Ok(())
}

/// Serialize validated events as a typed Arrow record batch in Parquet form.
/// `value_original` retains textual equality semantics for numeric spellings.
pub fn write_parquet(
    fixture: &Fixture,
    study: &Study,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use std::{fs::File, sync::Arc};
    validate(study, fixture)?;
    validate_identifiers(fixture)?;
    let mut events: Vec<_> = fixture.events.iter().collect();
    events.sort_by(|a, b| {
        (&a.patient_id, &a.episode_id, &a.id).cmp(&(&b.patient_id, &b.episode_id, &b.id))
    });
    let types: BTreeMap<_, _> = study
        .variables
        .iter()
        .map(|v| (v.name.as_str(), v.kind.as_str()))
        .collect();
    let strings = |f: fn(&Event) -> &str| -> ArrayRef {
        Arc::new(StringArray::from(
            events.iter().map(|e| Some(f(e))).collect::<Vec<_>>(),
        ))
    };
    let typed = |kind: &str| {
        events
            .iter()
            .map(|e| {
                if types[e.variable.as_str()] == kind {
                    e.value.as_deref()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    };
    let observations: BTreeMap<_, _> = fixture
        .observations
        .iter()
        .map(|o| ((o.patient_id.as_str(), o.episode_id.as_str()), o))
        .collect();
    let observation = |e: &Event| {
        observations
            .get(&(e.patient_id.as_str(), e.episode_id.as_str()))
            .copied()
    };
    let columns: Vec<ArrayRef> = vec![
        strings(|e| &e.patient_id),
        strings(|e| &e.episode_id),
        strings(|e| &e.id),
        strings(|e| &e.variable),
        Arc::new(StringArray::from(typed("string"))),
        Arc::new(Int64Array::from(
            typed("integer")
                .iter()
                .map(|v| v.map(|s| s.parse::<i64>().expect("validated integer")))
                .collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            typed("number")
                .iter()
                .map(|v| v.map(|s| s.parse::<f64>().expect("validated number")))
                .collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            typed("boolean")
                .iter()
                .map(|v| v.map(|s| s.parse::<bool>().expect("validated boolean")))
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            events
                .iter()
                .map(|e| e.value.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            events
                .iter()
                .map(|e| e.missing.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            events.iter().map(|e| e.event_day).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            events.iter().map(|e| e.recording_day).collect::<Vec<_>>(),
        )),
        strings(|e| &e.provenance),
        Arc::new(Int64Array::from(
            events
                .iter()
                .map(|e| observation(e).map(|o| o.start_day))
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            events
                .iter()
                .map(|e| observation(e).and_then(|o| o.end_day))
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            events
                .iter()
                .map(|e| observation(e).and_then(|o| o.censoring_reason.as_deref()))
                .collect::<Vec<_>>(),
        )),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("patient_id", DataType::Utf8, false),
        Field::new("episode_id", DataType::Utf8, false),
        Field::new("source_event_id", DataType::Utf8, false),
        Field::new("variable", DataType::Utf8, false),
        Field::new("value_string", DataType::Utf8, true),
        Field::new("value_integer", DataType::Int64, true),
        Field::new("value_number", DataType::Float64, true),
        Field::new("value_boolean", DataType::Boolean, true),
        Field::new("value_original", DataType::Utf8, true),
        Field::new("missing_reason", DataType::Utf8, true),
        Field::new("event_day", DataType::Int64, false),
        Field::new("recording_day", DataType::Int64, false),
        Field::new("provenance", DataType::Utf8, false),
        Field::new("observation_start_day", DataType::Int64, true),
        Field::new("observation_end_day", DataType::Int64, true),
        Field::new("censoring_reason", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), columns)?;
    let mut writer = ArrowWriter::try_new(File::create(output)?, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Reconstruct events from canonical Parquet, checking types and original spelling.
pub fn read_parquet(path: &Path, study: &Study) -> Result<Fixture, Box<dyn Error>> {
    use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
    use arrow_schema::DataType;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let expected = [
        ("patient_id", DataType::Utf8),
        ("episode_id", DataType::Utf8),
        ("source_event_id", DataType::Utf8),
        ("variable", DataType::Utf8),
        ("value_string", DataType::Utf8),
        ("value_integer", DataType::Int64),
        ("value_number", DataType::Float64),
        ("value_boolean", DataType::Boolean),
        ("value_original", DataType::Utf8),
        ("missing_reason", DataType::Utf8),
        ("event_day", DataType::Int64),
        ("recording_day", DataType::Int64),
        ("provenance", DataType::Utf8),
        ("observation_start_day", DataType::Int64),
        ("observation_end_day", DataType::Int64),
        ("censoring_reason", DataType::Utf8),
    ];
    let schema = builder.schema();
    if schema.fields().len() != expected.len()
        || schema
            .fields()
            .iter()
            .zip(&expected)
            .any(|(f, (name, ty))| f.name() != name || f.data_type() != ty)
    {
        return Err("incompatible Parquet schema".into());
    }
    let kinds: BTreeMap<_, _> = study
        .variables
        .iter()
        .map(|v| (v.name.as_str(), v.kind.as_str()))
        .collect();
    let mut events = Vec::new();
    let mut observations: EpisodeObservations = BTreeMap::new();
    for batch in builder.build()? {
        let batch = batch?;
        let s = |i: usize| {
            batch
                .column(i)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("schema checked")
        };
        let integers = batch
            .column(5)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("schema checked");
        let numbers = batch
            .column(6)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("schema checked");
        let booleans = batch
            .column(7)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("schema checked");
        let days = batch
            .column(10)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("schema checked");
        let recording = batch
            .column(11)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("schema checked");
        let observation_start = batch
            .column(13)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("schema checked");
        let observation_end = batch
            .column(14)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("schema checked");
        for row in 0..batch.num_rows() {
            if [0, 1, 2, 3, 12].iter().any(|i| s(*i).is_null(row))
                || days.is_null(row)
                || recording.is_null(row)
            {
                return Err("null required Parquet field".into());
            }
            let observation = if observation_start.is_null(row) {
                if !observation_end.is_null(row) || !s(15).is_null(row) {
                    return Err("observation fields require start day".into());
                }
                None
            } else {
                Some((
                    observation_start.value(row),
                    if observation_end.is_null(row) {
                        None
                    } else {
                        Some(observation_end.value(row))
                    },
                    if s(15).is_null(row) {
                        None
                    } else {
                        Some(s(15).value(row).to_owned())
                    },
                ))
            };
            let key = (s(0).value(row).to_owned(), s(1).value(row).to_owned());
            if let Some(previous) = observations.insert(key, observation.clone()) {
                if previous != observation {
                    return Err("inconsistent episode observation metadata".into());
                }
            }
            let variable = s(3).value(row);
            let kind = kinds.get(variable).ok_or("unknown variable in Parquet")?;
            let original = if s(8).is_null(row) {
                None
            } else {
                Some(s(8).value(row).to_owned())
            };
            let populated = [
                !s(4).is_null(row),
                !integers.is_null(row),
                !numbers.is_null(row),
                !booleans.is_null(row),
            ];
            let matches = match (*kind, original.as_deref()) {
                (_, None) => !populated.iter().any(|v| *v),
                ("string", Some(v)) => {
                    populated == [true, false, false, false] && s(4).value(row) == v
                }
                ("integer", Some(v)) => {
                    populated == [false, true, false, false]
                        && v.parse::<i64>().ok() == Some(integers.value(row))
                }
                ("number", Some(v)) => {
                    populated == [false, false, true, false]
                        && v.parse::<f64>().ok() == Some(numbers.value(row))
                }
                ("boolean", Some(v)) => {
                    populated == [false, false, false, true]
                        && v.parse::<bool>().ok() == Some(booleans.value(row))
                }
                _ => false,
            };
            if !matches {
                return Err("typed value does not match original value and study".into());
            }
            events.push(Event {
                patient_id: s(0).value(row).into(),
                episode_id: s(1).value(row).into(),
                id: s(2).value(row).into(),
                variable: variable.into(),
                value: original,
                missing: if s(9).is_null(row) {
                    None
                } else {
                    Some(s(9).value(row).into())
                },
                event_day: days.value(row),
                recording_day: recording.value(row),
                provenance: s(12).value(row).into(),
            });
        }
    }
    let observations: Vec<Observation> = observations
        .into_iter()
        .filter_map(|((patient_id, episode_id), o)| {
            o.map(|(start_day, end_day, censoring_reason)| Observation {
                patient_id,
                episode_id,
                start_day,
                end_day,
                censoring_reason,
            })
        })
        .collect();
    let fixture = Fixture {
        schema_version: if observations.is_empty() { "1" } else { "2" }.into(),
        events,
        observations,
    };
    validate(study, &fixture)?;
    validate_identifiers(&fixture)?;
    Ok(fixture)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnSchema {
    pub name: String,
    pub data_type: String,
    pub nullable: bool,
}

/// Dataset contract recorded alongside the Parquet file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSchema {
    pub schema_version: String,
    pub study_fingerprint: String,
    pub mapping_fingerprint: String,
    pub mapping: CsvMapping,
    pub source_row_count: usize,
    pub data_fingerprint: String,
    pub columns: Vec<ColumnSchema>,
    pub adapter_version: String,
    pub creation_software: serde_yaml::Value,
}

pub fn dataset_schema(
    mapping: &CsvMapping,
    source_row_count: usize,
) -> Result<DatasetSchema, Box<dyn Error>> {
    validate_mapping(mapping)?;
    Ok(DatasetSchema {
        schema_version: "1".into(),
        study_fingerprint: crate::yaml_fingerprint(&mapping.study)?,
        mapping_fingerprint: crate::yaml_fingerprint(mapping)?,
        mapping: mapping.clone(),
        source_row_count,
        data_fingerprint: String::new(),
        columns: [
            ("patient_id", "string", false),
            ("episode_id", "string", false),
            ("source_event_id", "string", false),
            ("variable", "string", false),
            ("value_string", "string", true),
            ("value_integer", "int64", true),
            ("value_number", "float64", true),
            ("value_boolean", "boolean", true),
            ("value_original", "string", true),
            ("missing_reason", "string", true),
            ("event_day", "int64", false),
            ("recording_day", "int64", false),
            ("provenance", "string", false),
            ("observation_start_day", "int64", true),
            ("observation_end_day", "int64", true),
            ("censoring_reason", "string", true),
        ]
        .iter()
        .map(|(name, data_type, nullable)| ColumnSchema {
            name: (*name).into(),
            data_type: (*data_type).into(),
            nullable: *nullable,
        })
        .collect(),
        adapter_version: "1".into(),
        creation_software: serde_yaml::to_value(crate::software_identity()?)?,
    })
}

/// Verify the sidecar contract and reconstruct a fixture using the supplied study.
pub fn load_dataset(path: &Path, study: &Study) -> Result<Fixture, Box<dyn Error>> {
    let schema_path = path.parent().unwrap_or(Path::new(".")).join("schema.yaml");
    let schema: DatasetSchema = serde_yaml::from_str(&std::fs::read_to_string(schema_path)?)?;
    validate_mapping(&schema.mapping)?;
    if schema.schema_version != "1"
        || schema.adapter_version != "1"
        || schema.study_fingerprint != crate::yaml_fingerprint(study)?
        || schema.study_fingerprint != crate::yaml_fingerprint(&schema.mapping.study)?
        || schema.mapping_fingerprint != crate::yaml_fingerprint(&schema.mapping)?
        || schema.columns != dataset_schema(&schema.mapping, schema.source_row_count)?.columns
        || !schema.mapping.pre_deidentified
        || !schema.mapping.data_use_permitted
        || schema.mapping.permitted_data_use.trim().is_empty()
    {
        return Err("dataset schema or fingerprints do not match".into());
    }
    if schema.data_fingerprint != data_fingerprint(path)? {
        return Err("Parquet fingerprint does not match schema".into());
    }
    let fixture = read_parquet(path, study)?;
    if fixture.events.len() != schema.source_row_count {
        return Err("dataset row count does not match schema".into());
    }
    Ok(fixture)
}

#[derive(Debug, Serialize)]
pub struct VariableSummary {
    pub variable: String,
    pub observed: i64,
    pub missing: i64,
    pub absent_episodes: i64,
    pub mean: Option<f64>,
    pub standard_deviation: Option<f64>,
    pub minimum: Option<f64>,
    pub lower_quartile: Option<f64>,
    pub median: Option<f64>,
    pub upper_quartile: Option<f64>,
    pub maximum: Option<f64>,
}
#[derive(Debug, Serialize)]
pub struct Frequency {
    pub variable: String,
    pub value: String,
    pub count: i64,
}
#[derive(Debug, Serialize)]
pub struct TimingSummary {
    pub event_minimum: Option<i64>,
    pub event_median: Option<f64>,
    pub event_maximum: Option<i64>,
    pub recording_minimum: Option<i64>,
    pub recording_median: Option<f64>,
    pub recording_maximum: Option<i64>,
    pub recorded_before_event: i64,
    pub duplicate_event_ids: i64,
}
#[derive(Debug, Serialize)]
pub struct Inspection {
    pub schema_version: String,
    pub source_rows: i64,
    pub patients: i64,
    pub episodes: i64,
    pub variables: Vec<VariableSummary>,
    pub categorical_frequencies: Vec<Frequency>,
    pub missing_reasons: Vec<Frequency>,
    pub timing: TimingSummary,
    pub limitations: Vec<String>,
}

/// Run fixed, parameterized aggregate queries over a canonical Parquet file.
pub fn inspect(path: &Path, study: &Study) -> Result<Inspection, Box<dyn Error>> {
    read_parquet(path, study)?;
    let connection = duckdb::Connection::open_in_memory()?;
    let path = path.to_str().ok_or("Parquet path is not UTF-8")?;
    let (source_rows, patients, episodes): (i64, i64, i64) = connection.query_row(
        "SELECT count(*), count(DISTINCT patient_id), count(DISTINCT (patient_id, episode_id)) FROM read_parquet(?)", [path], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?)))?;
    let mut statement = connection.prepare("SELECT variable, count(*) FILTER (WHERE missing_reason IS NULL), count(*) FILTER (WHERE missing_reason IS NOT NULL), avg(coalesce(value_number, value_integer::DOUBLE)), stddev_samp(coalesce(value_number, value_integer::DOUBLE)), min(coalesce(value_number, value_integer::DOUBLE)), quantile_cont(coalesce(value_number, value_integer::DOUBLE), 0.25), quantile_cont(coalesce(value_number, value_integer::DOUBLE), 0.5), quantile_cont(coalesce(value_number, value_integer::DOUBLE), 0.75), max(coalesce(value_number, value_integer::DOUBLE)) FROM read_parquet(?) GROUP BY variable ORDER BY variable")?;
    let mut variables = statement
        .query_map([path], |row| {
            Ok(VariableSummary {
                variable: row.get(0)?,
                observed: row.get(1)?,
                missing: row.get(2)?,
                absent_episodes: 0,
                mean: row.get(3)?,
                standard_deviation: row.get(4)?,
                minimum: row.get(5)?,
                lower_quartile: row.get(6)?,
                median: row.get(7)?,
                upper_quartile: row.get(8)?,
                maximum: row.get(9)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    for variable in &study.variables {
        let absent: i64 = connection.query_row("SELECT count(*) FROM (SELECT DISTINCT patient_id, episode_id FROM read_parquet(?)) e WHERE NOT EXISTS (SELECT 1 FROM read_parquet(?) r WHERE r.patient_id = e.patient_id AND r.episode_id = e.episode_id AND r.variable = ?)", duckdb::params![path, path, variable.name], |row| row.get(0))?;
        if let Some(summary) = variables.iter_mut().find(|v| v.variable == variable.name) {
            summary.absent_episodes = absent;
        } else {
            variables.push(VariableSummary {
                variable: variable.name.clone(),
                observed: 0,
                missing: 0,
                absent_episodes: absent,
                mean: None,
                standard_deviation: None,
                minimum: None,
                lower_quartile: None,
                median: None,
                upper_quartile: None,
                maximum: None,
            });
        }
    }
    variables.sort_by(|a, b| a.variable.cmp(&b.variable));
    let mut category_query = connection.prepare("SELECT variable, coalesce(value_string, value_boolean::VARCHAR), count(*) FROM read_parquet(?) WHERE value_string IS NOT NULL OR value_boolean IS NOT NULL GROUP BY 1,2 ORDER BY 1,2 LIMIT 1000")?;
    let categorical_frequencies = category_query
        .query_map([path], |row| {
            Ok(Frequency {
                variable: row.get(0)?,
                value: row.get(1)?,
                count: row.get(2)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    let mut missing_query = connection.prepare("SELECT variable, missing_reason, count(*) FROM read_parquet(?) WHERE missing_reason IS NOT NULL GROUP BY 1,2 ORDER BY 1,2 LIMIT 1000")?;
    let missing_reasons = missing_query
        .query_map([path], |row| {
            Ok(Frequency {
                variable: row.get(0)?,
                value: row.get(1)?,
                count: row.get(2)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    let timing = connection.query_row("SELECT min(event_day), quantile_cont(event_day, 0.5), max(event_day), min(recording_day), quantile_cont(recording_day, 0.5), max(recording_day), count(*) FILTER (WHERE recording_day < event_day), count(*) - count(DISTINCT source_event_id) FROM read_parquet(?)", [path], |row| Ok(TimingSummary { event_minimum: row.get(0)?, event_median: row.get(1)?, event_maximum: row.get(2)?, recording_minimum: row.get(3)?, recording_median: row.get(4)?, recording_maximum: row.get(5)?, recorded_before_event: row.get(6)?, duplicate_event_ids: row.get(7)? }))?;
    Ok(Inspection { schema_version: "1".into(), source_rows, patients, episodes, variables, categorical_frequencies, missing_reasons, timing, limitations: vec!["Descriptive source-event summaries do not establish clinical validity, privacy, causality, or external validation.".into(), "Observed and missing counts are source events; absent counts are distinct patient-episode pairs with no source event and do not establish clinical absence or complete observation.".into(), "Frequency tables are limited to the first 1000 sorted combinations.".into(), "Numeric summaries convert integers to floating point and can lose precision.".into()] })
}

/// Export canonical events in stable order using the version 1 CSV headers.
pub fn export_csv(fixture: &Fixture, output: &Path) -> Result<(), Box<dyn Error>> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut writer = csv::Writer::from_writer(file);
    writer.write_record(
        REQUIRED
            .iter()
            .chain(OBSERVATION.iter())
            .chain(std::iter::once(&"value_present")),
    )?;
    let observations: BTreeMap<_, _> = fixture
        .observations
        .iter()
        .map(|o| ((o.patient_id.as_str(), o.episode_id.as_str()), o))
        .collect();
    let mut events: Vec<_> = fixture.events.iter().collect();
    events.sort_by(|a, b| {
        (&a.patient_id, &a.episode_id, &a.id).cmp(&(&b.patient_id, &b.episode_id, &b.id))
    });
    for e in events {
        let observation = observations.get(&(e.patient_id.as_str(), e.episode_id.as_str()));
        writer.write_record([
            e.patient_id.as_str(),
            &e.episode_id,
            &e.id,
            &e.variable,
            e.value.as_deref().unwrap_or(""),
            e.missing.as_deref().unwrap_or(""),
            &e.event_day.to_string(),
            &e.recording_day.to_string(),
            &e.provenance,
            &observation
                .map(|o| o.start_day.to_string())
                .unwrap_or_default(),
            &observation
                .and_then(|o| o.end_day)
                .map(|v| v.to_string())
                .unwrap_or_default(),
            observation
                .and_then(|o| o.censoring_reason.as_deref())
                .unwrap_or(""),
            if e.value.is_some() { "true" } else { "false" },
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub fn read_dataset_schema(path: &Path) -> Result<DatasetSchema, Box<dyn Error>> {
    let schema_path = path.parent().unwrap_or(Path::new(".")).join("schema.yaml");
    Ok(serde_yaml::from_str(&std::fs::read_to_string(
        schema_path,
    )?)?)
}

/// Identity fingerprint, not a cryptographic integrity or privacy guarantee.
pub fn data_fingerprint(path: &Path) -> Result<String, Box<dyn Error>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hash = 0xcbf29ce484222325u64;
    let mut buffer = [0; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        for byte in &buffer[..n] {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("fnv1a64-bytes:{hash:016x}"))
}

/// Export using the source mapping's column names so the same mapping can replay it.
pub fn export_mapped_csv(
    fixture: &Fixture,
    mapping: &CsvMapping,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    validate_mapping(mapping)?;
    validate(&mapping.study, fixture)?;
    validate_identifiers(fixture)?;
    if !fixture.observations.is_empty() && !mapping.columns.contains_key("observation_start_day") {
        return export_csv(fixture, output);
    }
    if fixture
        .events
        .iter()
        .any(|e| e.value.as_deref() == Some(""))
        && !mapping.columns.contains_key("value_present")
    {
        return export_csv(fixture, output);
    }
    let mut keys = REQUIRED.to_vec();
    if mapping.columns.contains_key("observation_start_day") {
        keys.extend_from_slice(OBSERVATION);
    }
    if mapping.columns.contains_key("value_present") {
        keys.push("value_present");
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut writer = csv::Writer::from_writer(file);
    writer.write_record(keys.iter().map(|k| mapping.columns[*k].as_str()))?;
    let observations: BTreeMap<_, _> = fixture
        .observations
        .iter()
        .map(|o| ((o.patient_id.as_str(), o.episode_id.as_str()), o))
        .collect();
    let mut events: Vec<_> = fixture.events.iter().collect();
    events.sort_by(|a, b| {
        (&a.patient_id, &a.episode_id, &a.id).cmp(&(&b.patient_id, &b.episode_id, &b.id))
    });
    for e in events {
        let obs = observations.get(&(e.patient_id.as_str(), e.episode_id.as_str()));
        let mut row = vec![
            e.patient_id.clone(),
            e.episode_id.clone(),
            e.id.clone(),
            e.variable.clone(),
            e.value.clone().unwrap_or_default(),
            e.missing.clone().unwrap_or_default(),
            e.event_day.to_string(),
            e.recording_day.to_string(),
            e.provenance.clone(),
        ];
        if mapping.columns.contains_key("observation_start_day") {
            row.push(obs.map(|o| o.start_day.to_string()).unwrap_or_default());
            row.push(
                obs.and_then(|o| o.end_day)
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            );
            row.push(
                obs.and_then(|o| o.censoring_reason.clone())
                    .unwrap_or_default(),
            );
        }
        if mapping.columns.contains_key("value_present") {
            row.push(e.value.is_some().to_string());
        }
        writer.write_record(row)?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_summary_reports_only_aggregate_group_metrics() {
        let dir = std::env::temp_dir().join(format!("janus-flat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fixture.csv");
        std::fs::write(
            &path,
            "no,arm,score,state\na,LD,1,x\nb,LD,NA,y\nc,NoLD,3,x\n",
        )
        .unwrap();
        let config = FlatCohortConfig {
            schema_version: "1".into(),
            allocation_column: "arm".into(),
            allocation_values: vec!["LD".into(), "NoLD".into()],
            split_seed: 41,
            development_proportion: 0.67,
            bootstrap_replicates: 100,
            bootstrap_confidence_level: 0.95,
            expected_source_columns: vec![
                "no".into(),
                "arm".into(),
                "score".into(),
                "state".into(),
            ],
            thresholds: FlatThresholds {
                max_missingness_rate_difference: 1.0,
                max_categorical_tvd: 1.0,
                max_numeric_quantile_difference: 1000.0,
            },
            variables: vec![
                FlatVariable {
                    column: "score".into(),
                    kind: "numeric".into(),
                    missing_policy: "missing".into(),
                    structural_absence_values: vec![],
                    allowed_values: vec![],
                },
                FlatVariable {
                    column: "state".into(),
                    kind: "categorical".into(),
                    missing_policy: "missing".into(),
                    structural_absence_values: vec![],
                    allowed_values: vec!["x".into(), "y".into()],
                },
            ],
        };
        let report = describe_flat_csv(&path, &config).unwrap();
        assert_eq!(report.total_patients, 3);
        assert_eq!(
            report.generated.iter().map(|g| g.patients).sum::<usize>(),
            report.split.holdout_patients
        );
        assert_eq!(report.generated_vs_holdout.len(), 4);
        let ld_metric = &report
            .fidelity
            .iter()
            .find(|g| g.group == "LD")
            .unwrap()
            .variables[0];
        assert!(ld_metric.bootstrap_intervals["missingness"].is_some());
        assert_eq!(ld_metric.valid_bootstrap_replicates["missingness"], 100);
        assert_eq!(
            serde_yaml::to_string(&report).unwrap(),
            serde_yaml::to_string(&describe_flat_csv(&path, &config).unwrap()).unwrap()
        );
        assert_eq!(
            report.benchmark.passed + report.benchmark.failed + report.benchmark.unavailable,
            4
        );
        assert_eq!(
            report.split.development_patients + report.split.holdout_patients,
            3
        );
        assert_eq!(report.split.groups["LD"], (1, 1));
        let ld_fidelity = report.fidelity.iter().find(|g| g.group == "LD").unwrap();
        assert_eq!(
            ld_fidelity.variables[0].absolute_quantile_differences["median"],
            None
        );
        assert_eq!(
            ld_fidelity.variables[1].categorical_total_variation_distance,
            Some(1.0)
        );
        let nold_fidelity = report.fidelity.iter().find(|g| g.group == "NoLD").unwrap();
        assert_eq!(
            nold_fidelity.variables[0].absolute_quantile_differences["median"],
            None
        );
        assert_eq!(
            report.partitions[0].patients + report.partitions[1].patients,
            3
        );
        for partition in &report.partitions {
            for group in &partition.groups {
                for variable in &group.variables {
                    assert_eq!(
                        variable.observed + variable.missing + variable.structurally_absent,
                        group.patients
                    );
                }
            }
        }
        assert_eq!(report.groups[0].patients, 2);
        assert_eq!(report.groups[0].variables[0].observed, 1);
        assert_eq!(report.groups[0].variables[0].missing, 1);
        assert_eq!(report.groups[0].variables[0].quantiles["median"], Some(1.0));
        let serialized = serde_yaml::to_string(&report).unwrap();
        assert!(!serialized.contains("patient_id"));
        assert!(!serialized.contains("source_rows"));
        assert!(describe_flat_csv(
            &path,
            &FlatCohortConfig {
                allocation_values: vec!["LD".into(), "NoLD".into()],
                ..config
            }
        )
        .is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn flat_summary_rejects_duplicate_ids_unknown_groups_and_duplicate_headers() {
        let dir = std::env::temp_dir().join(format!("janus-flat-invalid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fixture.csv");
        let config = FlatCohortConfig {
            schema_version: "1".into(),
            allocation_column: "arm".into(),
            allocation_values: vec!["LD".into(), "NoLD".into()],
            split_seed: 41,
            development_proportion: 0.8,
            bootstrap_replicates: 100,
            bootstrap_confidence_level: 0.95,
            expected_source_columns: vec!["no".into(), "arm".into(), "score".into()],
            thresholds: FlatThresholds {
                max_missingness_rate_difference: 0.25,
                max_categorical_tvd: 0.25,
                max_numeric_quantile_difference: 10.0,
            },
            variables: vec![FlatVariable {
                column: "score".into(),
                kind: "numeric".into(),
                missing_policy: "missing".into(),
                structural_absence_values: vec![],
                allowed_values: vec![],
            }],
        };
        std::fs::write(&path, "no,arm,score\na,LD,1\na,NoLD,2\n").unwrap();
        assert!(describe_flat_csv(&path, &config).is_err());
        std::fs::write(&path, "no,arm,score\na,other,1\n").unwrap();
        assert!(describe_flat_csv(&path, &config).is_err());
        std::fs::write(&path, "no,arm,score,score\na,LD,1,2\n").unwrap();
        assert!(describe_flat_csv(&path, &config).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn flat_summary_separates_explicit_structural_tokens_from_missing() {
        let dir = std::env::temp_dir().join(format!("janus-flat-states-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fixture.csv");
        std::fs::write(&path, "no,arm,value\na,LD,NA\nb,LD,NONE\nc,NoLD,4\n").unwrap();
        let config = FlatCohortConfig {
            schema_version: "1".into(),
            allocation_column: "arm".into(),
            allocation_values: vec!["LD".into(), "NoLD".into()],
            split_seed: 41,
            development_proportion: 0.5,
            bootstrap_replicates: 100,
            bootstrap_confidence_level: 0.95,
            expected_source_columns: vec!["no".into(), "arm".into(), "value".into()],
            thresholds: FlatThresholds {
                max_missingness_rate_difference: 0.25,
                max_categorical_tvd: 0.25,
                max_numeric_quantile_difference: 10.0,
            },
            variables: vec![FlatVariable {
                column: "value".into(),
                kind: "categorical".into(),
                missing_policy: "categorical_tokens".into(),
                structural_absence_values: vec!["NONE".into()],
                allowed_values: vec!["4".into()],
            }],
        };
        let report = describe_flat_csv(&path, &config).unwrap();
        let ld = &report
            .groups
            .iter()
            .find(|g| g.group == "LD")
            .unwrap()
            .variables[0];
        assert_eq!((ld.missing, ld.structurally_absent, ld.observed), (1, 1, 0));
        for partition in &report.partitions {
            for group in &partition.groups {
                for variable in &group.variables {
                    assert_eq!(
                        variable.observed + variable.missing + variable.structurally_absent,
                        group.patients
                    );
                }
            }
        }
        let invalid = FlatCohortConfig {
            variables: vec![FlatVariable {
                column: "value".into(),
                kind: "numeric".into(),
                missing_policy: "categorical_tokens".into(),
                structural_absence_values: vec!["NONE".into()],
                allowed_values: vec![],
            }],
            ..config
        };
        assert!(describe_flat_csv(&path, &invalid).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn flat_bootstrap_marks_zero_observed_denominators_unavailable() {
        let categorical = FlatVariable {
            column: "state".into(),
            kind: "categorical".into(),
            missing_policy: "missing".into(),
            structural_absence_values: vec![],
            allowed_values: vec!["x".into()],
        };
        let (intervals, valid) = flat_bootstrap_intervals(
            &[vec!["NA".into()]],
            &[vec!["x".into()]],
            0,
            &categorical,
            100,
            0.95,
            99,
        );
        assert!(intervals["missingness"].is_some());
        assert_eq!(valid["missingness"], 100);
        assert!(intervals["tvd"].is_none());
        assert_eq!(valid["tvd"], 0);
        let numeric = FlatVariable {
            column: "score".into(),
            kind: "numeric".into(),
            missing_policy: "missing".into(),
            structural_absence_values: vec![],
            allowed_values: vec![],
        };
        let (intervals, valid) = flat_bootstrap_intervals(
            &[vec!["NA".into()]],
            &[vec!["1".into()]],
            0,
            &numeric,
            100,
            0.95,
            99,
        );
        for key in ["q25", "median", "q75"] {
            assert!(intervals[key].is_none());
            assert_eq!(valid[key], 0);
        }
    }

    #[test]
    fn flat_summary_rejects_source_schema_and_category_drift() {
        let dir = std::env::temp_dir().join(format!("janus-flat-schema-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fixture.csv");
        std::fs::write(&path, "no,arm,state\na,LD,x\nb,NoLD,y\n").unwrap();
        let config = FlatCohortConfig {
            schema_version: "1".into(),
            allocation_column: "arm".into(),
            allocation_values: vec!["LD".into(), "NoLD".into()],
            split_seed: 2,
            development_proportion: 0.5,
            bootstrap_replicates: 100,
            bootstrap_confidence_level: 0.95,
            expected_source_columns: vec!["no".into(), "arm".into(), "state".into()],
            thresholds: FlatThresholds {
                max_missingness_rate_difference: 0.25,
                max_categorical_tvd: 0.25,
                max_numeric_quantile_difference: 10.0,
            },
            variables: vec![FlatVariable {
                column: "state".into(),
                kind: "categorical".into(),
                missing_policy: "missing".into(),
                structural_absence_values: vec![],
                allowed_values: vec!["x".into(), "y".into()],
            }],
        };
        assert!(describe_flat_csv(&path, &config).is_ok());
        std::fs::write(&path, "no,arm,state,extra\na,LD,x,1\nb,NoLD,y,2\n").unwrap();
        assert!(describe_flat_csv(&path, &config).is_err());
        std::fs::write(&path, "no,arm,state\na,LD,z\nb,NoLD,y\n").unwrap();
        assert!(describe_flat_csv(&path, &config).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
    use std::path::PathBuf;

    fn fictional_mapping() -> CsvMapping {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/mapping.yaml");
        serde_yaml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn rejects_duplicate_ids_timing_and_direct_identifiers() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let input = std::fs::read_to_string(root.join("examples/source.csv")).unwrap();
        let path =
            std::env::temp_dir().join(format!("janus-csv-invalid-{}.csv", std::process::id()));
        let mapping = fictional_mapping();
        let mut unapproved = mapping.clone();
        unapproved.pre_deidentified = false;
        assert!(read_csv(&root.join("examples/source.csv"), &unapproved).is_err());
        let mut prohibited = mapping.clone();
        prohibited.data_use_permitted = false;
        assert!(read_csv(&root.join("examples/source.csv"), &prohibited).is_err());
        let mut invalid_mapping = mapping.clone();
        invalid_mapping.columns.remove("provenance");
        assert!(read_csv(&root.join("examples/source.csv"), &invalid_mapping).is_err());
        let duplicate = format!("{}{}\n", input, input.lines().nth(1).unwrap());
        std::fs::write(&path, duplicate).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let direct = input.replacen("provenance", "provenance,email", 1);
        std::fs::write(&path, direct).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let bad_value = input.replacen(",exposure,true,", ",exposure,not_boolean,", 1);
        std::fs::write(&path, bad_value).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let invalid_integer = input.replacen(",baseline_severity,1,", ",baseline_severity,1.5,", 1);
        std::fs::write(&path, invalid_integer).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let mut numeric_mapping = mapping.clone();
        numeric_mapping
            .study
            .variables
            .iter_mut()
            .find(|v| v.name == "baseline_severity")
            .unwrap()
            .kind = "number".into();
        let invalid_number = input.replacen(",baseline_severity,1,", ",baseline_severity,NaN,", 1);
        std::fs::write(&path, invalid_number).unwrap();
        assert!(read_csv(&path, &numeric_mapping).is_err());
        let conflicting = input.replacen(",exposure,true,,", ",exposure,true,unknown,", 1);
        std::fs::write(&path, conflicting).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let no_provenance = input.replacen(",0,0,fictional_fixture", ",0,0,", 1);
        std::fs::write(&path, no_provenance).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        let bad_timing = input.replacen(",0,0,fictional_fixture", ",0,-1,fictional_fixture", 1);
        std::fs::write(&path, bad_timing).unwrap();
        assert!(read_csv(&path, &mapping).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn typed_values_and_explicit_missing_survive_round_trip() {
        let mapping = fictional_mapping();
        let mut study = mapping.study.clone();
        study.variables.push(crate::Variable {
            name: "measurement".into(),
            kind: "number".into(),
            role: Some(crate::VariableRole::Baseline),
        });
        let fixture = Fixture {
            schema_version: "1".into(),
            observations: vec![],
            events: vec![
                Event {
                    patient_id: "p".into(),
                    episode_id: "e".into(),
                    id: "index".into(),
                    variable: study.index.clone(),
                    value: Some("true".into()),
                    missing: None,
                    event_day: 0,
                    recording_day: 0,
                    provenance: "fictional".into(),
                },
                Event {
                    patient_id: "p".into(),
                    episode_id: "e".into(),
                    id: "number".into(),
                    variable: "measurement".into(),
                    value: Some("1.2500".into()),
                    missing: None,
                    event_day: 0,
                    recording_day: 0,
                    provenance: "fictional".into(),
                },
                Event {
                    patient_id: "p".into(),
                    episode_id: "e".into(),
                    id: "empty".into(),
                    variable: "treatment_group".into(),
                    value: Some(String::new()),
                    missing: None,
                    event_day: 0,
                    recording_day: 0,
                    provenance: "fictional".into(),
                },
                Event {
                    patient_id: "p".into(),
                    episode_id: "e".into(),
                    id: "missing".into(),
                    variable: "baseline_severity".into(),
                    value: None,
                    missing: Some("unknown".into()),
                    event_day: 0,
                    recording_day: 0,
                    provenance: "fictional".into(),
                },
            ],
        };
        let path = std::env::temp_dir().join(format!("janus-typed-{}.parquet", std::process::id()));
        write_parquet(&fixture, &study, &path).unwrap();
        let reversed_path = std::env::temp_dir().join(format!(
            "janus-typed-reversed-{}.parquet",
            std::process::id()
        ));
        let mut reversed = fixture.clone();
        reversed.events.reverse();
        write_parquet(&reversed, &study, &reversed_path).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            std::fs::read(&reversed_path).unwrap()
        );
        std::fs::remove_file(reversed_path).unwrap();
        let result = read_parquet(&path, &study).unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .find(|e| e.id == "number")
                .unwrap()
                .value
                .as_deref(),
            Some("1.2500")
        );
        assert_eq!(
            result
                .events
                .iter()
                .find(|e| e.id == "missing")
                .unwrap()
                .missing
                .as_deref(),
            Some("unknown")
        );
        assert!(!result
            .events
            .iter()
            .any(|e| e.variable == "baseline_comorbidity"));
        let csv_path =
            std::env::temp_dir().join(format!("janus-empty-value-{}.csv", std::process::id()));
        export_csv(&result, &csv_path).unwrap();
        let mut csv_mapping = mapping.clone();
        csv_mapping.study = study;
        csv_mapping
            .columns
            .insert("value_present".into(), "value_present".into());
        let replay = read_csv(&csv_path, &csv_mapping).unwrap();
        assert_eq!(
            replay
                .events
                .iter()
                .find(|e| e.id == "empty")
                .unwrap()
                .value
                .as_deref(),
            Some("")
        );
        std::fs::remove_file(csv_path).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_incompatible_study_and_malformed_parquet() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mapping = fictional_mapping();
        let fixture = read_csv(&root.join("examples/source.csv"), &mapping).unwrap();
        let path = std::env::temp_dir().join(format!(
            "janus-invalid-parquet-{}.parquet",
            std::process::id()
        ));
        write_parquet(&fixture, &mapping.study, &path).unwrap();
        let mut incompatible = mapping.study.clone();
        incompatible
            .variables
            .iter_mut()
            .find(|v| v.name == "baseline_severity")
            .unwrap()
            .kind = "string".into();
        assert!(read_parquet(&path, &incompatible).is_err());
        std::fs::write(&path, b"not parquet").unwrap();
        assert!(read_parquet(&path, &mapping.study).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn observation_metadata_round_trips() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mapping = fictional_mapping();
        let fixture: Fixture = serde_yaml::from_str(
            &std::fs::read_to_string(root.join("examples/fixture-observation-v2.yaml")).unwrap(),
        )
        .unwrap();
        let path =
            std::env::temp_dir().join(format!("janus-observation-{}.parquet", std::process::id()));
        write_parquet(&fixture, &mapping.study, &path).unwrap();
        let result = read_parquet(&path, &mapping.study).unwrap();
        let mut expected = fixture
            .observations
            .iter()
            .map(|o| {
                (
                    &o.patient_id,
                    &o.episode_id,
                    o.start_day,
                    o.end_day,
                    &o.censoring_reason,
                )
            })
            .collect::<Vec<_>>();
        let mut actual = result
            .observations
            .iter()
            .map(|o| {
                (
                    &o.patient_id,
                    &o.episode_id,
                    o.start_day,
                    o.end_day,
                    &o.censoring_reason,
                )
            })
            .collect::<Vec<_>>();
        expected.sort();
        actual.sort();
        assert_eq!(expected, actual);
        let csv_path =
            std::env::temp_dir().join(format!("janus-observation-{}.csv", std::process::id()));
        export_csv(&result, &csv_path).unwrap();
        let mut csv_mapping = mapping.clone();
        for column in OBSERVATION {
            csv_mapping
                .columns
                .insert((*column).into(), (*column).into());
        }
        let replay = read_csv(&csv_path, &csv_mapping).unwrap();
        assert_eq!(
            crate::fixture_fingerprint(&result).unwrap(),
            crate::fixture_fingerprint(&replay).unwrap()
        );
        std::fs::remove_file(csv_path).unwrap();
        let mapped_path = std::env::temp_dir().join(format!(
            "janus-mapped-observation-{}.csv",
            std::process::id()
        ));
        for value in csv_mapping.columns.values_mut() {
            *value = format!("mapped_{value}");
        }
        export_mapped_csv(&result, &csv_mapping, &mapped_path).unwrap();
        let mapped_replay = read_csv(&mapped_path, &csv_mapping).unwrap();
        assert_eq!(
            crate::fixture_fingerprint(&result).unwrap(),
            crate::fixture_fingerprint(&mapped_replay).unwrap()
        );
        std::fs::remove_file(mapped_path).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn fictional_csv_round_trips_typed_parquet() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mapping: CsvMapping = serde_yaml::from_str(
            &std::fs::read_to_string(root.join("examples/mapping.yaml")).unwrap(),
        )
        .unwrap();
        let fixture = read_csv(&root.join("examples/source.csv"), &mapping).unwrap();
        let path =
            std::env::temp_dir().join(format!("janus-tabular-test-{}.parquet", std::process::id()));
        write_parquet(&fixture, &mapping.study, &path).unwrap();
        let recovered = read_parquet(&path, &mapping.study).unwrap();
        assert_eq!(
            crate::fixture_fingerprint(&fixture).unwrap(),
            crate::fixture_fingerprint(&recovered).unwrap()
        );
        let report = inspect(&path, &mapping.study).unwrap();
        assert_eq!(report.source_rows, fixture.events.len() as i64);
        assert_eq!(report.patients, 2);
        assert_eq!(report.episodes, 3);
        let severity = report
            .variables
            .iter()
            .find(|v| v.variable == "baseline_severity")
            .unwrap();
        assert_eq!(severity.observed, 3);
        assert_eq!(severity.absent_episodes, 0);
        assert_eq!(severity.median, Some(1.0));
        assert!((severity.mean.unwrap() - 4.0 / 3.0).abs() < 1e-12);
        assert!((severity.standard_deviation.unwrap() - (1.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(severity.lower_quartile, Some(1.0));
        assert_eq!(severity.upper_quartile, Some(1.5));
        assert!(report
            .missing_reasons
            .iter()
            .any(|f| f.variable == "outcome" && f.value == "not_recorded"));
        assert!(report
            .categorical_frequencies
            .iter()
            .any(|f| f.variable == "treatment_group" && f.value == "standard"));
        assert_eq!(report.timing.event_minimum, Some(0));
        assert_eq!(report.timing.event_maximum, Some(410));
        assert_eq!(report.timing.recording_maximum, Some(410));
        assert_eq!(report.timing.recorded_before_event, 0);
        assert_eq!(report.timing.duplicate_event_ids, 0);
        let mut study_with_absent = mapping.study.clone();
        study_with_absent.variables.push(crate::Variable {
            name: "unrecorded".into(),
            kind: "string".into(),
            role: Some(crate::VariableRole::Baseline),
        });
        let with_absence = inspect(&path, &study_with_absent).unwrap();
        let absent = with_absence
            .variables
            .iter()
            .find(|v| v.variable == "unrecorded")
            .unwrap();
        assert_eq!(absent.absent_episodes, 3);
        assert_eq!(absent.missing, 0);
        std::fs::remove_file(path).unwrap();
    }
}
