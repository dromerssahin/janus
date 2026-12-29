//! Individual-record clinical, algebraic, hemodynamic, and procedural coherence auditing.
//!
//! Evaluates declarative hard invariants and soft plausibility diagnostics directly on in-memory
//! cohort rows, and optionally applies contract-driven deterministic post-derivation for
//! derived and duplicate columns while preserving missingness (`"NA"`).

use crate::{
    candidate::{token_is_missing, Row},
    Error,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Exact duplicate column equality rule (including matching missingness state).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DuplicateRule {
    pub id: String,
    /// Target duplicate column synced from `col_b` during deterministic derivation.
    pub col_a: String,
    /// Canonical source column.
    pub col_b: String,
    #[serde(default = "default_dup_tol")]
    pub tolerance: f64,
}

fn default_dup_tol() -> f64 {
    1e-6
}

/// Supported deterministic algebraic derivation formulas.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FormulaKind {
    CircleAreaFromDiameter {
        diameter_col: String,
    },
    Difference {
        minuend: String,
        subtrahend: String,
    },
    PercentChange {
        current: String,
        baseline: String,
    },
    ProportionChange {
        current: String,
        baseline: String,
    },
    MeanCentered {
        raw_col: String,
        center_offset: f64,
    },
}

/// Algebraic formula invariant relating a derived column to source columns.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FormulaRule {
    pub id: String,
    pub target: String,
    pub formula: FormulaKind,
    pub tolerance: f64,
    /// When `true`, deterministic post-derivation preserves existing `"NA"` tokens on `target`
    /// (for optional follow-up derived fields where source availability may differ).
    #[serde(default)]
    pub preserve_target_missing: bool,
}

/// Deterministic categorical mapping rule (`source_col -> allowed target_col values`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MappingRule {
    pub id: String,
    pub source_col: String,
    pub target_col: String,
    pub allowed_map: BTreeMap<String, Vec<String>>,
}

/// Structural non-applicability rule (`target_col` may be non-NA only for allowed `condition_col` values).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConditionalPresenceRule {
    pub id: String,
    pub target_col: String,
    pub condition_col: String,
    pub allowed_when_present: Vec<String>,
}

/// Co-missingness parity rule requiring `col_a` and `col_b` to be both observed or both `"NA"`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MissingParityRule {
    pub id: String,
    pub col_a: String,
    pub col_b: String,
}

/// Conditional numeric equality rule evaluated strictly on rows where both columns are finite non-NA.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConditionalEqualityRule {
    pub id: String,
    pub trigger_col: String,
    pub trigger_value: f64,
    pub target_col: String,
    pub expected_value: f64,
    pub tolerance: f64,
    #[serde(default = "default_true")]
    pub bidirectional: bool,
}

fn default_true() -> bool {
    true
}

/// Comparison operator for soft anatomical plausibility diagnostics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SoftOp {
    Gte,
    Gt,
}

/// Non-hard clinical frequency diagnostic reported separately from hard invariant violations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SoftPlausibilityRule {
    pub id: String,
    pub col_a: String,
    pub col_b: String,
    pub operator: SoftOp,
}

/// Declarative row-level coherence specification (YAML or JSON).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct RowCoherenceSpec {
    pub schema_version: String,
    pub contract_id: String,
    #[serde(default)]
    pub duplicate_rules: Vec<DuplicateRule>,
    #[serde(default)]
    pub formula_rules: Vec<FormulaRule>,
    #[serde(default)]
    pub mapping_rules: Vec<MappingRule>,
    #[serde(default)]
    pub conditional_presence_rules: Vec<ConditionalPresenceRule>,
    #[serde(default)]
    pub missing_parity_rules: Vec<MissingParityRule>,
    #[serde(default)]
    pub conditional_equality_rules: Vec<ConditionalEqualityRule>,
    #[serde(default)]
    pub soft_plausibility_rules: Vec<SoftPlausibilityRule>,
}

impl RowCoherenceSpec {
    /// Collect every column referenced by any duplicate, formula, mapping, conditional-presence,
    /// missing-parity, conditional-equality, or soft-plausibility rule in this specification.
    pub fn required_columns(&self) -> BTreeSet<String> {
        let mut req = BTreeSet::new();
        for r in &self.duplicate_rules {
            req.insert(r.col_a.clone());
            req.insert(r.col_b.clone());
        }
        for r in &self.formula_rules {
            req.insert(r.target.clone());
            match &r.formula {
                FormulaKind::CircleAreaFromDiameter { diameter_col } => {
                    req.insert(diameter_col.clone());
                }
                FormulaKind::Difference {
                    minuend,
                    subtrahend,
                } => {
                    req.insert(minuend.clone());
                    req.insert(subtrahend.clone());
                }
                FormulaKind::PercentChange { current, baseline }
                | FormulaKind::ProportionChange { current, baseline } => {
                    req.insert(current.clone());
                    req.insert(baseline.clone());
                }
                FormulaKind::MeanCentered { raw_col, .. } => {
                    req.insert(raw_col.clone());
                }
            }
        }
        for r in &self.mapping_rules {
            req.insert(r.source_col.clone());
            req.insert(r.target_col.clone());
        }
        for r in &self.conditional_presence_rules {
            req.insert(r.target_col.clone());
            req.insert(r.condition_col.clone());
        }
        for r in &self.missing_parity_rules {
            req.insert(r.col_a.clone());
            req.insert(r.col_b.clone());
        }
        for r in &self.conditional_equality_rules {
            req.insert(r.trigger_col.clone());
            req.insert(r.target_col.clone());
        }
        for r in &self.soft_plausibility_rules {
            req.insert(r.col_a.clone());
            req.insert(r.col_b.clone());
        }
        req
    }

    /// Validate spec version, contract ID, non-empty cohort, row schema consistency, and presence
    /// of every column required by this contract.
    pub fn validate_schema(&self, rows: &[Row]) -> Result<(), Error> {
        if self.schema_version != "1" || self.contract_id.trim().is_empty() {
            return Err(Error::Input(
                "invalid row coherence spec version or contract_id".into(),
            ));
        }
        let hard_rule_count = self.duplicate_rules.len()
            + self.formula_rules.len()
            + self.mapping_rules.len()
            + self.conditional_presence_rules.len()
            + self.missing_parity_rules.len()
            + self.conditional_equality_rules.len();
        if hard_rule_count == 0 {
            return Err(Error::Input(format!(
                "row coherence spec '{}' contains zero hard rules",
                self.contract_id
            )));
        }
        if rows.is_empty() {
            return Err(Error::Input(
                "cannot audit coherence on empty cohort".into(),
            ));
        }
        let header: BTreeSet<&str> = rows[0].fields.keys().map(String::as_str).collect();
        let required = self.required_columns();
        let missing: Vec<String> = required
            .into_iter()
            .filter(|col| !header.contains(col.as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(Error::Input(format!(
                "incompatible dataset schema for contract '{}': missing required column(s): {}",
                self.contract_id,
                missing.join(", ")
            )));
        }
        for (idx, row) in rows.iter().enumerate().skip(1) {
            if row.fields.len() != rows[0].fields.len()
                || !row.fields.keys().eq(rows[0].fields.keys())
            {
                return Err(Error::Input(format!(
                    "row {idx} schema does not match row 0 for contract '{}'",
                    self.contract_id
                )));
            }
        }
        Ok(())
    }
}

/// Per-rule aggregate violation summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuleViolationSummary {
    pub rule_id: String,
    pub category: String,
    /// `"evaluated"`, `"unevaluable"` (0 applicable rows), or `"suppressed_small_cell"`.
    pub status: String,
    pub applicable_rows: Option<usize>,
    pub violating_rows: Option<usize>,
    pub violation_rate: Option<f64>,
}

/// Per-rule accounting for deterministic post-derivation changes (`None` = suppressed small cell).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuleDerivationCounts {
    pub rule_id: String,
    pub target: String,
    pub unchanged_valid: Option<usize>,
    pub corrected_value: Option<usize>,
    pub newly_missing_from_observed: Option<usize>,
    pub remained_missing: Option<usize>,
}

/// Aggregate accounting distinguishing genuine formula repairs from newly introduced `"NA"`s.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DerivationAuditSummary {
    pub total_observed_targets_before: Option<usize>,
    pub total_corrected_values: Option<usize>,
    pub total_newly_missing_from_observed: Option<usize>,
    pub total_unchanged_valid: Option<usize>,
    pub total_remained_missing: Option<usize>,
    pub newly_missing_rate_among_observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppressed_min_count: Option<usize>,
    pub per_rule: Vec<RuleDerivationCounts>,
}

impl DerivationAuditSummary {
    /// Apply complementary small-cell suppression (`1..min_count` and remainders `total - count`
    /// in `1..min_count`) across per-rule derivation counts and aggregate totals.
    pub fn suppress_small_cells(&mut self, min_count: usize, total_rows: usize) {
        if min_count <= 1 {
            return;
        }
        self.suppressed_min_count = Some(min_count);
        for pr in &mut self.per_rule {
            let u = pr.unchanged_valid.unwrap_or(0);
            let c = pr.corrected_value.unwrap_or(0);
            let n = pr.newly_missing_from_observed.unwrap_or(0);
            let m = pr.remained_missing.unwrap_or(0);
            let denom = total_rows.max(u + c + n + m);
            let any_small = [u, c, n, m]
                .into_iter()
                .any(|v| is_small_or_complementary_small(v, denom, min_count));
            if any_small {
                // Mask the smallest/complementary-sensitive counts; if only two non-zero buckets
                // exist, masking all four eliminates exact subtraction recovery.
                if is_small_or_complementary_small(u, denom, min_count)
                    || is_small_or_complementary_small(c, denom, min_count)
                    || is_small_or_complementary_small(n, denom, min_count)
                    || is_small_or_complementary_small(m, denom, min_count)
                {
                    let non_zero = [u, c, n, m].into_iter().filter(|&v| v > 0).count();
                    if is_small_or_complementary_small(u, denom, min_count) || (non_zero <= 2 && any_small) {
                        pr.unchanged_valid = None;
                    }
                    if is_small_or_complementary_small(c, denom, min_count) || (non_zero <= 2 && any_small) {
                        pr.corrected_value = None;
                    }
                    if is_small_or_complementary_small(n, denom, min_count) || (non_zero <= 2 && any_small) {
                        pr.newly_missing_from_observed = None;
                    }
                    if is_small_or_complementary_small(m, denom, min_count) || (non_zero <= 2 && any_small) {
                        pr.remained_missing = None;
                    }
                }
                // Secondary complementary safeguard: ensure no single masked bucket is recoverable
                // from denom minus the remaining three unmasked values, never picking a 0 bucket.
                let none_cnt = [
                    pr.unchanged_valid,
                    pr.corrected_value,
                    pr.newly_missing_from_observed,
                    pr.remained_missing,
                ]
                .into_iter()
                .filter(Option::is_none)
                .count();
                if none_cnt == 1 {
                    let partner = [
                        (0usize, pr.unchanged_valid),
                        (1usize, pr.corrected_value),
                        (2usize, pr.newly_missing_from_observed),
                        (3usize, pr.remained_missing),
                    ]
                    .into_iter()
                    .filter_map(|(idx, val)| val.filter(|&v| v >= min_count).map(|v| (v, idx)))
                    .min();
                    match partner {
                        Some((_, 0)) => pr.unchanged_valid = None,
                        Some((_, 1)) => pr.corrected_value = None,
                        Some((_, 2)) => pr.newly_missing_from_observed = None,
                        Some((_, 3)) => pr.remained_missing = None,
                        _ => {
                            pr.unchanged_valid = None;
                            pr.corrected_value = None;
                            pr.newly_missing_from_observed = None;
                            pr.remained_missing = None;
                        }
                    }
                }
            }
        }
        let tot_all = self.total_unchanged_valid.unwrap_or(0)
            + self.total_corrected_values.unwrap_or(0)
            + self.total_newly_missing_from_observed.unwrap_or(0)
            + self.total_remained_missing.unwrap_or(0);
        let obs_before = self.total_observed_targets_before.unwrap_or(0);
        let corr = self.total_corrected_values.unwrap_or(0);
        let nmiss = self.total_newly_missing_from_observed.unwrap_or(0);
        let unch = self.total_unchanged_valid.unwrap_or(0);
        let rmiss = self.total_remained_missing.unwrap_or(0);
        let obs_small = is_small_or_complementary_small(obs_before, tot_all, min_count);
        let corr_small = is_small_or_complementary_small(corr, tot_all, min_count);
        let nmiss_small = is_small_or_complementary_small(nmiss, tot_all, min_count);
        let unch_small = is_small_or_complementary_small(unch, tot_all, min_count);
        let rmiss_small = is_small_or_complementary_small(rmiss, tot_all, min_count);
        if obs_small || corr_small || nmiss_small || unch_small || rmiss_small {
            if corr_small {
                self.total_corrected_values = None;
            }
            if nmiss_small {
                self.total_newly_missing_from_observed = None;
                self.newly_missing_rate_among_observed = None;
            }
            if unch_small {
                self.total_unchanged_valid = None;
            }
            if rmiss_small {
                self.total_remained_missing = None;
            }
            if obs_small {
                self.total_observed_targets_before = None;
                self.newly_missing_rate_among_observed = None;
            }
            // Complementary check across total buckets so subtraction cannot recover a masked count.
            let masked = [
                self.total_unchanged_valid.is_none(),
                self.total_corrected_values.is_none(),
                self.total_newly_missing_from_observed.is_none(),
                self.total_remained_missing.is_none(),
            ]
            .into_iter()
            .filter(|&b| b)
            .count();
            if masked == 1 {
                let partner = [
                    (0usize, self.total_unchanged_valid),
                    (1usize, self.total_corrected_values),
                    (2usize, self.total_newly_missing_from_observed),
                    (3usize, self.total_remained_missing),
                ]
                .into_iter()
                .filter_map(|(idx, val)| val.filter(|&v| v >= min_count).map(|v| (v, idx)))
                .min();
                match partner {
                    Some((_, 0)) => self.total_unchanged_valid = None,
                    Some((_, 1)) => self.total_corrected_values = None,
                    Some((_, 2)) => {
                        self.total_newly_missing_from_observed = None;
                        self.newly_missing_rate_among_observed = None;
                    }
                    Some((_, 3)) => self.total_remained_missing = None,
                    _ => {
                        self.total_unchanged_valid = None;
                        self.total_corrected_values = None;
                        self.total_newly_missing_from_observed = None;
                        self.total_remained_missing = None;
                        self.newly_missing_rate_among_observed = None;
                    }
                }
            }
            if self.total_unchanged_valid.is_none()
                || self.total_corrected_values.is_none()
                || self.total_newly_missing_from_observed.is_none()
            {
                self.total_observed_targets_before = None;
                self.newly_missing_rate_among_observed = None;
            }
        }
    }
}

/// Aggregate individual-record coherence audit report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RowCoherenceReport {
    pub contract_id: String,
    pub total_rows: usize,
    pub rows_with_any_hard_violation: usize,
    pub row_hard_violation_rate: f64,
    pub rows_with_algebraic_violation: usize,
    pub row_algebraic_violation_rate: f64,
    pub rows_with_procedural_violation: usize,
    pub row_procedural_violation_rate: f64,
    pub unevaluable_rule_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppressed_min_count: Option<usize>,
    pub per_rule: Vec<RuleViolationSummary>,
    pub soft_diagnostics: Vec<RuleViolationSummary>,
}

fn is_small_or_complementary_small(count: usize, total: usize, min_count: usize) -> bool {
    (count > 0 && count < min_count) || (total > count && (total - count) < min_count)
}

impl RowCoherenceReport {
    /// Suppress small counts (`1..min_count`) and complementary small remainders (`total - count`
    /// in `1..min_count`) in both `per_rule` and `soft_diagnostics`.
    pub fn suppress_small_cells(&mut self, min_count: usize) {
        if min_count <= 1 {
            return;
        }
        self.suppressed_min_count = Some(min_count);
        for rule in self.per_rule.iter_mut().chain(self.soft_diagnostics.iter_mut()) {
            let (Some(a), Some(v)) = (rule.applicable_rows, rule.violating_rows) else {
                continue;
            };
            if a == 0 {
                continue;
            }
            let app_small = is_small_or_complementary_small(a, self.total_rows, min_count);
            let viol_small = is_small_or_complementary_small(v, a, min_count);
            if app_small || viol_small {
                rule.status = "suppressed_small_cell".to_string();
                rule.applicable_rows = None;
                rule.violating_rows = None;
                rule.violation_rate = None;
            }
        }
    }
}

fn parse_finite(row: &Row, col: &str) -> Option<f64> {
    let raw = row.get(col)?.trim();
    if token_is_missing(raw) {
        return None;
    }
    raw.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn evaluate_formula(row: &Row, formula: &FormulaKind) -> Option<f64> {
    match formula {
        FormulaKind::CircleAreaFromDiameter { diameter_col } => {
            let d = parse_finite(row, diameter_col)?;
            Some(std::f64::consts::PI * (d * 0.5).powi(2))
        }
        FormulaKind::Difference {
            minuend,
            subtrahend,
        } => {
            let a = parse_finite(row, minuend)?;
            let b = parse_finite(row, subtrahend)?;
            Some(a - b)
        }
        FormulaKind::PercentChange { current, baseline } => {
            let a = parse_finite(row, current)?;
            let b = parse_finite(row, baseline)?;
            (b.abs() > 1e-12).then(|| (a - b) / b * 100.0)
        }
        FormulaKind::ProportionChange { current, baseline } => {
            let a = parse_finite(row, current)?;
            let b = parse_finite(row, baseline)?;
            (b.abs() > 1e-12).then(|| (a - b) / b)
        }
        FormulaKind::MeanCentered {
            raw_col,
            center_offset,
        } => {
            let x = parse_finite(row, raw_col)?;
            Some(x - *center_offset)
        }
    }
}

fn make_summary(rule_id: &str, category: &str, applicable: usize, violating: usize) -> RuleViolationSummary {
    if applicable == 0 {
        RuleViolationSummary {
            rule_id: rule_id.to_string(),
            category: category.to_string(),
            status: "unevaluable".to_string(),
            applicable_rows: Some(0),
            violating_rows: Some(0),
            violation_rate: None,
        }
    } else {
        RuleViolationSummary {
            rule_id: rule_id.to_string(),
            category: category.to_string(),
            status: "evaluated".to_string(),
            applicable_rows: Some(applicable),
            violating_rows: Some(violating),
            violation_rate: Some(violating as f64 / applicable as f64),
        }
    }
}

/// Audit individual records against all declared algebraic, duplicate, procedural, and soft rules.
pub fn audit_row_coherence(rows: &[Row], spec: &RowCoherenceSpec) -> Result<RowCoherenceReport, Error> {
    spec.validate_schema(rows)?;
    let n = rows.len();
    let mut any_hard = vec![false; n];
    let mut any_alg = vec![false; n];
    let mut any_proc = vec![false; n];
    let mut per_rule = Vec::new();
    let mut soft_diagnostics = Vec::new();

    for rule in &spec.duplicate_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            applicable += 1;
            let raw_a = row.get(&rule.col_a).unwrap_or("").trim();
            let raw_b = row.get(&rule.col_b).unwrap_or("").trim();
            let miss_a = token_is_missing(raw_a);
            let miss_b = token_is_missing(raw_b);
            let ok = if miss_a && miss_b {
                true
            } else if miss_a != miss_b {
                false
            } else if let (Ok(fa), Ok(fb)) = (raw_a.parse::<f64>(), raw_b.parse::<f64>()) {
                fa.is_finite() && fb.is_finite() && (fa - fb).abs() <= rule.tolerance
            } else {
                raw_a == raw_b
            };
            if !ok {
                violating += 1;
                any_hard[i] = true;
                any_alg[i] = true;
            }
        }
        per_rule.push(make_summary(&rule.id, "algebraic_duplicate", applicable, violating));
    }

    for rule in &spec.formula_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let raw_target = row.get(&rule.target).unwrap_or("").trim();
            if token_is_missing(raw_target) {
                continue;
            }
            let Some(obs) = parse_finite(row, &rule.target) else {
                // Non-numeric non-missing target is an explicit algebraic violation, not skipped.
                applicable += 1;
                violating += 1;
                any_hard[i] = true;
                any_alg[i] = true;
                continue;
            };
            let expected = evaluate_formula(row, &rule.formula);
            applicable += 1;
            let ok = expected.is_some_and(|exp| exp.is_finite() && (obs - exp).abs() <= rule.tolerance);
            if !ok {
                violating += 1;
                any_hard[i] = true;
                any_alg[i] = true;
            }
        }
        per_rule.push(make_summary(&rule.id, "algebraic_formula", applicable, violating));
    }

    for rule in &spec.mapping_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let src = row.get(&rule.source_col).unwrap_or("").trim();
            let tgt = row.get(&rule.target_col).unwrap_or("").trim();
            if token_is_missing(src) || token_is_missing(tgt) {
                continue;
            }
            applicable += 1;
            let ok = rule
                .allowed_map
                .get(src)
                .is_some_and(|allowed| allowed.iter().any(|v| v == tgt));
            if !ok {
                violating += 1;
                any_hard[i] = true;
                any_proc[i] = true;
            }
        }
        per_rule.push(make_summary(&rule.id, "procedural_mapping", applicable, violating));
    }

    for rule in &spec.conditional_presence_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let tgt = row.get(&rule.target_col).unwrap_or("").trim();
            if token_is_missing(tgt) {
                continue;
            }
            applicable += 1;
            let cond = row.get(&rule.condition_col).unwrap_or("").trim();
            let ok = !token_is_missing(cond)
                && rule.allowed_when_present.iter().any(|v| v == cond);
            if !ok {
                violating += 1;
                any_hard[i] = true;
                any_proc[i] = true;
            }
        }
        per_rule.push(make_summary(
            &rule.id,
            "procedural_structural_absence",
            applicable,
            violating,
        ));
    }

    for rule in &spec.missing_parity_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            applicable += 1;
            let miss_a = token_is_missing(row.get(&rule.col_a).unwrap_or(""));
            let miss_b = token_is_missing(row.get(&rule.col_b).unwrap_or(""));
            if miss_a != miss_b {
                violating += 1;
                any_hard[i] = true;
                any_proc[i] = true;
            }
        }
        per_rule.push(make_summary(
            &rule.id,
            "procedural_missing_parity",
            applicable,
            violating,
        ));
    }

    for rule in &spec.conditional_equality_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let (Some(a), Some(b)) = (
                parse_finite(row, &rule.trigger_col),
                parse_finite(row, &rule.target_col),
            ) else {
                continue;
            };
            let trig_hit = (a - rule.trigger_value).abs() <= rule.tolerance;
            let tgt_hit = (b - rule.expected_value).abs() <= rule.tolerance;
            if trig_hit || (rule.bidirectional && tgt_hit) {
                applicable += 1;
                let ok = if rule.bidirectional {
                    trig_hit == tgt_hit
                } else {
                    !trig_hit || tgt_hit
                };
                if !ok {
                    violating += 1;
                    any_hard[i] = true;
                    any_proc[i] = true;
                }
            }
        }
        per_rule.push(make_summary(
            &rule.id,
            "procedural_conditional_equality",
            applicable,
            violating,
        ));
    }

    for rule in &spec.soft_plausibility_rules {
        let mut applicable = 0usize;
        let mut violating = 0usize;
        for row in rows {
            let (Some(a), Some(b)) = (parse_finite(row, &rule.col_a), parse_finite(row, &rule.col_b))
            else {
                continue;
            };
            applicable += 1;
            let ok = match rule.operator {
                SoftOp::Gte => a + 1e-9 >= b,
                SoftOp::Gt => a > b,
            };
            if !ok {
                violating += 1;
            }
        }
        soft_diagnostics.push(make_summary(&rule.id, "soft_anatomical", applicable, violating));
    }

    let hard_cnt = any_hard.iter().filter(|&&v| v).count();
    let alg_cnt = any_alg.iter().filter(|&&v| v).count();
    let proc_cnt = any_proc.iter().filter(|&&v| v).count();
    let unevaluable_rule_count = per_rule
        .iter()
        .chain(soft_diagnostics.iter())
        .filter(|r| r.status == "unevaluable")
        .count();
    let denom = n.max(1) as f64;
    Ok(RowCoherenceReport {
        contract_id: spec.contract_id.clone(),
        total_rows: n,
        rows_with_any_hard_violation: hard_cnt,
        row_hard_violation_rate: if n == 0 { 0.0 } else { hard_cnt as f64 / denom },
        rows_with_algebraic_violation: alg_cnt,
        row_algebraic_violation_rate: if n == 0 { 0.0 } else { alg_cnt as f64 / denom },
        rows_with_procedural_violation: proc_cnt,
        row_procedural_violation_rate: if n == 0 { 0.0 } else { proc_cnt as f64 / denom },
        unevaluable_rule_count,
        suppressed_min_count: None,
        per_rule,
        soft_diagnostics,
    })
}

/// Deterministically recompute declared formula columns (in spec order) and duplicate columns
/// (`col_a := col_b`) from primary observed fields, propagating `"NA"` when inputs are missing
/// or denominators are zero (and preserving target `"NA"` if `preserve_target_missing`).
///
/// Tracks per-rule counts distinguishing valid unchanged targets, genuinely repaired values,
/// previously observed targets converted to `"NA"`, and targets that remained `"NA"`.
pub fn apply_deterministic_derivations_with_audit(
    rows: &[Row],
    spec: &RowCoherenceSpec,
) -> Result<(Vec<Row>, DerivationAuditSummary), Error> {
    spec.validate_schema(rows)?;
    let mut out = rows.to_vec();
    let mut per_rule = Vec::with_capacity(spec.formula_rules.len() + spec.duplicate_rules.len());
    let mut total_observed_before = 0usize;
    let mut total_corrected = 0usize;
    let mut total_newly_missing = 0usize;
    let mut total_unchanged = 0usize;
    let mut total_remained_missing = 0usize;

    for rule in &spec.formula_rules {
        let mut unchanged_valid = 0usize;
        let mut corrected_value = 0usize;
        let mut newly_missing_from_observed = 0usize;
        let mut remained_missing = 0usize;
        for row in &mut out {
            let raw_before = row.get(&rule.target).unwrap_or("").trim().to_string();
            let before_missing = token_is_missing(&raw_before);
            let before_num = parse_finite(row, &rule.target);
            if before_num.is_some() {
                total_observed_before += 1;
            }
            if rule.preserve_target_missing && before_missing {
                remained_missing += 1;
                continue;
            }
            match evaluate_formula(row, &rule.formula) {
                Some(val) if val.is_finite() => match before_num {
                    Some(obs) if (obs - val).abs() <= rule.tolerance => {
                        // Preserve valid existing token verbatim (no rounding overwrite).
                        unchanged_valid += 1;
                    }
                    _ => {
                        row.fields.insert(rule.target.clone(), format!("{val:.6}"));
                        corrected_value += 1;
                    }
                },
                _ => {
                    row.fields.insert(rule.target.clone(), "NA".into());
                    if before_num.is_some() || !before_missing {
                        newly_missing_from_observed += 1;
                    } else {
                        remained_missing += 1;
                    }
                }
            }
        }
        total_unchanged += unchanged_valid;
        total_corrected += corrected_value;
        total_newly_missing += newly_missing_from_observed;
        total_remained_missing += remained_missing;
        per_rule.push(RuleDerivationCounts {
            rule_id: rule.id.clone(),
            target: rule.target.clone(),
            unchanged_valid: Some(unchanged_valid),
            corrected_value: Some(corrected_value),
            newly_missing_from_observed: Some(newly_missing_from_observed),
            remained_missing: Some(remained_missing),
        });
    }

    for rule in &spec.duplicate_rules {
        let mut unchanged_valid = 0usize;
        let mut corrected_value = 0usize;
        let mut newly_missing_from_observed = 0usize;
        let mut remained_missing = 0usize;
        for row in &mut out {
            let raw_a = row.get(&rule.col_a).unwrap_or("").trim().to_string();
            let raw_b = row.get(&rule.col_b).unwrap_or("NA").trim().to_string();
            let miss_a = token_is_missing(&raw_a);
            let miss_b = token_is_missing(&raw_b);
            if !miss_a {
                total_observed_before += 1;
            }
            if miss_b {
                row.fields.insert(rule.col_a.clone(), "NA".to_string());
                if miss_a {
                    remained_missing += 1;
                } else {
                    newly_missing_from_observed += 1;
                }
            } else {
                let same = if miss_a {
                    false
                } else if let (Ok(fa), Ok(fb)) = (raw_a.parse::<f64>(), raw_b.parse::<f64>()) {
                    fa.is_finite() && fb.is_finite() && (fa - fb).abs() <= rule.tolerance
                } else {
                    raw_a == raw_b
                };
                if same {
                    // Preserve valid duplicate token verbatim (no formatting overwrite).
                    unchanged_valid += 1;
                } else {
                    row.fields.insert(rule.col_a.clone(), raw_b);
                    corrected_value += 1;
                }
            }
        }
        total_unchanged += unchanged_valid;
        total_corrected += corrected_value;
        total_newly_missing += newly_missing_from_observed;
        total_remained_missing += remained_missing;
        per_rule.push(RuleDerivationCounts {
            rule_id: rule.id.clone(),
            target: rule.col_a.clone(),
            unchanged_valid: Some(unchanged_valid),
            corrected_value: Some(corrected_value),
            newly_missing_from_observed: Some(newly_missing_from_observed),
            remained_missing: Some(remained_missing),
        });
    }

    let newly_missing_rate_among_observed = if total_observed_before == 0 {
        Some(0.0)
    } else {
        Some(total_newly_missing as f64 / total_observed_before as f64)
    };
    Ok((
        out,
        DerivationAuditSummary {
            total_observed_targets_before: Some(total_observed_before),
            total_corrected_values: Some(total_corrected),
            total_newly_missing_from_observed: Some(total_newly_missing),
            total_unchanged_valid: Some(total_unchanged),
            total_remained_missing: Some(total_remained_missing),
            newly_missing_rate_among_observed,
            suppressed_min_count: None,
            per_rule,
        },
    ))
}

/// Convenience wrapper applying deterministic derivations without returning the per-rule summary.
pub fn apply_deterministic_derivations(rows: &[Row], spec: &RowCoherenceSpec) -> Vec<Row> {
    apply_deterministic_derivations_with_audit(rows, spec)
        .map(|(derived, _)| derived)
        .unwrap_or_else(|_| rows.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_spec() -> RowCoherenceSpec {
        RowCoherenceSpec {
            schema_version: "1".into(),
            contract_id: "test-v1".into(),
            duplicate_rules: vec![DuplicateRule {
                id: "dup_pct".into(),
                col_a: "pct_dup".into(),
                col_b: "pct".into(),
                tolerance: 1e-6,
            }],
            formula_rules: vec![
                FormulaRule {
                    id: "area_base".into(),
                    target: "area".into(),
                    formula: FormulaKind::CircleAreaFromDiameter {
                        diameter_col: "diam".into(),
                    },
                    tolerance: 0.05,
                    preserve_target_missing: false,
                },
                FormulaRule {
                    id: "pct_change".into(),
                    target: "pct".into(),
                    formula: FormulaKind::PercentChange {
                        current: "diam_post".into(),
                        baseline: "diam".into(),
                    },
                    tolerance: 0.5,
                    preserve_target_missing: false,
                },
            ],
            mapping_rules: vec![MappingRule {
                id: "tx_map".into(),
                source_col: "tx".into(),
                target_col: "tx2".into(),
                allowed_map: BTreeMap::from([
                    ("FD".into(), vec!["FD".into()]),
                    ("FDC".into(), vec!["FD".into()]),
                    ("SC".into(), vec!["S".into()]),
                ]),
            }],
            conditional_presence_rules: vec![ConditionalPresenceRule {
                id: "okm_fd_fdc".into(),
                target_col: "okm".into(),
                condition_col: "tx".into(),
                allowed_when_present: vec!["FD".into(), "FDC".into()],
            }],
            missing_parity_rules: vec![MissingParityRule {
                id: "stent2_parity".into(),
                col_a: "s2w".into(),
                col_b: "s2l".into(),
            }],
            conditional_equality_rules: vec![],
            soft_plausibility_rules: vec![SoftPlausibilityRule {
                id: "soft_diam".into(),
                col_a: "diam".into(),
                col_b: "diam_post".into(),
                operator: SoftOp::Gte,
            }],
        }
    }

    #[test]
    fn detects_algebraic_and_procedural_violations_and_derives_cleanly() {
        let spec = test_spec();
        let rows = vec![
            Row::from_pairs([
                ("diam", "4.0"),
                ("diam_post", "4.4"),
                ("area", "9.99"), // wrong: should be pi*2^2 = 12.56637
                ("pct", "10.0"),
                ("pct_dup", "12.0"), // wrong duplicate
                ("tx", "SC"),
                ("tx2", "S"),
                ("okm", "Grade D"), // forbidden for SC
                ("s2w", "3.0"),
                ("s2l", "NA"), // missing parity mismatch
            ]),
            Row::from_pairs([
                ("diam", "2.0"),
                ("diam_post", "2.0"),
                ("area", "3.14159"),
                ("pct", "0.0"),
                ("pct_dup", "0.0"),
                ("tx", "FDC"),
                ("tx2", "FD"),
                ("okm", "Grade B2"),
                ("s2w", "NA"),
                ("s2l", "NA"),
            ]),
        ];

        let raw = audit_row_coherence(&rows, &spec).unwrap();
        assert_eq!(raw.rows_with_any_hard_violation, 1);
        assert_eq!(raw.rows_with_algebraic_violation, 1);
        assert_eq!(raw.rows_with_procedural_violation, 1);
        assert_eq!(raw.soft_diagnostics[0].violating_rows, Some(1));

        let (fixed, d_audit) = apply_deterministic_derivations_with_audit(&rows, &spec).unwrap();
        assert!(d_audit.total_corrected_values.unwrap() >= 2);
        assert_eq!(d_audit.total_newly_missing_from_observed, Some(0));
        let after = audit_row_coherence(&fixed, &spec).unwrap();
        assert_eq!(after.rows_with_algebraic_violation, 0);
        // Procedural violations are NOT silently rewritten by algebraic derivation.
        assert_eq!(after.rows_with_procedural_violation, 1);
    }

    #[test]
    fn rejects_incompatible_schema_and_flags_unevaluable_rules() {
        let spec = test_spec();
        let bad_rows = vec![Row::from_pairs([("diam", "4.0"), ("unrelated", "1")])];
        let err = audit_row_coherence(&bad_rows, &spec).unwrap_err();
        assert!(
            err.to_string().contains("missing required column"),
            "unexpected error: {err}"
        );
        assert!(audit_row_coherence(&[], &spec).is_err());

        // Valid schema where okm is always NA -> conditional_presence rule must be unevaluable.
        let rows = vec![Row::from_pairs([
            ("diam", "4.0"),
            ("diam_post", "4.0"),
            ("area", "12.56637"),
            ("pct", "0.0"),
            ("pct_dup", "0.0"),
            ("tx", "SC"),
            ("tx2", "S"),
            ("okm", "NA"),
            ("s2w", "NA"),
            ("s2l", "NA"),
        ])];
        let rep = audit_row_coherence(&rows, &spec).unwrap();
        let okm = rep.per_rule.iter().find(|r| r.rule_id == "okm_fd_fdc").unwrap();
        assert_eq!(okm.status, "unevaluable");
        assert_eq!(okm.applicable_rows, Some(0));
        assert_eq!(okm.violation_rate, None);
        assert_eq!(rep.unevaluable_rule_count, 1);
    }

    #[test]
    fn derivation_audit_tracks_newly_missing_targets_honestly() {
        let spec = test_spec();
        let rows = vec![
            Row::from_pairs([
                ("diam", "0.0"), // zero baseline -> PercentChange becomes NA!
                ("diam_post", "4.0"),
                ("area", "0.0"),
                ("pct", "15.0"), // observed before -> newly missing after!
                ("pct_dup", "15.0"),
                ("tx", "FD"),
                ("tx2", "FD"),
                ("okm", "Grade D"),
                ("s2w", "NA"),
                ("s2l", "NA"),
            ]),
            Row::from_pairs([
                ("diam", "2.0"),
                ("diam_post", "2.2"),
                ("area", "3.14159"),
                ("pct", "10.0"),
                ("pct_dup", "10.0"),
                ("tx", "FD"),
                ("tx2", "FD"),
                ("okm", "Grade D"),
                ("s2w", "NA"),
                ("s2l", "NA"),
            ]),
        ];
        let (derived, audit) = apply_deterministic_derivations_with_audit(&rows, &spec).unwrap();
        assert_eq!(derived[0].get("pct"), Some("NA"));
        assert_eq!(derived[0].get("pct_dup"), Some("NA"));
        let pct = audit.per_rule.iter().find(|r| r.rule_id == "pct_change").unwrap();
        assert_eq!(pct.newly_missing_from_observed, Some(1));
        assert_eq!(pct.unchanged_valid, Some(1));
        // Unchanged valid target token is preserved verbatim without forced 6-decimal reformat.
        assert_eq!(derived[1].get("area"), Some("3.14159"));
        let dup = audit.per_rule.iter().find(|r| r.rule_id == "dup_pct").unwrap();
        assert_eq!(dup.newly_missing_from_observed, Some(1));
        assert_eq!(audit.total_newly_missing_from_observed, Some(2));
        assert!(audit.newly_missing_rate_among_observed.unwrap() > 0.0);

        // Verify empty-rule spec rejection and non-numeric formula target violation.
        let empty_spec = RowCoherenceSpec {
            schema_version: "1".into(),
            contract_id: "empty".into(),
            ..Default::default()
        };
        assert!(audit_row_coherence(&rows, &empty_spec).is_err());

        let mut bad_num_rows = rows.clone();
        bad_num_rows[1].fields.insert("area".into(), "NOT_A_NUM".into());
        let bad_rep = audit_row_coherence(&bad_num_rows, &spec).unwrap();
        let area_r = bad_rep.per_rule.iter().find(|r| r.rule_id == "area_base").unwrap();
        assert_eq!(area_r.violating_rows, Some(1));
    }

    #[test]
    fn small_cell_suppression_masks_counts_and_complements() {
        let mut rep = RowCoherenceReport {
            contract_id: "c".into(),
            total_rows: 100,
            rows_with_any_hard_violation: 0,
            row_hard_violation_rate: 0.0,
            rows_with_algebraic_violation: 0,
            row_algebraic_violation_rate: 0.0,
            rows_with_procedural_violation: 0,
            row_procedural_violation_rate: 0.0,
            unevaluable_rule_count: 0,
            suppressed_min_count: None,
            per_rule: vec![
                make_summary("small_app", "procedural", 3, 2),
                make_summary("small_viol", "procedural", 40, 2),
                make_summary("comp_viol", "procedural", 40, 38),
                make_summary("safe_rule", "procedural", 40, 20),
            ],
            soft_diagnostics: vec![make_summary("soft_small", "soft", 98, 10)],
        };
        rep.suppress_small_cells(5);
        assert_eq!(rep.per_rule[0].status, "suppressed_small_cell");
        assert_eq!(rep.per_rule[0].applicable_rows, None);
        assert_eq!(rep.per_rule[0].violation_rate, None);
        assert_eq!(rep.per_rule[1].status, "suppressed_small_cell");
        assert_eq!(rep.per_rule[1].applicable_rows, None);
        assert_eq!(rep.per_rule[1].violation_rate, None);
        assert_eq!(rep.per_rule[2].status, "suppressed_small_cell");
        assert_eq!(rep.per_rule[2].violating_rows, None);
        assert_eq!(rep.per_rule[2].violation_rate, None);
        assert_eq!(rep.per_rule[3].status, "evaluated");
        assert_eq!(rep.per_rule[3].applicable_rows, Some(40));
        assert_eq!(rep.soft_diagnostics[0].status, "suppressed_small_cell");
        assert_eq!(rep.soft_diagnostics[0].violation_rate, None);

        // Complementary suppression on derivation audit totals and per-rule counts.
        let mut d_sum = DerivationAuditSummary {
            total_observed_targets_before: Some(1933),
            total_corrected_values: Some(1),
            total_newly_missing_from_observed: Some(0),
            total_unchanged_valid: Some(1932),
            total_remained_missing: Some(67),
            newly_missing_rate_among_observed: Some(0.0),
            suppressed_min_count: None,
            per_rule: vec![RuleDerivationCounts {
                rule_id: "r1".into(),
                target: "t1".into(),
                unchanged_valid: Some(1932),
                corrected_value: Some(1),
                newly_missing_from_observed: Some(0),
                remained_missing: Some(67),
            }],
        };
        d_sum.suppress_small_cells(5, 2000);
        assert_eq!(d_sum.total_corrected_values, None);
        assert_eq!(d_sum.total_remained_missing, None);
        assert_eq!(d_sum.total_unchanged_valid, Some(1932));
        assert_eq!(d_sum.total_observed_targets_before, None);
        assert_eq!(d_sum.newly_missing_rate_among_observed, None);
        assert_eq!(d_sum.per_rule[0].corrected_value, None);
        assert_eq!(d_sum.per_rule[0].remained_missing, None);
        assert_eq!(d_sum.per_rule[0].unchanged_valid, Some(1932));

        // Must never pick a 0 bucket as complementary suppression partner.
        let mut d_zero = DerivationAuditSummary {
            total_observed_targets_before: Some(82),
            total_corrected_values: Some(80),
            total_newly_missing_from_observed: Some(2),
            total_unchanged_valid: Some(0),
            total_remained_missing: Some(18),
            newly_missing_rate_among_observed: Some(2.0 / 82.0),
            suppressed_min_count: None,
            per_rule: vec![RuleDerivationCounts {
                rule_id: "r_zero".into(),
                target: "t_zero".into(),
                unchanged_valid: Some(0),
                corrected_value: Some(80),
                newly_missing_from_observed: Some(2),
                remained_missing: Some(18),
            }],
        };
        d_zero.suppress_small_cells(5, 100);
        assert_eq!(d_zero.per_rule[0].unchanged_valid, Some(0));
        assert_eq!(d_zero.per_rule[0].corrected_value, Some(80));
        assert_eq!(d_zero.per_rule[0].newly_missing_from_observed, None);
        assert_eq!(d_zero.per_rule[0].remained_missing, None);
        assert_eq!(d_zero.total_unchanged_valid, Some(0));
        assert_eq!(d_zero.total_corrected_values, Some(80));
        assert_eq!(d_zero.total_newly_missing_from_observed, None);
        assert_eq!(d_zero.total_remained_missing, None);
        assert_eq!(d_zero.total_observed_targets_before, None);
        assert_eq!(d_zero.newly_missing_rate_among_observed, None);
    }
}
