use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("input error: {0}")]
    Input(String),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("yaml: {0}")]
    Yaml(#[from] serde_yaml::Error),
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub schema_version: String,
    pub name: String,
    pub unit: String,
    pub variables: Vec<Variable>,
    pub index: String,
    pub eligibility: Vec<Rule>,
    pub follow_up_days: i64,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    pub name: String,
    pub kind: String,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub variable: String,
    pub equals: String,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    pub schema_version: String,
    pub events: Vec<Event>,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub patient_id: String,
    pub episode_id: String,
    pub id: String,
    pub variable: String,
    pub value: Option<String>,
    pub missing: Option<String>,
    pub event_day: i64,
    pub recording_day: i64,
    pub provenance: String,
}
#[derive(Debug, Serialize)]
pub struct CohortRow {
    pub patient_id: String,
    pub episode_id: String,
    pub index_day: i64,
    pub values: BTreeMap<String, ValueState>,
    pub eligibility_values: BTreeMap<String, EligibilityValue>,
    pub source_event_ids: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct EligibilityValue {
    pub value: ValueState,
    pub source_event_id: Option<String>,
}
#[derive(Debug, Serialize, Clone, PartialEq)]
#[serde(tag = "status", content = "value")]
pub enum ValueState {
    Observed(String),
    Missing(String),
    Absent,
}
#[derive(Debug, Serialize)]
pub struct Exclusion {
    pub patient_id: String,
    pub episode_id: String,
    pub reason: String,
    pub source_event_ids: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct RunManifest {
    pub schema_version: String,
    pub artifacts: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct RunReport {
    pub cohort: Vec<CohortRow>,
    pub exclusions: Vec<Exclusion>,
    pub summary: CohortSummary,
    pub diagnostics: Vec<Diagnostic>,
    pub integrity: Vec<String>,
    pub manifest: RunManifest,
}
#[derive(Debug, Serialize, Default, PartialEq, Eq)]
pub struct ValueCounts {
    pub observed: usize,
    pub missing: usize,
    pub absent: usize,
}
#[derive(Debug, Serialize, Default, PartialEq, Eq)]
pub struct CohortSummary {
    pub source_events: usize,
    pub distinct_patients: usize,
    pub distinct_episodes: usize,
    pub episodes_with_index: usize,
    pub included_rows: usize,
    pub excluded_episodes: usize,
    pub exclusion_reasons: BTreeMap<String, usize>,
    pub derived_values: ValueCounts,
}
#[derive(Debug, Serialize)]
pub struct Diagnostic {
    pub metric: String,
    pub numerator: usize,
    pub denominator: usize,
    pub status: String,
    pub limitation: String,
}

fn metric(
    name: String,
    numerator: usize,
    denominator: usize,
    anomaly: bool,
    limitation: &str,
) -> Diagnostic {
    Diagnostic {
        metric: name,
        numerator,
        denominator,
        status: if denominator == 0 {
            "not_available"
        } else if anomaly && numerator > 0 {
            "detected"
        } else {
            "descriptive"
        }
        .into(),
        limitation: limitation.into(),
    }
}

/// Describes fixture construction only; callers can inspect invalid inputs before validation.
pub fn diagnostics(
    study: &Study,
    fixture: &Fixture,
    cohort: &[CohortRow],
    exclusions: &[Exclusion],
) -> Vec<Diagnostic> {
    let events = &fixture.events;
    let indexes: BTreeMap<_, _> = events
        .iter()
        .filter(|e| e.variable == study.index)
        .map(|e| ((e.patient_id.as_str(), e.episode_id.as_str()), e))
        .collect();
    let ids: BTreeMap<_, _> = events.iter().map(|e| (e.id.as_str(), e)).collect();
    let mut episodes = BTreeMap::<&str, HashSet<&str>>::new();
    for e in events {
        episodes
            .entry(&e.patient_id)
            .or_default()
            .insert(&e.episode_id);
    }
    let mut out = vec![
        metric("recorded_before_event".into(), events.iter().filter(|e| e.recording_day < e.event_day).count(), events.len(), true, "Input validation rejects these events."),
        metric("outside_follow_up".into(), events.iter().filter(|e| indexes.get(&(e.patient_id.as_str(), e.episode_id.as_str())).is_some_and(|ix| ix.event_day.checked_add(study.follow_up_days).is_some_and(|end| e.event_day < ix.event_day || e.event_day > end))).count(), events.iter().filter(|e| indexes.contains_key(&(e.patient_id.as_str(), e.episode_id.as_str()))).count(), false, "Events before index can supply baseline eligibility; only episodes with an index are counted."),
        metric("missing_provenance".into(), events.iter().filter(|e| e.provenance.trim().is_empty()).count(), events.len(), true, "Input validation rejects empty provenance; content is not independently verified."),
        metric("index_coverage".into(), indexes.len(), episodes.values().map(HashSet::len).sum(), false, "Episodes are identified by patient and episode identifiers."),
        metric("eligibility_exclusions".into(), exclusions.iter().filter(|e| e.reason.starts_with("eligibility:")).count(), indexes.len(), false, "Only the first failed equality rule is retained."),
    ];
    let refs: Vec<_> = cohort
        .iter()
        .flat_map(|r| {
            r.source_event_ids
                .iter()
                .map(move |id| (r.patient_id.as_str(), r.episode_id.as_str(), id.as_str()))
        })
        .chain(cohort.iter().flat_map(|r| {
            r.eligibility_values.values().filter_map(move |value| {
                value
                    .source_event_id
                    .as_deref()
                    .map(|id| (r.patient_id.as_str(), r.episode_id.as_str(), id))
            })
        }))
        .chain(exclusions.iter().flat_map(|r| {
            r.source_event_ids
                .iter()
                .map(move |id| (r.patient_id.as_str(), r.episode_id.as_str(), id.as_str()))
        }))
        .collect();
    out.push(metric(
        "unresolved_source_references".into(),
        refs.iter()
            .filter(|(_, _, id)| !ids.contains_key(id))
            .count(),
        refs.len(),
        true,
        "Only fixture event identifiers are resolvable.",
    ));
    out.push(metric(
        "inconsistent_source_provenance".into(),
        refs.iter()
            .filter(|(p, ep, id)| {
                ids.get(id).is_some_and(|e| {
                    e.patient_id != *p || e.episode_id != *ep || e.provenance.trim().is_empty()
                })
            })
            .count(),
        refs.len(),
        true,
        "Checks episode identity and nonempty provenance, not source authenticity.",
    ));
    let candidates: Vec<_> = events
        .iter()
        .filter(|e| {
            study.eligibility.iter().any(|r| r.variable == e.variable)
                && indexes.contains_key(&(e.patient_id.as_str(), e.episode_id.as_str()))
        })
        .collect();
    let late = candidates
        .iter()
        .filter(|e| {
            let ix = indexes[&(e.patient_id.as_str(), e.episode_id.as_str())];
            e.event_day <= ix.event_day && e.recording_day > ix.event_day
        })
        .count();
    out.push(metric("eligibility_late_recorded_candidates".into(), late, candidates.len(), true, "Potential future information excluded from index-time eligibility; does not indicate actual leakage."));
    let inconsistent = cohort
        .iter()
        .filter(|row| {
            study.eligibility.iter().any(|rule| {
                let baseline = events
                    .iter()
                    .filter(|e| {
                        e.patient_id == row.patient_id
                            && e.episode_id == row.episode_id
                            && e.variable == rule.variable
                            && e.event_day <= row.index_day
                            && e.recording_day <= row.index_day
                    })
                    .max_by_key(|e| (e.event_day, e.recording_day));
                !matches!(baseline.and_then(|e| e.value.as_ref()), Some(v) if v == &rule.equals)
            })
        })
        .count();
    out.push(metric("eligibility_future_information_leakage".into(), inconsistent, cohort.len(), true, "Included episodes whose eligibility cannot be established using index-time information; does not identify the cause."));
    for v in &study.variables {
        for (name, count) in [
            (
                "missing",
                cohort
                    .iter()
                    .filter(|r| matches!(r.values.get(&v.name), Some(ValueState::Missing(_))))
                    .count(),
            ),
            (
                "absent",
                cohort
                    .iter()
                    .filter(|r| matches!(r.values.get(&v.name), Some(ValueState::Absent) | None))
                    .count(),
            ),
        ] {
            out.push(metric(
                format!("{name}:{}", v.name),
                count,
                cohort.len(),
                false,
                "Included episodes only; absence does not imply an event did not occur.",
            ));
        }
    }
    let mut distribution = BTreeMap::<usize, usize>::new();
    for eps in episodes.values() {
        *distribution.entry(eps.len()).or_default() += 1;
    }
    for (n, count) in distribution {
        out.push(metric(
            format!("patients_with_{n}_episodes"),
            count,
            episodes.len(),
            false,
            "Counts source episodes per distinct patient.",
        ));
    }
    out
}
pub fn load<T: for<'a> Deserialize<'a>>(p: &Path) -> Result<T, Error> {
    Ok(serde_yaml::from_str(&fs::read_to_string(p)?)?)
}
fn valid_value(kind: &str, value: &str) -> bool {
    match kind {
        "string" => true,
        "boolean" => value.parse::<bool>().is_ok(),
        "integer" => value.parse::<i64>().is_ok(),
        "number" => value.parse::<f64>().is_ok_and(f64::is_finite),
        _ => false,
    }
}
fn event_value(event: &Event) -> ValueState {
    match (&event.value, &event.missing) {
        (Some(value), _) => ValueState::Observed(value.clone()),
        (_, Some(reason)) => ValueState::Missing(reason.clone()),
        _ => ValueState::Absent,
    }
}
pub fn validate(study: &Study, fixture: &Fixture) -> Result<(), Error> {
    if study.schema_version != "1" || fixture.schema_version != "1" {
        return Err(Error::Input("schema_version must be 1".into()));
    }
    if study.unit != "episode" {
        return Err(Error::Input("unit must be episode".into()));
    }
    if study.follow_up_days < 0 {
        return Err(Error::Input("follow_up_days must be nonnegative".into()));
    }
    let vars: HashSet<_> = study.variables.iter().map(|v| v.name.as_str()).collect();
    if vars.len() != study.variables.len() {
        return Err(Error::Input("duplicate study variable".into()));
    }
    if !vars.contains(study.index.as_str()) {
        return Err(Error::Input("index must name a study variable".into()));
    }
    for v in &study.variables {
        if !["string", "integer", "number", "boolean"].contains(&v.kind.as_str()) {
            return Err(Error::Input(format!(
                "unsupported type '{}' for {}",
                v.kind, v.name
            )));
        }
    }
    let mut ids = HashSet::new();
    for e in &fixture.events {
        if !ids.insert(&e.id) {
            return Err(Error::Input(format!("duplicate event id {}", e.id)));
        }
        if !vars.contains(e.variable.as_str()) {
            return Err(Error::Input(format!("unknown variable '{}'", e.variable)));
        }
        if e.recording_day < e.event_day {
            return Err(Error::Input(format!(
                "event {} recorded before event time",
                e.id
            )));
        }
        if e.value.is_some() == e.missing.is_some() {
            return Err(Error::Input(format!(
                "event {} must have exactly one of value or missing",
                e.id
            )));
        }
        if let Some(value) = &e.value {
            let variable = study
                .variables
                .iter()
                .find(|v| v.name == e.variable)
                .expect("variable existence checked above");
            if !valid_value(&variable.kind, value) {
                return Err(Error::Input(format!(
                    "event {} has invalid {} value for {}",
                    e.id, variable.kind, variable.name
                )));
            }
        }
        if e.provenance.trim().is_empty() {
            return Err(Error::Input(format!("event {} requires provenance", e.id)));
        }
    }
    for r in &study.eligibility {
        if !vars.contains(r.variable.as_str()) {
            return Err(Error::Input(format!(
                "eligibility references unknown variable {}",
                r.variable
            )));
        }
        let variable = study
            .variables
            .iter()
            .find(|v| v.name == r.variable)
            .expect("variable existence checked above");
        if !valid_value(&variable.kind, &r.equals) {
            return Err(Error::Input(format!(
                "eligibility for {} has invalid {} value",
                r.variable, variable.kind
            )));
        }
    }
    let mut episode_indexes: HashSet<(&str, &str)> = HashSet::new();
    for event in &fixture.events {
        if event.variable == study.index
            && !episode_indexes.insert((&event.patient_id, &event.episode_id))
        {
            return Err(Error::Input(format!(
                "episode '{}:{}' has multiple index events",
                event.patient_id, event.episode_id
            )));
        }
    }
    Ok(())
}
pub fn run(study: &Study, fixture: &Fixture) -> Result<RunReport, Error> {
    validate(study, fixture)?;
    let mut groups: BTreeMap<(String, String), Vec<&Event>> = BTreeMap::new();
    for e in &fixture.events {
        groups
            .entry((e.patient_id.clone(), e.episode_id.clone()))
            .or_default()
            .push(e)
    }
    let mut cohort = vec![];
    let mut exclusions = vec![];
    let distinct_episodes = groups.len();
    let distinct_patients = fixture
        .events
        .iter()
        .map(|e| &e.patient_id)
        .collect::<HashSet<_>>()
        .len();
    let episodes_with_index = groups
        .values()
        .filter(|es| es.iter().any(|e| e.variable == study.index))
        .count();
    for ((p, ep), es) in groups {
        let indexes: Vec<_> = es.iter().filter(|e| e.variable == study.index).collect();
        if indexes.is_empty() {
            exclusions.push(Exclusion {
                patient_id: p.clone(),
                episode_id: ep.clone(),
                reason: "missing_index".into(),
                source_event_ids: es.iter().map(|e| e.id.clone()).collect(),
            });
        }
        for ix in indexes {
            let follow_up_end =
                ix.event_day
                    .checked_add(study.follow_up_days)
                    .ok_or_else(|| {
                        Error::Input(format!("follow-up boundary overflows for event {}", ix.id))
                    })?;
            let available: Vec<_> = es
                .iter()
                .filter(|e| e.recording_day <= follow_up_end && e.event_day <= follow_up_end)
                .collect();
            let mut values = BTreeMap::new();
            let mut sources = vec![];
            for v in &study.variables {
                let selected = available
                    .iter()
                    .filter(|e| e.variable == v.name)
                    .max_by_key(|e| (e.event_day, e.recording_day));
                if let Some(e) = selected {
                    values.insert(v.name.clone(), event_value(e));
                    sources.push(e.id.clone());
                } else {
                    values.insert(v.name.clone(), ValueState::Absent);
                }
            }
            let mut eligibility_values = BTreeMap::new();
            for rule in &study.eligibility {
                let baseline = es
                    .iter()
                    .filter(|e| {
                        e.variable == rule.variable
                            && e.recording_day <= ix.event_day
                            && e.event_day <= ix.event_day
                    })
                    .max_by_key(|e| (e.event_day, e.recording_day));
                eligibility_values.insert(
                    rule.variable.clone(),
                    EligibilityValue {
                        value: baseline.map_or(ValueState::Absent, |e| event_value(e)),
                        source_event_id: baseline.map(|e| e.id.clone()),
                    },
                );
            }
            let failed = study.eligibility.iter().find(|r| {
                !matches!(&eligibility_values[&r.variable].value, ValueState::Observed(v) if v == &r.equals)
            });
            if let Some(rule) = failed {
                exclusions.push(Exclusion {
                    patient_id: p.clone(),
                    episode_id: ep.clone(),
                    reason: format!("eligibility:{} != {}", rule.variable, rule.equals),
                    source_event_ids: es.iter().map(|e| e.id.clone()).collect(),
                })
            } else {
                cohort.push(CohortRow {
                    patient_id: p.clone(),
                    episode_id: ep.clone(),
                    index_day: ix.event_day,
                    values,
                    eligibility_values,
                    source_event_ids: sources,
                })
            }
        }
    }
    let mut summary = CohortSummary {
        source_events: fixture.events.len(),
        distinct_patients,
        distinct_episodes,
        episodes_with_index,
        included_rows: cohort.len(),
        excluded_episodes: exclusions.len(),
        ..Default::default()
    };
    for exclusion in &exclusions {
        *summary
            .exclusion_reasons
            .entry(exclusion.reason.clone())
            .or_default() += 1;
    }
    for value in cohort.iter().flat_map(|r| r.values.values()) {
        match value {
            ValueState::Observed(_) => summary.derived_values.observed += 1,
            ValueState::Missing(_) => summary.derived_values.missing += 1,
            ValueState::Absent => summary.derived_values.absent += 1,
        }
    }
    if summary.included_rows + summary.excluded_episodes != summary.distinct_episodes
        || summary.exclusion_reasons.values().sum::<usize>() != exclusions.len()
        || summary.derived_values.observed
            + summary.derived_values.missing
            + summary.derived_values.absent
            != cohort.len() * study.variables.len()
    {
        return Err(Error::Input(
            "cohort summary does not reconcile with artifacts".into(),
        ));
    }
    let diagnostics = diagnostics(study, fixture, &cohort, &exclusions);
    Ok(RunReport {
        cohort,
        exclusions,
        summary,
        diagnostics,
        integrity: vec![
            "eligibility_availability: event_day <= index_day and recording_day <= index_day".into(),
            "derived_values_availability: event_day <= follow_up_end and recording_day <= follow_up_end".into(),
            "follow_up_boundary: inclusive".into(),
            "causal_interpretation: none".into(),
        ],
        manifest: RunManifest {
            schema_version: "1".into(),
            artifacts: vec![
                "cohort.yaml".into(),
                "exclusions.yaml".into(),
                "summary.yaml".into(),
                "integrity.yaml".into(),
                "diagnostics.yaml".into(),
                "manifest.yaml".into(),
            ],
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn study() -> Study {
        Study {
            schema_version: "1".into(),
            name: "x".into(),
            unit: "episode".into(),
            variables: vec![
                Variable {
                    name: "index".into(),
                    kind: "boolean".into(),
                },
                Variable {
                    name: "outcome".into(),
                    kind: "boolean".into(),
                },
            ],
            index: "index".into(),
            eligibility: vec![],
            follow_up_days: 10,
        }
    }
    fn event(
        id: &str,
        var: &str,
        value: Option<&str>,
        missing: Option<&str>,
        day: i64,
        record: i64,
    ) -> Event {
        Event {
            patient_id: "p".into(),
            episode_id: "e".into(),
            id: id.into(),
            variable: var.into(),
            value: value.map(str::to_string),
            missing: missing.map(str::to_string),
            event_day: day,
            recording_day: record,
            provenance: "fixture".into(),
        }
    }
    #[test]
    fn boundary_and_leakage() {
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                event("o", "outcome", Some("true"), None, 10, 10),
                event("future", "outcome", Some("false"), None, 11, 11),
            ],
        };
        let r = run(&study(), &f).unwrap();
        assert_eq!(
            r.cohort[0].values["outcome"],
            ValueState::Observed("true".into())
        );
        assert_eq!(r.summary.derived_values.observed, 2);
        assert!(r
            .integrity
            .iter()
            .any(|s| s.starts_with("eligibility_availability:")));
        assert!(r
            .integrity
            .iter()
            .any(|s| s.starts_with("derived_values_availability:")));
    }
    #[test]
    fn typed_values_and_eligibility_operands_are_validated() {
        for (kind, valid, invalid) in [
            ("boolean", "true", "TRUE"),
            ("integer", "-42", "1.5"),
            ("number", "1.5e2", "not-a-number"),
            ("number", "0", "NaN"),
            ("number", "0", "inf"),
        ] {
            let mut s = study();
            s.variables[1].kind = kind.into();
            let mut f = Fixture {
                schema_version: "1".into(),
                events: vec![
                    event("i", "index", Some("true"), None, 0, 0),
                    event("v", "outcome", Some(valid), None, 0, 0),
                ],
            };
            assert!(validate(&s, &f).is_ok(), "{kind}: {valid}");
            f.events[1].value = Some(invalid.into());
            assert!(validate(&s, &f)
                .unwrap_err()
                .to_string()
                .contains("event v has invalid"));
            f.events[1].value = Some(valid.into());
            s.eligibility.push(Rule {
                variable: "outcome".into(),
                equals: invalid.into(),
            });
            assert!(validate(&s, &f)
                .unwrap_err()
                .to_string()
                .contains("eligibility for outcome has invalid"));
        }
        let mut s = study();
        s.variables[1].kind = "string".into();
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![event("v", "outcome", Some("arbitrary text"), None, 0, 0)],
        };
        assert!(validate(&s, &f).is_ok());
    }
    #[test]
    fn eligibility_baseline_and_follow_up_are_both_retained() {
        let mut s = study();
        s.eligibility.push(Rule {
            variable: "outcome".into(),
            equals: "true".into(),
        });
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                event("baseline", "outcome", Some("true"), None, -1, 0),
                event("late_recorded", "outcome", Some("false"), None, 0, 1),
                event("followup", "outcome", Some("false"), None, 10, 10),
            ],
        };
        let report = run(&s, &f).unwrap();
        let row = &report.cohort[0];
        assert_eq!(row.values["outcome"], ValueState::Observed("false".into()));
        assert_eq!(
            row.eligibility_values["outcome"].value,
            ValueState::Observed("true".into())
        );
        assert_eq!(
            row.eligibility_values["outcome"].source_event_id.as_deref(),
            Some("baseline")
        );
        assert!(row.source_event_ids.contains(&"followup".to_string()));
        assert_eq!(
            report
                .diagnostics
                .iter()
                .find(|d| d.metric == "eligibility_future_information_leakage")
                .unwrap()
                .numerator,
            0
        );
    }
    #[test]
    fn missing_differs_from_absent() {
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                event("m", "outcome", None, Some("not_recorded"), 1, 1),
            ],
        };
        let r = run(&study(), &f).unwrap();
        assert_eq!(
            r.cohort[0].values["outcome"],
            ValueState::Missing("not_recorded".into())
        );
    }
    #[test]
    fn duplicate_ids_rejected() {
        let mut f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                event("i", "outcome", Some("true"), None, 0, 0),
            ],
        };
        assert!(validate(&study(), &f).is_err());
        f.events[1].id = "o".into();
        f.events[1].recording_day = -1;
        assert!(validate(&study(), &f).is_err());
    }
    #[test]
    fn multiple_index_events_per_episode_rejected() {
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i1", "index", Some("true"), None, 0, 0),
                event("i2", "index", Some("true"), None, 2, 2),
            ],
        };
        assert!(validate(&study(), &f)
            .unwrap_err()
            .to_string()
            .contains("multiple index events"));
    }
    #[test]
    fn follow_up_overflow_is_actionable_error() {
        let mut s = study();
        s.follow_up_days = i64::MAX;
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![event("i", "index", Some("true"), None, 1, 1)],
        };
        assert!(run(&s, &f)
            .unwrap_err()
            .to_string()
            .contains("follow-up boundary overflows"));
    }
    #[test]
    fn summary_reconciles_episodes_and_value_states() {
        let mut s = study();
        s.eligibility.push(Rule {
            variable: "index".into(),
            equals: "true".into(),
        });
        let mut excluded = event("i2", "index", Some("false"), None, 0, 0);
        excluded.episode_id = "e2".into();
        let mut no_index = event("o3", "outcome", Some("true"), None, 0, 0);
        no_index.episode_id = "e3".into();
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                event("m", "outcome", None, Some("unknown"), 10, 10),
                excluded,
                no_index,
            ],
        };
        let r = run(&s, &f).unwrap();
        assert_eq!(
            (
                r.summary.source_events,
                r.summary.distinct_patients,
                r.summary.distinct_episodes,
                r.summary.episodes_with_index
            ),
            (4, 1, 3, 2)
        );
        assert_eq!(
            (r.summary.included_rows, r.summary.excluded_episodes),
            (1, 2)
        );
        assert_eq!(r.summary.exclusion_reasons["missing_index"], 1);
        assert_eq!(r.summary.exclusion_reasons["eligibility:index != true"], 1);
        assert_eq!(
            r.summary.derived_values,
            ValueCounts {
                observed: 1,
                missing: 1,
                absent: 0
            }
        );
        let empty = run(
            &s,
            &Fixture {
                schema_version: "1".into(),
                events: vec![],
            },
        )
        .unwrap();
        assert_eq!(empty.summary, CohortSummary::default());
        let absent = run(
            &study(),
            &Fixture {
                schema_version: "1".into(),
                events: vec![event("i", "index", Some("true"), None, 0, 0)],
            },
        )
        .unwrap();
        assert_eq!(absent.summary.derived_values.absent, 1);
        assert_eq!(
            serde_yaml::to_string(&r.summary).unwrap(),
            serde_yaml::to_string(&run(&s, &f).unwrap().summary).unwrap()
        );
        assert_eq!(
            serde_yaml::to_string(&r.diagnostics).unwrap(),
            serde_yaml::to_string(&run(&s, &f).unwrap().diagnostics).unwrap()
        );
    }
    #[test]
    fn diagnostics_find_invalid_inputs_and_references() {
        let mut s = study();
        s.eligibility.push(Rule {
            variable: "outcome".into(),
            equals: "true".into(),
        });
        let mut invalid = event("bad", "outcome", Some("true"), None, -1, 1);
        invalid.provenance.clear();
        let f = Fixture {
            schema_version: "1".into(),
            events: vec![
                event("i", "index", Some("true"), None, 0, 0),
                invalid,
                event("early", "outcome", Some("true"), None, 3, 2),
            ],
        };
        let row = CohortRow {
            patient_id: "p".into(),
            episode_id: "e".into(),
            index_day: 0,
            values: BTreeMap::new(),
            eligibility_values: BTreeMap::new(),
            source_event_ids: vec!["unknown".into(), "bad".into()],
        };
        let d = diagnostics(&s, &f, &[row], &[]);
        for name in [
            "recorded_before_event",
            "missing_provenance",
            "unresolved_source_references",
            "inconsistent_source_provenance",
            "eligibility_late_recorded_candidates",
            "eligibility_future_information_leakage",
        ] {
            assert_eq!(
                d.iter().find(|x| x.metric == name).unwrap().numerator,
                1,
                "{name}"
            );
        }
    }
}
