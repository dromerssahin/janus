//! Study-specific coherence contracts and reproducibility manifests.
//!
//! These types deliberately describe the contract and its limits; they do not
//! encode clinical plausibility rules or infer timing and missingness.
use crate::Error;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CoherenceContract {
    pub schema_version: String,
    pub contract_id: String,
    pub status: String,
    pub study: String,
    pub patient_unit: String,
    pub variables: Vec<ContractVariable>,
    pub limitations: Vec<String>,
    pub unresolved_assumptions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ContractVariable {
    pub name: String,
    pub role: String,
    pub meaning: String,
    pub timing: String,
    pub units: String,
    pub allowed_values: Vec<String>,
    pub missing_is_structural_absence: bool,
}

impl CoherenceContract {
    pub fn validate(&self) -> Result<(), Error> {
        if self.schema_version != "1" || self.status.trim().is_empty() {
            return Err(Error::Input(
                "unsupported or incomplete coherence contract".into(),
            ));
        }
        if [&self.contract_id, &self.study, &self.patient_unit]
            .iter()
            .any(|s| s.trim().is_empty())
            || self.variables.is_empty()
        {
            return Err(Error::Input(
                "coherence contract has empty required fields".into(),
            ));
        }
        let mut names = HashSet::new();
        for variable in &self.variables {
            if [
                &variable.name,
                &variable.role,
                &variable.meaning,
                &variable.timing,
                &variable.units,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
                || variable.allowed_values.is_empty()
                || variable.allowed_values.iter().any(|v| v.trim().is_empty())
                || !names.insert(&variable.name)
            {
                return Err(Error::Input(format!(
                    "invalid or duplicate contract variable: {}",
                    variable.name
                )));
            }
        }
        if self.limitations.is_empty() || self.limitations.iter().any(|s| s.trim().is_empty()) {
            return Err(Error::Input(
                "coherence contract must state limitations".into(),
            ));
        }
        if self
            .unresolved_assumptions
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err(Error::Input(
                "contract has an empty unresolved assumption".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProtocolManifest {
    pub schema_version: String,
    pub protocol_id: String,
    pub contract_id: String,
    pub candidate: String,
    pub preprocessing: String,
    pub populations: Vec<String>,
    pub seeds: Vec<u64>,
    pub software: String,
    pub source_fingerprints: Vec<String>,
    pub reviewer_protocol_version: Option<String>,
    pub reservation_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CandidateComparisonManifest {
    pub schema_version: String,
    pub protocol_id: String,
    pub contract_id: String,
    pub candidates: Vec<ProtocolCandidate>,
    pub mapping_fingerprint: String,
    pub populations: Vec<String>,
    pub sample_count: usize,
    pub seeds: Vec<u64>,
    pub metrics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProtocolCandidate {
    pub name: String,
    pub preprocessing: String,
    pub status: String,
}

impl CandidateComparisonManifest {
    pub fn validate(&self) -> Result<(), Error> {
        if self.schema_version != "1"
            || self.protocol_id.trim().is_empty()
            || self.contract_id.trim().is_empty()
            || self.mapping_fingerprint.trim().is_empty()
            || self.sample_count == 0
            || self.candidates.len() < 2
            || self.populations.is_empty()
            || self.seeds.is_empty()
            || self.metrics.is_empty()
            || self.populations.iter().any(|v| v.trim().is_empty())
            || self.metrics.iter().any(|v| v.trim().is_empty())
            || self.candidates.iter().any(|candidate| {
                candidate.name.trim().is_empty()
                    || candidate.preprocessing.trim().is_empty()
                    || candidate.status.trim().is_empty()
            })
        {
            return Err(Error::Input(
                "incomplete candidate comparison manifest".into(),
            ));
        }
        let names: HashSet<_> = self
            .candidates
            .iter()
            .map(|candidate| &candidate.name)
            .collect();
        if names.len() != self.candidates.len() {
            return Err(Error::Input(
                "candidate comparison has duplicate candidates".into(),
            ));
        }
        let preprocessing: HashSet<_> = self
            .candidates
            .iter()
            .map(|candidate| &candidate.preprocessing)
            .collect();
        if preprocessing.len() != 1 {
            return Err(Error::Input(
                "candidate comparison preprocessing is not identical".into(),
            ));
        }
        Ok(())
    }
}

impl ProtocolManifest {
    pub fn validate(&self) -> Result<(), Error> {
        if self.schema_version != "1"
            || self.protocol_id.trim().is_empty()
            || self.contract_id.trim().is_empty()
            || self.candidate.trim().is_empty()
            || self.preprocessing.trim().is_empty()
            || self.software.trim().is_empty()
            || self.reservation_status.trim().is_empty()
            || self.populations.is_empty()
            || self.seeds.is_empty()
            || self.source_fingerprints.is_empty()
            || self.populations.iter().any(|s| s.trim().is_empty())
            || self.source_fingerprints.iter().any(|s| s.trim().is_empty())
        {
            return Err(Error::Input("incomplete protocol manifest".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fictional_contract_and_manifest_validate() {
        let contract: CoherenceContract =
            serde_yaml::from_str(include_str!("../../../examples/coherence-contract.yaml"))
                .unwrap();
        contract.validate().unwrap();
        let manifest: ProtocolManifest =
            serde_yaml::from_str(include_str!("../../../examples/protocol-manifest.yaml")).unwrap();
        manifest.validate().unwrap();
        assert_eq!(manifest.contract_id, contract.contract_id);
        let comparison: CandidateComparisonManifest =
            serde_yaml::from_str(include_str!("../../../examples/candidate-comparison.yaml"))
                .unwrap();
        comparison.validate().unwrap();
    }

    #[test]
    fn contract_rejects_duplicate_variables_and_missing_limits() {
        let mut contract: CoherenceContract =
            serde_yaml::from_str(include_str!("../../../examples/coherence-contract.yaml"))
                .unwrap();
        contract.variables.push(contract.variables[0].clone());
        assert!(contract.validate().is_err());
        contract.variables.pop();
        contract.limitations.clear();
        assert!(contract.validate().is_err());
    }

    #[test]
    fn candidate_comparison_requires_identical_preprocessing() {
        let manifest = CandidateComparisonManifest {
            schema_version: "1".into(),
            protocol_id: "fictional".into(),
            contract_id: "contract".into(),
            candidates: vec![
                ProtocolCandidate {
                    name: "forest".into(),
                    preprocessing: "same".into(),
                    status: "baseline".into(),
                },
                ProtocolCandidate {
                    name: "neural".into(),
                    preprocessing: "same".into(),
                    status: "exploratory".into(),
                },
            ],
            mapping_fingerprint: "map".into(),
            populations: vec!["development".into()],
            sample_count: 10,
            seeds: vec![1, 2],
            metrics: vec!["marginal_tvd".into(), "joint_tvd".into()],
        };
        manifest.validate().unwrap();
        let mut changed = manifest.clone();
        changed.candidates[1].preprocessing = "different".into();
        assert!(changed.validate().is_err());
    }
}
