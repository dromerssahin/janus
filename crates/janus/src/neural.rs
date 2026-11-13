use crate::Error;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// Selects which generator backend `janus-cli generate` executes.
///
/// Decision: Keep `Configured` as the default to preserve backwards
/// compatibility with existing YAML-configured cohort generation workflows,
/// and add `Neural` for the Python CTGAN/TVAE bridge (`--generator neural-ctgan`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GeneratorKind {
    #[default]
    Configured,
    #[serde(rename = "neural-ctgan", alias = "neural")]
    Neural,
}

/// Supported neural tabular model architectures in `scripts/neural_bridge.py`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NeuralModelType {
    #[default]
    Ctgan,
    Tvae,
}

fn default_epochs() -> usize {
    300
}

fn default_batch_size() -> usize {
    500
}

fn default_seed() -> u64 {
    42
}

fn default_n_samples() -> usize {
    100
}

fn default_embedding_dim() -> usize {
    128
}

/// Hyperparameter and execution configuration for the Python CTGAN/TVAE bridge.
///
/// Decision: Keep this schema study-agnostic (no clinical variable assumptions)
/// and mirror `ctgan` package hyperparameters directly so the Python bridge
/// remains a thin interface layer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NeuralGeneratorConfig {
    #[serde(default)]
    pub model_type: NeuralModelType,
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_n_samples")]
    pub n_samples: usize,
    #[serde(default = "default_embedding_dim")]
    pub embedding_dim: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator_dim: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discriminator_dim: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compress_dims: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decompress_dims: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator_lr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discriminator_lr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pac: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discriminator_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_factor: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discrete_columns: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda: Option<bool>,
}

impl Default for NeuralGeneratorConfig {
    fn default() -> Self {
        Self {
            model_type: NeuralModelType::Ctgan,
            epochs: default_epochs(),
            batch_size: default_batch_size(),
            seed: default_seed(),
            n_samples: default_n_samples(),
            embedding_dim: default_embedding_dim(),
            generator_dim: None,
            discriminator_dim: None,
            compress_dims: None,
            decompress_dims: None,
            generator_lr: None,
            discriminator_lr: None,
            pac: None,
            discriminator_steps: None,
            l2scale: None,
            loss_factor: None,
            discrete_columns: None,
            training_data: None,
            cuda: None,
        }
    }
}

impl NeuralGeneratorConfig {
    /// Validate basic hyperparameter invariants before spawning Python.
    pub fn validate(&self) -> Result<(), Error> {
        if self.epochs == 0 {
            return Err(Error::Input("neural generator epochs must be > 0".into()));
        }
        if self.batch_size == 0 {
            return Err(Error::Input(
                "neural generator batch_size must be > 0".into(),
            ));
        }
        if self.n_samples == 0 {
            return Err(Error::Input(
                "neural generator n_samples must be > 0".into(),
            ));
        }
        if self.embedding_dim == 0 {
            return Err(Error::Input(
                "neural generator embedding_dim must be > 0".into(),
            ));
        }
        if self.model_type == NeuralModelType::Ctgan {
            let pac = self.pac.unwrap_or(10);
            if pac == 0 || !self.batch_size.is_multiple_of(pac) {
                return Err(Error::Input(format!(
                    "CTGAN requires pac > 0 and batch_size ({}) divisible by pac ({pac})",
                    self.batch_size
                )));
            }
        }
        Ok(())
    }
}

/// Metadata emitted directly by `scripts/neural_bridge.py`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeuralBridgeManifest {
    pub schema_version: String,
    pub model_type: NeuralModelType,
    pub hyperparameters: serde_json::Value,
    pub epochs: usize,
    pub seed: u64,
    pub n_samples: usize,
    pub training_dataset_fingerprint: String,
    pub training_rows: usize,
    pub training_columns: Vec<String>,
    pub discrete_columns: Vec<String>,
    pub samples_fingerprint: String,
    pub timestamp: String,
    pub python_version: String,
    pub ctgan_version: String,
    pub torch_version: String,
    pub artifacts: Vec<String>,
}

/// Complete Janus manifest for a neural generator run (`manifest.json`).
///
/// Captures hyperparameters, epochs, training dataset fingerprint, seed,
/// timestamp, software environment, and reproducibility limitations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeuralGeneratorManifest {
    pub schema_version: String,
    pub generator_kind: GeneratorKind,
    pub model_type: NeuralModelType,
    pub hyperparameters: serde_json::Value,
    pub epochs: usize,
    pub seed: u64,
    pub n_samples: usize,
    pub training_dataset_fingerprint: String,
    pub training_rows: usize,
    pub training_columns: Vec<String>,
    pub discrete_columns: Vec<String>,
    pub samples_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    pub timestamp: String,
    pub python_version: String,
    pub ctgan_version: String,
    pub torch_version: String,
    pub software_version: String,
    pub artifacts: Vec<String>,
    pub reproducibility_limits: String,
}

impl NeuralGeneratorManifest {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// Locate `scripts/neural_bridge.py` and its enclosing `uv` project root.
///
/// Resolution order:
/// 1. Explicit path argument
/// 2. `JANUS_NEURAL_BRIDGE` environment variable
/// 3. `./scripts/neural_bridge.py` relative to current working directory
/// 4. Ancestors of the current executable
/// 5. Compile-time workspace root fallback (`CARGO_MANIFEST_DIR/../../scripts/neural_bridge.py`)
pub fn resolve_bridge_script(explicit: Option<&Path>) -> Result<(PathBuf, PathBuf), Error> {
    let mut candidates = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Ok(env_path) = std::env::var("JANUS_NEURAL_BRIDGE") {
        candidates.push(PathBuf::from(env_path));
    }
    candidates.push(PathBuf::from("scripts/neural_bridge.py"));
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            candidates.push(ancestor.join("scripts/neural_bridge.py"));
        }
    }
    let workspace_fallback =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/neural_bridge.py");
    candidates.push(workspace_fallback);

    for candidate in candidates {
        if candidate.is_file() {
            let canonical = candidate.canonicalize()?;
            let project_root = canonical
                .parent()
                .and_then(|p| p.parent())
                .ok_or_else(|| {
                    Error::Input(format!(
                        "cannot determine uv project root from bridge path {}",
                        canonical.display()
                    ))
                })?
                .to_path_buf();
            return Ok((canonical, project_root));
        }
    }

    Err(Error::Input(
        "unable to locate scripts/neural_bridge.py; pass --bridge-script or set JANUS_NEURAL_BRIDGE"
            .into(),
    ))
}

/// Invoke `scripts/neural_bridge.py` via `uv run` in `work_dir` and parse its manifest.
///
/// Writes `config.json`, `samples.csv`, `model.pkl`, and `neural_manifest.json`
/// inside `work_dir`.
pub fn run_neural_bridge(
    input_data: &Path,
    config: &NeuralGeneratorConfig,
    work_dir: &Path,
    bridge_script: Option<&Path>,
) -> Result<NeuralBridgeManifest, Error> {
    config.validate()?;
    if !input_data.is_file() {
        return Err(Error::Input(format!(
            "training dataset not found: {}",
            input_data.display()
        )));
    }

    let (script_path, project_root) = resolve_bridge_script(bridge_script)?;
    fs::create_dir_all(work_dir)?;

    let config_path = work_dir.join("config.json");
    let samples_path = work_dir.join("samples.csv");
    let model_path = work_dir.join("model.pkl");
    let manifest_path = work_dir.join("neural_manifest.json");

    let config_json = serde_json::to_string_pretty(config)
        .map_err(|e| Error::Input(format!("failed to serialize neural config: {e}")))?;
    fs::write(&config_path, config_json)?;

    let output = Command::new("uv")
        .arg("run")
        .arg("--project")
        .arg(&project_root)
        .arg(&script_path)
        .arg("--input")
        .arg(input_data)
        .arg("--config")
        .arg(&config_path)
        .arg("--output-samples")
        .arg(&samples_path)
        .arg("--output-model")
        .arg(&model_path)
        .arg("--output-manifest")
        .arg(&manifest_path)
        .output()
        .map_err(|e| Error::Input(format!("failed to execute uv neural bridge: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(Error::Input(format!(
            "neural bridge exited with {}: {}{}",
            output.status,
            stderr.trim(),
            if stdout.trim().is_empty() {
                String::new()
            } else {
                format!("\nstdout: {}", stdout.trim())
            }
        )));
    }

    let manifest_raw = fs::read_to_string(&manifest_path)?;
    serde_json::from_str(&manifest_raw)
        .map_err(|e| Error::Input(format!("invalid neural bridge manifest JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_kind_serde_roundtrip() {
        let yaml_neural = serde_yaml::to_string(&GeneratorKind::Neural).unwrap();
        assert_eq!(yaml_neural.trim(), "neural-ctgan");
        let parsed: GeneratorKind = serde_yaml::from_str("neural-ctgan").unwrap();
        assert_eq!(parsed, GeneratorKind::Neural);
        let parsed_alias: GeneratorKind = serde_yaml::from_str("neural").unwrap();
        assert_eq!(parsed_alias, GeneratorKind::Neural);
        let parsed_default: GeneratorKind = serde_yaml::from_str("configured").unwrap();
        assert_eq!(parsed_default, GeneratorKind::Configured);
    }

    #[test]
    fn neural_config_validation_rejects_invalid_batch_size_and_pac() {
        let mut cfg = NeuralGeneratorConfig {
            epochs: 5,
            batch_size: 15,
            pac: Some(10),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        cfg.pac = Some(5);
        assert!(cfg.validate().is_ok());

        cfg.epochs = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn neural_manifest_json_roundtrip() {
        let manifest = NeuralGeneratorManifest {
            schema_version: "1".into(),
            generator_kind: GeneratorKind::Neural,
            model_type: NeuralModelType::Ctgan,
            hyperparameters: serde_json::json!({"epochs": 5, "batch_size": 10, "pac": 2}),
            epochs: 5,
            seed: 42,
            n_samples: 20,
            training_dataset_fingerprint: "sha256:abc123".into(),
            training_rows: 30,
            training_columns: vec!["age".into(), "group".into()],
            discrete_columns: vec!["group".into()],
            samples_fingerprint: "sha256:def456".into(),
            study_fingerprint: Some("fnv1a64:1111".into()),
            config_fingerprint: Some("fnv1a64:2222".into()),
            timestamp: "2026-11-13T10:00:00Z".into(),
            python_version: "3.13.18".into(),
            ctgan_version: "0.11.0".into(),
            torch_version: "2.7.0".into(),
            software_version: "0.1.0".into(),
            artifacts: vec![
                "samples.csv".into(),
                "model.pkl".into(),
                "manifest.json".into(),
            ],
            reproducibility_limits: "Deterministic seed tested on single environment only.".into(),
        };

        let json = manifest.to_json().unwrap();
        let decoded = NeuralGeneratorManifest::from_json(&json).unwrap();
        assert_eq!(manifest, decoded);
    }
}
