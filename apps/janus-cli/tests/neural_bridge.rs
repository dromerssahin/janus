use janus::neural::{GeneratorKind, NeuralGeneratorManifest, NeuralModelType};
use std::{
    fs,
    path::Path,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_fictional_study(path: &Path) {
    fs::write(
        path,
        r#"schema_version: "2"
name: fictional_neural_test
unit: episode
variables:
  - {name: exposure, kind: boolean, role: index_context}
  - {name: age, kind: integer, role: baseline}
  - {name: group, kind: string, role: index_context}
  - {name: outcome, kind: boolean, role: follow_up_outcome}
index: exposure
eligibility: []
follow_up_days: 30
"#,
    )
    .unwrap();
}

fn write_fictional_training_csv(path: &Path) {
    let mut csv = String::from("exposure,age,group,outcome\n");
    for i in 0..20 {
        let exposure = if i % 2 == 0 { "true" } else { "false" };
        let age = 30 + (i * 2) % 40;
        let group = if i % 3 == 0 { "control" } else { "active" };
        let outcome = if i % 4 == 0 { "true" } else { "false" };
        csv.push_str(&format!("{exposure},{age},{group},{outcome}\n"));
    }
    fs::write(path, csv).unwrap();
}

#[test]
fn neural_ctgan_fast_epoch_mock_run_and_deterministic_replay() {
    let dir = unique_temp_dir("janus-neural-ctgan-test");
    let study_path = dir.join("study.yaml");
    let train_path = dir.join("train.csv");
    let config_path = dir.join("ctgan.json");
    let out1 = dir.join("out1");
    let out2 = dir.join("out2");

    write_fictional_study(&study_path);
    write_fictional_training_csv(&train_path);
    fs::write(
        &config_path,
        r#"{
  "model_type": "ctgan",
  "epochs": 5,
  "batch_size": 10,
  "pac": 2,
  "embedding_dim": 16,
  "generator_dim": [32, 32],
  "discriminator_dim": [32, 32],
  "seed": 123,
  "n_samples": 15
}"#,
    )
    .unwrap();

    for out in [&out1, &out2] {
        let output = Command::new(env!("CARGO_BIN_EXE_janus-cli"))
            .args([
                "generate",
                study_path.to_str().unwrap(),
                config_path.to_str().unwrap(),
                out.to_str().unwrap(),
                "--generator",
                "neural-ctgan",
                "--training-data",
                train_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "janus-cli generate --generator neural-ctgan failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    for artifact in [
        "samples.csv",
        "model.pkl",
        "manifest.json",
        "neural_manifest.json",
        "config.json",
        "study.yaml",
    ] {
        assert!(out1.join(artifact).is_file(), "missing artifact {artifact}");
    }

    let samples1 = fs::read_to_string(out1.join("samples.csv")).unwrap();
    let samples2 = fs::read_to_string(out2.join("samples.csv")).unwrap();
    assert_eq!(
        samples1, samples2,
        "deterministic seed must produce identical synthetic samples"
    );
    assert_eq!(samples1.lines().count(), 16, "header + 15 sampled rows");

    let manifest_raw = fs::read_to_string(out1.join("manifest.json")).unwrap();
    let manifest = NeuralGeneratorManifest::from_json(&manifest_raw).unwrap();
    assert_eq!(manifest.generator_kind, GeneratorKind::Neural);
    assert_eq!(manifest.model_type, NeuralModelType::Ctgan);
    assert_eq!(manifest.epochs, 5);
    assert_eq!(manifest.seed, 123);
    assert_eq!(manifest.n_samples, 15);
    assert_eq!(manifest.training_rows, 20);
    assert!(manifest.training_dataset_fingerprint.starts_with("sha256:"));
    assert!(manifest.samples_fingerprint.starts_with("sha256:"));
    assert!(manifest.timestamp.ends_with('Z'));

    let reserialized = manifest.to_json().unwrap();
    let roundtrip = NeuralGeneratorManifest::from_json(&reserialized).unwrap();
    assert_eq!(manifest, roundtrip);

    let manifest2_raw = fs::read_to_string(out2.join("manifest.json")).unwrap();
    let manifest2 = NeuralGeneratorManifest::from_json(&manifest2_raw).unwrap();
    assert_eq!(manifest.samples_fingerprint, manifest2.samples_fingerprint);
    assert_eq!(
        manifest.training_dataset_fingerprint,
        manifest2.training_dataset_fingerprint
    );

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn neural_tvae_fast_epoch_mock_run() {
    let dir = unique_temp_dir("janus-neural-tvae-test");
    let study_path = dir.join("study.yaml");
    let train_path = dir.join("train.csv");
    let config_path = dir.join("tvae.json");
    let out = dir.join("out");

    write_fictional_study(&study_path);
    write_fictional_training_csv(&train_path);
    fs::write(
        &config_path,
        r#"{
  "model_type": "tvae",
  "epochs": 5,
  "batch_size": 10,
  "embedding_dim": 16,
  "compress_dims": [16, 16],
  "decompress_dims": [16, 16],
  "seed": 77,
  "n_samples": 10
}"#,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_janus-cli"))
        .args([
            "generate",
            study_path.to_str().unwrap(),
            config_path.to_str().unwrap(),
            out.to_str().unwrap(),
            "--generator",
            "neural-ctgan",
            "--training-data",
            train_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "janus-cli generate (TVAE) failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let samples = fs::read_to_string(out.join("samples.csv")).unwrap();
    assert_eq!(samples.lines().count(), 11, "header + 10 sampled rows");

    let manifest_raw = fs::read_to_string(out.join("manifest.json")).unwrap();
    let manifest = NeuralGeneratorManifest::from_json(&manifest_raw).unwrap();
    assert_eq!(manifest.model_type, NeuralModelType::Tvae);
    assert_eq!(manifest.epochs, 5);
    assert_eq!(manifest.seed, 77);
    assert_eq!(manifest.n_samples, 10);

    fs::remove_dir_all(dir).unwrap();
}
