use std::{fs, path::PathBuf, process::Command};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn janus_bin() -> &'static str {
    env!("CARGO_BIN_EXE_janus-cli")
}

#[test]
fn audit_coherence_passes_on_fictional_neurovascular_demo_and_rejects_bad_inputs() {
    let root = repo_root();
    let demo_csv = root.join("examples/demo_neurovascular_fictional.csv");
    let demo_rules = root.join("examples/coherence_rules_neurovascular_v2.yaml");
    assert!(demo_csv.is_file(), "missing fictional demo CSV");
    assert!(demo_rules.is_file(), "missing fictional demo rules YAML");

    let tmp = std::env::temp_dir().join(format!("janus-v020-coh-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let out_json = tmp.join("coh.json");
    let status = Command::new(janus_bin())
        .args([
            "audit-coherence",
            "--input",
            demo_csv.to_str().unwrap(),
            "--rules",
            demo_rules.to_str().unwrap(),
            "--apply-derivations",
            "--output",
            out_json.to_str().unwrap(),
        ])
        .current_dir(&root)
        .status()
        .unwrap();
    assert!(status.success(), "audit-coherence failed on fictional demo");

    let parsed: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(parsed["raw"]["total_rows"], 200);
    assert_eq!(parsed["raw"]["rows_with_any_hard_violation"], 0);
    assert_eq!(parsed["post_derived"]["rows_with_any_hard_violation"], 0);
    assert!(
        parsed["derivation_audit"]["total_newly_missing_from_observed"].is_u64()
            || parsed["derivation_audit"]["total_newly_missing_from_observed"].is_null()
    );

    // Incompatible schema (examples/source.csv) MUST exit non-zero and name missing required columns
    let incompat_csv = root.join("examples/source.csv");
    assert!(incompat_csv.is_file(), "missing examples/source.csv");
    let incompat_out = Command::new(janus_bin())
        .args([
            "audit-coherence",
            "--input",
            incompat_csv.to_str().unwrap(),
            "--rules",
            demo_rules.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        !incompat_out.status.success(),
        "audit-coherence MUST reject incompatible schema examples/source.csv"
    );
    let incompat_err = String::from_utf8_lossy(&incompat_out.stderr);
    assert!(
        incompat_err.contains("missing required column"),
        "expected missing required column message, got: {incompat_err}"
    );

    // Malformed YAML must exit non-zero
    let bad_yaml = tmp.join("bad.yaml");
    fs::write(&bad_yaml, "schema_version: [broken").unwrap();
    let bad_status = Command::new(janus_bin())
        .args([
            "audit-coherence",
            "--input",
            demo_csv.to_str().unwrap(),
            "--rules",
            bad_yaml.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(!bad_status.status.success(), "expected failure on malformed YAML");

    // Bad schema version must exit non-zero
    let bad_ver = tmp.join("bad_ver.yaml");
    fs::write(&bad_ver, "schema_version: '99'\ncontract_id: bad\n").unwrap();
    let ver_status = Command::new(janus_bin())
        .args([
            "audit-coherence",
            "--input",
            demo_csv.to_str().unwrap(),
            "--rules",
            bad_ver.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(!ver_status.status.success(), "expected failure on bad schema_version");

    // Missing CSV must exit non-zero
    let miss_status = Command::new(janus_bin())
        .args([
            "audit-coherence",
            "--input",
            tmp.join("nonexistent.csv").to_str().unwrap(),
            "--rules",
            demo_rules.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(!miss_status.status.success(), "expected failure on missing CSV");

    fs::remove_dir_all(&tmp).unwrap();
}

#[test]
fn benchmark_suite_patient_grouped_zero_leak_and_error_handling() {
    let root = repo_root();
    let demo_csv = root.join("examples/demo_neurovascular_fictional.csv");
    let demo_rules = root.join("examples/coherence_rules_neurovascular_v2.yaml");
    let tmp = std::env::temp_dir().join(format!("janus-v020-bench-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let cfg = tmp.join("cfg.yaml");
    fs::write(
        &cfg,
        r#"schema_version: "2"
protocol_id: test-v020-integration
contract_id: aneurysm-stent-hemodynamics-fictional-demo-v2
candidate_names: [marginal, row-bootstrap, forest]
outer_split_seeds: [42]
train_proportion: 0.70
sample_count_per_draw: 40
inner_sample_seeds: [11]
min_count_suppression: 5
include_legacy_tvd: true
privacy_config:
  quasi_identifiers: [age_years, sex, treatment_group]
  exclude_derived_columns: [baseline_prox_area_mm2]
"#,
    )
    .unwrap();

    let out_dir = tmp.join("out");
    let out = Command::new(janus_bin())
        .args([
            "benchmark-suite",
            "--config",
            cfg.to_str().unwrap(),
            "--input",
            demo_csv.to_str().unwrap(),
            "--rules",
            demo_rules.to_str().unwrap(),
            "--patient-id-column",
            "patient_id",
            "--output",
            out_dir.to_str().unwrap(),
        ])
        .current_dir(&tmp)
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    // Only cfg.yaml and out/ may exist inside tmp (zero stray files).
    let mut entries: Vec<String> = fs::read_dir(&tmp)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    entries.sort();
    assert_eq!(entries, vec!["cfg.yaml", "out"]);

    let raw = fs::read_to_string(out_dir.join("benchmark_manifest.json")).unwrap();
    assert!(!raw.contains("FICT-"), "patient_id leaked into benchmark manifest");
    assert!(!raw.contains("suppressed_pairwise_complete_split0"), "pairwise denominator matrix must be removed");
    let m: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(m["patient_grouped_split"], true);
    assert_eq!(m["uncertainty_method"], "nadeau_bengio_2003_resampled_t_ci95");
    assert_eq!(m["split_group_audits"][0]["overlapping_patients"], 0);
    assert_eq!(m["software_version"], "0.2.0");
    let sm_val = m["summaries"][0]["dcr_closer_to_train_share_size_matched"]["mean"]
        .as_f64()
        .unwrap();
    assert!((0.0..=1.0).contains(&sm_val));

    // Existing output directory must be rejected
    let overwrite = Command::new(janus_bin())
        .args([
            "benchmark-suite",
            "--config",
            cfg.to_str().unwrap(),
            "--input",
            demo_csv.to_str().unwrap(),
            "--output",
            out_dir.to_str().unwrap(),
        ])
        .current_dir(&tmp)
        .output()
        .unwrap();
    assert!(!overwrite.status.success(), "expected refusal to overwrite existing output dir");

    // Missing patient_id column must fail cleanly
    let bad_pid = Command::new(janus_bin())
        .args([
            "benchmark-suite",
            "--config",
            cfg.to_str().unwrap(),
            "--input",
            demo_csv.to_str().unwrap(),
            "--patient-id-column",
            "does_not_exist",
            "--output",
            tmp.join("out_bad_pid").to_str().unwrap(),
        ])
        .current_dir(&tmp)
        .output()
        .unwrap();
    assert!(!bad_pid.status.success(), "expected failure on missing patient_id column");

    // Unknown candidate must fail cleanly
    let bad_cfg = tmp.join("bad_cfg.yaml");
    fs::write(
        &bad_cfg,
        r#"schema_version: "2"
protocol_id: test-bad-cand
contract_id: c1
candidate_names: [not-a-real-generator]
outer_split_seeds: [42]
train_proportion: 0.70
sample_count_per_draw: 20
inner_sample_seeds: [11]
"#,
    )
    .unwrap();
    let bad_cand = Command::new(janus_bin())
        .args([
            "benchmark-suite",
            "--config",
            bad_cfg.to_str().unwrap(),
            "--input",
            demo_csv.to_str().unwrap(),
            "--output",
            tmp.join("out_bad_cand").to_str().unwrap(),
        ])
        .current_dir(&tmp)
        .output()
        .unwrap();
    assert!(!bad_cand.status.success(), "expected failure on unknown candidate");

    fs::remove_dir_all(&tmp).unwrap();
}
