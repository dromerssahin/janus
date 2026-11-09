use std::{fs, path::Path, process::Command};

fn cli(args: &[&str]) -> bool {
    Command::new(env!("CARGO_BIN_EXE_janus-cli"))
        .args(args)
        .output()
        .unwrap()
        .status
        .success()
}

#[test]
fn artifacts_are_complete_repeatable_and_invalid_inputs_leave_no_output() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let study = root.join("examples/study.yaml");
    let fixture = root.join("examples/fixture.yaml");
    let dir = std::env::temp_dir().join(format!("janus-artifacts-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let first = dir.join("first");
    let second = dir.join("second");
    let study = study.to_str().unwrap();
    let fixture = fixture.to_str().unwrap();
    let first_str = first.to_str().unwrap();
    assert!(cli(&["validate", study, fixture]));
    assert!(cli(&["run", study, fixture, first_str]));
    assert!(!cli(&["run", study, fixture, first_str]));
    assert!(cli(&["run", study, fixture, second.to_str().unwrap()]));
    let manifest: serde_yaml::Value =
        serde_yaml::from_slice(&fs::read(first.join("manifest.yaml")).unwrap()).unwrap();
    let names = [
        "cohort.yaml",
        "exclusions.yaml",
        "summary.yaml",
        "integrity.yaml",
        "diagnostics.yaml",
        "manifest.yaml",
    ];
    let listed = manifest["artifacts"].as_sequence().unwrap();
    assert_eq!(listed.len(), names.len());
    for name in names {
        assert!(listed.iter().any(|v| v.as_str() == Some(name)));
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(second.join(name)).unwrap()
        );
    }
    assert_eq!(fs::read_dir(&first).unwrap().count(), names.len());
    let malformed = dir.join("malformed.yaml");
    fs::write(&malformed, "schema_version: '['\n").unwrap();
    for (s, f, name) in [
        (malformed.to_str().unwrap(), fixture, "bad-study"),
        (study, malformed.to_str().unwrap(), "bad-fixture"),
    ] {
        let output = dir.join(name);
        assert!(!cli(&["run", s, f, output.to_str().unwrap()]));
        assert!(!output.exists());
    }
    let invalid_value = dir.join("invalid-value.yaml");
    let original = fs::read_to_string(fixture).unwrap();
    fs::write(
        &invalid_value,
        original.replacen("value: \"true\"", "value: \"invalid\"", 1),
    )
    .unwrap();
    let output = dir.join("invalid-value-output");
    assert!(!cli(&["validate", study, invalid_value.to_str().unwrap()]));
    assert!(!cli(&[
        "run",
        study,
        invalid_value.to_str().unwrap(),
        output.to_str().unwrap()
    ]));
    assert!(!output.exists());
    fs::remove_dir_all(dir).unwrap();
}
