use clap::{Parser, Subcommand};
use janus::*;
use std::{
    fs,
    path::{Path, PathBuf},
};
fn write_artifacts(
    output: &Path,
    artifacts: &[(&str, String)],
) -> Result<(), Box<dyn std::error::Error>> {
    if output.symlink_metadata().is_ok() {
        return Err("output directory already exists".into());
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut staging_name = output
        .file_name()
        .ok_or("output must have a file name")?
        .to_os_string();
    staging_name.push(".janus-staging");
    let staging = parent.join(staging_name);
    fs::create_dir(&staging)?;
    let write_result = (|| -> Result<(), std::io::Error> {
        for (name, contents) in artifacts {
            fs::write(staging.join(name), contents)?;
        }
        fs::rename(&staging, output)
    })();
    if let Err(error) = write_result {
        fs::remove_dir_all(&staging).ok();
        return Err(error.into());
    }
    Ok(())
}
fn load_fixture(path: &Path, study: &Study) -> Result<Fixture, Box<dyn std::error::Error>> {
    if path.extension().is_some_and(|ext| ext == "parquet") {
        janus::tabular::load_dataset(path, study)
    } else {
        Ok(load(path)?)
    }
}
#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum CliGeneratorKind {
    #[default]
    Configured,
    #[value(name = "neural-ctgan")]
    Neural,
}

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}
#[derive(Subcommand)]
enum Cmd {
    ValidateCsv {
        source: PathBuf,
        mapping: PathBuf,
    },
    ExportCsv {
        dataset: PathBuf,
        output: PathBuf,
    },
    Inspect {
        dataset: PathBuf,
        output: PathBuf,
    },
    ImportCsv {
        source: PathBuf,
        mapping: PathBuf,
        output: PathBuf,
    },
    DescribeFlat {
        source: PathBuf,
        config: PathBuf,
        output: PathBuf,
    },
    Evaluate {
        study: PathBuf,
        synthetic: PathBuf,
        reference: PathBuf,
        config: PathBuf,
        output: PathBuf,
        #[arg(long)]
        split_manifest: Option<PathBuf>,
        #[arg(long)]
        evidence_registry: Option<PathBuf>,
        #[arg(long)]
        synthetic_manifest: Option<PathBuf>,
    },
    Validate {
        study: PathBuf,
        fixture: PathBuf,
    },
    ValidateContract {
        contract: PathBuf,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        comparison: Option<PathBuf>,
    },
    /// Verify replay prerequisites and audit manifest reproducibility
    AuditReproducibility {
        /// Path to run manifest JSON with fingerprints, lockfile hash, platform metadata
        #[arg(long)]
        manifest: PathBuf,
        /// Optional split manifest with patient allocation fingerprint
        #[arg(long)]
        splits: Option<PathBuf>,
        /// Fail on any mismatch vs warn-only mode
        #[arg(long, default_value_t = false)]
        strict: bool,
    },
    /// Run forensic evaluation comparing real and synthetic datasets
    ForensicEval {
        /// Path to real dataset (CSV or Parquet)
        #[arg(long)]
        real: PathBuf,
        /// Path to synthetic dataset (CSV or Parquet)
        #[arg(long)]
        synthetic: PathBuf,
        /// Random seed for discriminator
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional JSON output path (defaults to stdout)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Run {
        study: PathBuf,
        fixture: PathBuf,
        output: PathBuf,
    },
    Generate {
        study: PathBuf,
        generator_config: PathBuf,
        output: PathBuf,
        #[arg(long)]
        evidence_registry: Option<PathBuf>,
        /// Generator backend: 'configured' (default YAML generator) or 'neural-ctgan'
        #[arg(long = "generator", value_enum, default_value_t = CliGeneratorKind::Configured)]
        generator_kind: CliGeneratorKind,
        /// Training dataset (.csv or .parquet) for neural-ctgan generation
        #[arg(long)]
        training_data: Option<PathBuf>,
        /// Optional override for scripts/neural_bridge.py path
        #[arg(long)]
        bridge_script: Option<PathBuf>,
    },
    Split {
        study: PathBuf,
        fixture: PathBuf,
        config: PathBuf,
        output: PathBuf,
        #[arg(long)]
        evidence_registry: Option<PathBuf>,
    },
    Fit {
        study: PathBuf,
        development: PathBuf,
        config: PathBuf,
        output: PathBuf,
        #[arg(long)]
        evidence_registry: Option<PathBuf>,
        #[arg(long)]
        split_manifest: Option<PathBuf>,
    },
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
        Cmd::ValidateCsv { source, mapping } => {
            let mapping: janus::tabular::CsvMapping = load(&mapping)?;
            let fixture = janus::tabular::read_csv(&source, &mapping)?;
            println!("valid: {} source rows", fixture.events.len());
        }
        Cmd::ExportCsv { dataset, output } => {
            let schema = janus::tabular::read_dataset_schema(&dataset)?;
            let fixture = janus::tabular::load_dataset(&dataset, &schema.mapping.study)?;
            janus::tabular::export_mapped_csv(&fixture, &schema.mapping, &output)?;
        }
        Cmd::Inspect { dataset, output } => {
            let schema = janus::tabular::read_dataset_schema(&dataset)?;
            janus::tabular::load_dataset(&dataset, &schema.mapping.study)?;
            let report = janus::tabular::inspect(&dataset, &schema.mapping.study)?;
            let mut report = serde_yaml::to_value(&report)?;
            let fields = report.as_mapping_mut().ok_or("invalid inspection report")?;
            fields.insert("dataset_schema".into(), serde_yaml::to_value(&schema)?);
            fields.insert(
                "validation_failures".into(),
                serde_yaml::to_value(Vec::<String>::new())?,
            );
            let mut manifest = serde_yaml::Mapping::new();
            manifest.insert("schema_version".into(), "1".into());
            manifest.insert(
                "artifacts".into(),
                serde_yaml::to_value(["inspection.yaml", "schema.yaml", "manifest.yaml"])?,
            );
            manifest.insert("software".into(), schema.creation_software.clone());
            manifest.insert(
                "study_fingerprint".into(),
                schema.study_fingerprint.clone().into(),
            );
            manifest.insert(
                "mapping_fingerprint".into(),
                schema.mapping_fingerprint.clone().into(),
            );
            manifest.insert(
                "data_fingerprint".into(),
                schema.data_fingerprint.clone().into(),
            );
            manifest.insert(
                "metrics".into(),
                serde_yaml::to_value([
                    "source_rows",
                    "distinct_patients",
                    "distinct_episodes",
                    "variable_missingness",
                    "numeric_moments_and_quantiles",
                    "categorical_frequencies",
                    "event_and_recording_timing",
                    "duplicate_event_ids",
                ])?,
            );
            write_artifacts(
                &output,
                &[
                    ("inspection.yaml", serde_yaml::to_string(&report)?),
                    ("schema.yaml", serde_yaml::to_string(&schema)?),
                    ("manifest.yaml", serde_yaml::to_string(&manifest)?),
                ],
            )?;
        }

        Cmd::ImportCsv {
            source,
            mapping,
            output,
        } => {
            let mapping: janus::tabular::CsvMapping = load(&mapping)?;
            let fixture = janus::tabular::read_csv(&source, &mapping)?;
            let mut schema = janus::tabular::dataset_schema(&mapping, fixture.events.len())?;
            if output.symlink_metadata().is_ok() {
                return Err("output directory already exists".into());
            }
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            fs::create_dir_all(parent)?;
            let mut staging_name = output
                .file_name()
                .ok_or("output must have a file name")?
                .to_os_string();
            staging_name.push(".janus-staging");
            let staging = parent.join(staging_name);
            fs::create_dir(&staging)?;
            let result = (|| -> Result<(), Box<dyn std::error::Error>> {
                janus::tabular::write_parquet(
                    &fixture,
                    &mapping.study,
                    &staging.join("data.parquet"),
                )?;
                schema.data_fingerprint =
                    janus::tabular::data_fingerprint(&staging.join("data.parquet"))?;
                fs::write(staging.join("schema.yaml"), serde_yaml::to_string(&schema)?)?;
                fs::write(
                    staging.join("validation.yaml"),
                    format!(
                        "schema_version: '1'\nvalid: true\nsource_rows: {}\nfailures: []\nchecks: [mapping, direct_identifier_headers, study_types, event_identifiers, timing, provenance, missingness, observation_metadata]\nlimitations:\n  - Header checks do not establish deidentification or governance approval.\n",
                        fixture.events.len()
                    ),
                )?;
                let mut manifest = serde_yaml::to_value(&schema)?;
                let fields = manifest
                    .as_mapping_mut()
                    .ok_or("invalid dataset manifest")?;
                fields.insert(
                    "artifacts".into(),
                    serde_yaml::to_value([
                        "data.parquet",
                        "schema.yaml",
                        "validation.yaml",
                        "manifest.yaml",
                    ])?,
                );
                fields.insert("limitations".into(), serde_yaml::to_value(["Declarations and header checks do not establish governance approval, anonymization, clinical validity, privacy, or external validity.", "Fingerprints are non-cryptographic identity checks and software and environment changes can affect reproducibility."])?);
                fs::write(
                    staging.join("manifest.yaml"),
                    serde_yaml::to_string(&manifest)?,
                )?;
                fs::rename(&staging, &output)?;
                Ok(())
            })();
            if result.is_err() {
                fs::remove_dir_all(&staging).ok();
            }
            result?;
            println!("wrote {}", output.display());
        }

        Cmd::DescribeFlat {
            source,
            config,
            output,
        } => {
            let source = source.canonicalize()?;
            let root = source
                .ancestors()
                .find(|ancestor| ancestor.file_name().is_some_and(|name| name == "datasets"))
                .ok_or("flat cohort source must be inside a datasets directory")?
                .to_path_buf();
            let config_path = config.canonicalize()?;
            let output_parent = output.parent().unwrap_or(Path::new("."));
            let output_parent = output_parent.canonicalize()?;
            let config: janus::tabular::FlatCohortConfig = load(&config_path)?;
            if !source.starts_with(&root)
                || !config_path.starts_with(&root)
                || !output_parent.starts_with(&root)
            {
                return Err("flat cohort input and output must remain under /datasets".into());
            }
            let report = janus::tabular::describe_flat_csv(&source, &config)?;
            let report_yaml = serde_yaml::to_string(&report)?;
            let manifest = janus::tabular::FlatCohortManifest {
                schema_version: "1".into(),
                source_fingerprint: janus::tabular::flat_fingerprint(&source)?,
                config_fingerprint: janus::yaml_fingerprint(&config)?,
                report_fingerprint: janus::yaml_fingerprint(&report)?,
                artifacts: vec!["report.yaml".into(), "manifest.yaml".into()],
                limitations: vec!["Fingerprints are non-cryptographic identity checks, not privacy guarantees.".into(), "Report contains aggregate cohort-derived data and must remain under approved storage terms.".into()],
            };
            write_artifacts(
                &output,
                &[
                    ("report.yaml", report_yaml),
                    ("manifest.yaml", serde_yaml::to_string(&manifest)?),
                ],
            )?;
            println!("wrote {}", output.display());
        }

        Cmd::Evaluate {
            study,
            synthetic,
            reference,
            config,
            output,
            split_manifest,
            evidence_registry,
            synthetic_manifest,
        } => {
            let config: EvaluationConfig = load(&config)?;
            let study: Study = load(&study)?;
            let reference_fixture = load_fixture(&reference, &study)?;
            validate_evidence_links(&study, None)?;
            let registry: Option<EvidenceRegistry> =
                evidence_registry.as_ref().map(|p| load(p)).transpose()?;
            if let Some(registry) = &registry {
                validate_registry_links(registry, &study, None)?;
            }
            let mut evidence = evidence_provenance(registry.as_ref(), &[&study.evidence])?;
            let holdout_provenance = if let Some(path) = split_manifest {
                let manifest: SplitManifest = load(&path)?;
                if manifest.evidence != evidence {
                    return Err("evidence does not match split manifest".into());
                }
                if let Some(fp) = &manifest.study_fingerprint {
                    if fp != &yaml_fingerprint(&study)? {
                        return Err("study does not match split manifest".into());
                    }
                }
                let expected = manifest
                    .holdout_fingerprint
                    .ok_or("split manifest has no holdout fingerprint")?;
                if fixture_fingerprint(&reference_fixture)? != expected {
                    return Err(
                        "reference does not match split manifest holdout fingerprint".into(),
                    );
                }
                Some("reference matched recorded holdout fixture fingerprint".to_string())
            } else {
                None
            };
            let synthetic_fixture = load_fixture(&synthetic, &study)?;
            if let Some(path) = synthetic_manifest {
                let manifest: serde_yaml::Value = load(&path)?;
                let recorded_fixture = manifest
                    .get("fixture_fingerprint")
                    .and_then(|v| v.as_str())
                    .ok_or("synthetic manifest has no fixture fingerprint")?;
                if recorded_fixture != fixture_fingerprint(&synthetic_fixture)? {
                    return Err("synthetic fixture does not match manifest".into());
                }
                let recorded_evidence: Option<EvidenceProvenance> = manifest
                    .get("evidence")
                    .cloned()
                    .map(serde_yaml::from_value)
                    .transpose()?;
                if recorded_evidence.as_ref().map(|e| &e.registry_fingerprint)
                    != evidence.as_ref().map(|e| &e.registry_fingerprint)
                {
                    return Err("evidence registry does not match synthetic manifest".into());
                }
                if let (Some(current), Some(recorded)) = (&mut evidence, recorded_evidence) {
                    if recorded.referenced_ids.iter().any(|id| {
                        !registry
                            .as_ref()
                            .is_some_and(|r| r.records.iter().any(|record| &record.id == id))
                    }) {
                        return Err("synthetic manifest references unknown evidence".into());
                    }
                    current.referenced_ids.extend(recorded.referenced_ids);
                    current.referenced_ids.sort();
                    current.referenced_ids.dedup();
                    current.records = current
                        .referenced_ids
                        .iter()
                        .map(|id| {
                            registry
                                .as_ref()
                                .unwrap()
                                .records
                                .iter()
                                .find(|record| &record.id == id)
                                .unwrap()
                                .clone()
                        })
                        .collect();
                }
            }
            let report = evaluate(&study, &synthetic_fixture, &reference_fixture, &config)?;
            let manifest = EvaluationManifest {
                schema_version: "1".into(),
                configuration: config.clone(),
                uncertainty: report.uncertainty.clone(),
                configuration_fingerprint: yaml_fingerprint(&config)?,
                artifacts: vec!["evaluation.yaml".into(), "manifest.yaml".into()],
                software_version: env!("CARGO_PKG_VERSION").into(),
                reproducibility_limits: "Repeatability depends on software, dependencies and environment; code revision and compiler flags are not recorded. Fingerprints identify serialized inputs only.".into(),
                study_name: study.name.clone(),
                study_schema_version: study.schema_version.clone(),
                study_fingerprint: yaml_fingerprint(&study)?,
                synthetic_fingerprint: fixture_fingerprint(&synthetic_fixture)?,
                reference_fingerprint: fixture_fingerprint(&reference_fixture)?,
                metric_definitions: vec!["Categorical marginals use observed included episodes; joints use complete observed pairs.".into(), "Temporal event distributions use all source events, including excluded episodes; index-relative distributions use events in indexed episodes. Episode spans use all source events. Episodes per patient use all source episodes.".into(), "Windows are inclusive relative to index event day; the latest event in the window recorded by its end determines observed, missing or absent, with indexed source episodes as denominator.".into(), "Last observed follow-up excludes the index event and includes observed values on days 0 through follow_up_days recorded by follow-up end; denominator is indexed episodes with such an event.".into(), "Temporal-order denominator is all source events; validation rejects recording before event.".into()],
                unperformed_checks: vec![if config.uncertainty.is_some() { "Clinical plausibility, privacy attacks, forensic detection, causal validity, external validation, uncertainty for temporal and longitudinal metrics, observation completeness and censoring assessment." } else { "Clinical plausibility, privacy attacks, forensic detection, causal validity, external validation, uncertainty, observation completeness and censoring assessment." }.into()],
                limitations: report.limitations.clone(),
                holdout_provenance,
                evidence,
                software: Some(software_identity()?),
            };
            write_artifacts(
                &output,
                &[
                    ("evaluation.yaml", serde_yaml::to_string(&report)?),
                    ("manifest.yaml", serde_yaml::to_string(&manifest)?),
                ],
            )?;
            println!("wrote {}", output.display());
        }
        Cmd::Generate {
            study,
            generator_config,
            output,
            evidence_registry,
            generator_kind,
            training_data,
            bridge_script,
        } => match generator_kind {
            CliGeneratorKind::Configured => {
                let study: Study = load(&study)?;
                let config: GeneratorConfig = load(&generator_config)?;
                validate_evidence_links(&study, Some(&config))?;
                let registry: Option<EvidenceRegistry> =
                    evidence_registry.as_ref().map(|p| load(p)).transpose()?;
                if let Some(registry) = &registry {
                    validate_registry_links(registry, &study, Some(&config))?;
                }
                let evidence =
                    evidence_provenance(registry.as_ref(), &[&study.evidence, &config.evidence])?;
                if let Some(expected) = &config.registry_fingerprint {
                    if evidence.as_ref().map(|e| &e.registry_fingerprint) != Some(expected) {
                        return Err("generator registry fingerprint does not match".into());
                    }
                }
                let fixture = generate(&study, &config)?;
                let mut r = run(&study, &fixture)?;
                r.manifest.evidence = evidence;
                r.manifest.software = Some(software_identity()?);
                r.manifest.study_fingerprint = Some(yaml_fingerprint(&study)?);
                r.manifest.generator_fingerprint = Some(yaml_fingerprint(&config)?);
                r.manifest.fixture_fingerprint = Some(fixture_fingerprint(&fixture)?);
                r.manifest.artifacts.push("fixture.yaml".into());
                r.manifest.artifacts.push("study.yaml".into());
                r.manifest.generator = Some(GeneratorManifest {
                    configuration: config.clone(),
                    rng: "SplitMix64; upper 53 bits mapped to [0,1)".into(),
                    software_version: env!("CARGO_PKG_VERSION").into(),
                    reproducibility_limits: if config.schema_version == "4" {
                        "Repeatability is tested only for the same software, dependencies and environment. Repeated counts and inclusive timing ranges are configured assumptions; complete observation is declared only when configured. This does not establish clinical plausibility, privacy, causal, censoring, or external validity.".into()
                    } else {
                        "Repeatability is tested only for the same software, dependencies and environment; floating-point and serialization behavior may differ across environments. Configured associations do not establish clinical, causal, privacy or external validity.".into()
                    },
                });
                let artifacts = [
                    ("study.yaml", serde_yaml::to_string(&study)?),
                    ("fixture.yaml", serde_yaml::to_string(&fixture)?),
                    ("cohort.yaml", serde_yaml::to_string(&r.cohort)?),
                    ("exclusions.yaml", serde_yaml::to_string(&r.exclusions)?),
                    ("summary.yaml", serde_yaml::to_string(&r.summary)?),
                    ("integrity.yaml", serde_yaml::to_string(&r.integrity)?),
                    ("diagnostics.yaml", serde_yaml::to_string(&r.diagnostics)?),
                    ("manifest.yaml", serde_yaml::to_string(&r.manifest)?),
                ];
                write_artifacts(&output, &artifacts)?;
                println!("wrote {}", output.display());
            }
            CliGeneratorKind::Neural => {
                run_neural_generate(
                    &study,
                    &generator_config,
                    &output,
                    training_data.as_deref(),
                    bridge_script.as_deref(),
                )?;
                println!("wrote {}", output.display());
            }
        },
        Cmd::Split {
            study,
            fixture,
            config,
            output,
            evidence_registry,
        } => {
            let study: Study = load(&study)?;
            validate_evidence_links(&study, None)?;
            let registry: Option<EvidenceRegistry> =
                evidence_registry.as_ref().map(|p| load(p)).transpose()?;
            if let Some(registry) = &registry {
                validate_registry_links(registry, &study, None)?;
            }
            let evidence = evidence_provenance(registry.as_ref(), &[&study.evidence])?;
            let mut result =
                split_fixture(&study, &load_fixture(&fixture, &study)?, &load(&config)?)?;
            result.manifest.evidence = evidence;
            result.manifest.software = Some(software_identity()?);
            write_artifacts(
                &output,
                &[
                    (
                        "development.yaml",
                        serde_yaml::to_string(&result.development)?,
                    ),
                    ("holdout.yaml", serde_yaml::to_string(&result.holdout)?),
                    ("manifest.yaml", serde_yaml::to_string(&result.manifest)?),
                ],
            )?;
            println!("wrote {}", output.display());
        }
        Cmd::Fit {
            study,
            development,
            config,
            output,
            evidence_registry,
            split_manifest,
        } => {
            let study: Study = load(&study)?;
            validate_evidence_links(&study, None)?;
            let registry: Option<EvidenceRegistry> =
                evidence_registry.as_ref().map(|p| load(p)).transpose()?;
            if let Some(registry) = &registry {
                validate_registry_links(registry, &study, None)?;
            }
            let evidence = evidence_provenance(registry.as_ref(), &[&study.evidence])?;
            let development = load_fixture(&development, &study)?;
            if let Some(path) = split_manifest {
                let manifest: SplitManifest = load(&path)?;
                let study_fingerprint = yaml_fingerprint(&study)?;
                if manifest.evidence != evidence
                    || manifest
                        .study_fingerprint
                        .as_ref()
                        .is_some_and(|fp| fp != &study_fingerprint)
                    || manifest.development_fingerprint.as_ref()
                        != Some(&fixture_fingerprint(&development)?)
                {
                    return Err(
                        "development fixture or evidence does not match split manifest".into(),
                    );
                }
            }
            let mut result = fit(&study, &development, &load(&config)?)?;
            result.generator.registry_fingerprint =
                evidence.as_ref().map(|e| e.registry_fingerprint.clone());
            result.manifest.evidence = evidence;
            result.manifest.software = Some(software_identity()?);
            write_artifacts(
                &output,
                &[
                    ("generator.yaml", serde_yaml::to_string(&result.generator)?),
                    ("manifest.yaml", serde_yaml::to_string(&result.manifest)?),
                ],
            )?;
            println!("wrote {}", output.display());
        }
        Cmd::Validate { study, fixture } => {
            let study: Study = load(&study)?;
            validate(&study, &load_fixture(&fixture, &study)?)?;
            println!("valid")
        }
        Cmd::ValidateContract {
            contract,
            manifest,
            comparison,
        } => {
            let contract: janus::coherence::CoherenceContract = load(&contract)?;
            contract.validate()?;
            if let Some(path) = manifest {
                let manifest: janus::coherence::ProtocolManifest = load(&path)?;
                manifest.validate()?;
                if manifest.contract_id != contract.contract_id {
                    return Err("protocol manifest contract_id does not match contract".into());
                }
            }
            if let Some(path) = comparison {
                let comparison: janus::coherence::CandidateComparisonManifest = load(&path)?;
                comparison.validate()?;
                if comparison.contract_id != contract.contract_id {
                    return Err("candidate comparison contract_id does not match contract".into());
                }
            }
            println!("valid: coherence contract and supplied protocol manifests");
        }
        Cmd::Run {
            study,
            fixture,
            output,
        } => {
            if output.exists() {
                return Err("output directory already exists".into());
            }
            let study: Study = load(&study)?;
            let mut r = run(&study, &load_fixture(&fixture, &study)?)?;
            r.manifest.software = Some(software_identity()?);
            let artifacts = [
                ("cohort.yaml", serde_yaml::to_string(&r.cohort)?),
                ("exclusions.yaml", serde_yaml::to_string(&r.exclusions)?),
                ("summary.yaml", serde_yaml::to_string(&r.summary)?),
                ("integrity.yaml", serde_yaml::to_string(&r.integrity)?),
                ("diagnostics.yaml", serde_yaml::to_string(&r.diagnostics)?),
                ("manifest.yaml", serde_yaml::to_string(&r.manifest)?),
            ];
            write_artifacts(&output, &artifacts)?;
            println!("wrote {}", output.display())
        }
        Cmd::ForensicEval {
            real,
            synthetic,
            seed,
            output,
        } => {
            run_forensic_eval(&real, &synthetic, seed, output.as_deref())?;
        }
        Cmd::AuditReproducibility {
            manifest,
            splits,
            strict,
        } => {
            let report = run_audit_reproducibility(&manifest, splits.as_deref(), strict)?;
            let json = serde_json::to_string_pretty(&report)?;
            println!("{json}");
            if strict
                && (!report.reproducible
                    || !report.warnings.is_empty()
                    || report.checks.iter().any(|c| !c.passed))
            {
                eprintln!(
                    "reproducibility audit failed in strict mode: {}",
                    report.warnings.join("; ")
                );
                std::process::exit(1);
            }
        }
    }
    Ok(())
}

fn load_json_or_yaml_value(path: &Path) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
        return Ok(val);
    }
    let val: serde_json::Value = serde_yaml::from_str(&raw)?;
    Ok(val)
}

fn run_audit_reproducibility(
    manifest_path: &Path,
    splits_path: Option<&Path>,
    strict: bool,
) -> Result<janus::coherence::ReproducibilityAuditReport, Box<dyn std::error::Error>> {
    let manifest_val = load_json_or_yaml_value(manifest_path)?;
    let splits_val = match splits_path {
        Some(path) => Some(load_json_or_yaml_value(path)?),
        None => None,
    };
    Ok(janus::coherence::audit_reproducibility(
        &manifest_val,
        splits_val.as_ref(),
        strict,
    )?)
}

fn schema_fingerprint(columns: &[String], nrows: usize) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for col in columns {
        for byte in col.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= 0u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    for byte in nrows.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("fnv1a64-schema:{hash:016x}")
}

fn utc_timestamp_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil_from_days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };

    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn run_neural_generate(
    study_path: &Path,
    config_path: &Path,
    output: &Path,
    training_data: Option<&Path>,
    bridge_script: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let study: Study = load(study_path)?;
    let config: janus::neural::NeuralGeneratorConfig = load(config_path)?;
    config.validate()?;

    let training_path = match training_data {
        Some(p) => p.to_path_buf(),
        None => match &config.training_data {
            Some(p) => PathBuf::from(p),
            None => {
                return Err(
                    "--training-data is required when using --generator neural-ctgan".into(),
                )
            }
        },
    };

    if output.symlink_metadata().is_ok() {
        return Err("output directory already exists".into());
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut staging_name = output
        .file_name()
        .ok_or("output must have a file name")?
        .to_os_string();
    staging_name.push(".janus-staging");
    let staging = parent.join(staging_name);
    fs::create_dir(&staging)?;

    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let bridge_manifest =
            janus::neural::run_neural_bridge(&training_path, &config, &staging, bridge_script)?;
        let manifest = janus::neural::NeuralGeneratorManifest {
            schema_version: "1".into(),
            generator_kind: janus::GeneratorKind::Neural,
            model_type: bridge_manifest.model_type,
            hyperparameters: bridge_manifest.hyperparameters,
            epochs: bridge_manifest.epochs,
            seed: bridge_manifest.seed,
            n_samples: bridge_manifest.n_samples,
            training_dataset_fingerprint: bridge_manifest.training_dataset_fingerprint,
            training_rows: bridge_manifest.training_rows,
            training_columns: bridge_manifest.training_columns,
            discrete_columns: bridge_manifest.discrete_columns,
            samples_fingerprint: bridge_manifest.samples_fingerprint,
            study_fingerprint: Some(yaml_fingerprint(&study)?),
            config_fingerprint: Some(yaml_fingerprint(&config)?),
            timestamp: bridge_manifest.timestamp,
            python_version: bridge_manifest.python_version,
            ctgan_version: bridge_manifest.ctgan_version,
            torch_version: bridge_manifest.torch_version,
            software_version: env!("CARGO_PKG_VERSION").into(),
            artifacts: vec![
                "study.yaml".into(),
                "config.json".into(),
                "samples.csv".into(),
                "model.pkl".into(),
                "neural_manifest.json".into(),
                "manifest.json".into(),
            ],
            reproducibility_limits: "Deterministic seeding depends on Python, PyTorch, and ctgan versions and hardware backend; identical seeds are verified only within the recorded environment and do not establish clinical, causal, or privacy validity.".into(),
        };
        fs::write(staging.join("study.yaml"), serde_yaml::to_string(&study)?)?;
        fs::write(staging.join("manifest.json"), manifest.to_json()?)?;
        fs::rename(&staging, output)?;
        Ok(())
    })();

    if result.is_err() {
        fs::remove_dir_all(&staging).ok();
    }
    result
}

fn run_forensic_eval(
    real_path: &Path,
    synthetic_path: &Path,
    seed: u64,
    output: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let real_table = janus::tabular::load_numeric_table(real_path)?;
    let synth_table = janus::tabular::load_numeric_table(synthetic_path)?;

    if real_table.columns != synth_table.columns {
        return Err(format!(
            "incompatible schemas: real numeric columns {:?} do not match synthetic numeric columns {:?}",
            real_table.columns, synth_table.columns
        )
        .into());
    }

    let nrows_real = real_table.data.nrows();
    let nrows_synth = synth_table.data.nrows();
    let mut distributional_tests = Vec::with_capacity(real_table.columns.len());
    for (col_idx, col_name) in real_table.columns.iter().enumerate() {
        let real_col: Vec<f64> = real_table.data.column(col_idx).iter().copied().collect();
        let synth_col: Vec<f64> = synth_table.data.column(col_idx).iter().copied().collect();
        distributional_tests.push(janus::forensic::kolmogorov_smirnov_test(
            col_name, &real_col, &synth_col,
        )?);
    }

    let correlation_distance =
        janus::forensic::correlation_distance(&real_table.data, &synth_table.data)?;
    let discriminator =
        janus::forensic::train_discriminator(&real_table.data, &synth_table.data, seed)?;

    let report = janus::forensic::ForensicReport {
        dataset_fingerprint_real: schema_fingerprint(&real_table.columns, nrows_real),
        dataset_fingerprint_synthetic: schema_fingerprint(&synth_table.columns, nrows_synth),
        seed,
        distributional_tests,
        correlation_distance,
        temporal_patterns: None,
        discriminator,
        timestamp: utc_timestamp_now(),
    };

    let json = report.to_json()?;
    if let Some(out_path) = output {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, json)?;
    } else {
        println!("{json}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_write_cleans_staging_and_allows_retry() {
        let dir = std::env::temp_dir().join(format!("janus-cli-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let output = dir.join("output");
        assert!(write_artifacts(&output, &[("missing/file", "x".into())]).is_err());
        assert!(!output.exists());
        assert!(!dir.join("output.janus-staging").exists());
        write_artifacts(&output, &[("ok", "x".into())]).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn staging_names_keep_output_extensions() {
        let dir =
            std::env::temp_dir().join(format!("janus-stage-extension-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir(dir.join("run.a.janus-staging")).unwrap();
        assert!(write_artifacts(&dir.join("run.a"), &[("ok", "a".into())]).is_err());
        write_artifacts(&dir.join("run.b"), &[("ok", "b".into())]).unwrap();
        assert_eq!(fs::read_to_string(dir.join("run.b/ok")).unwrap(), "b");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn forensic_eval_generates_aggregate_json_report() {
        let dir = std::env::temp_dir().join(format!("janus-forensic-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let real_path = dir.join("real.csv");
        let synth_path = dir.join("synth.csv");
        let out_path = dir.join("report.json");

        let real_csv = "age,score\n20,1.0\n30,2.0\n40,3.0\n50,4.0\n60,5.0\n70,6.0\n";
        let synth_csv = "age,score\n22,1.2\n32,2.1\n42,3.1\n52,4.2\n62,5.1\n72,6.2\n";
        fs::write(&real_path, real_csv).unwrap();
        fs::write(&synth_path, synth_csv).unwrap();

        run_forensic_eval(&real_path, &synth_path, 42, Some(&out_path)).unwrap();
        let json = fs::read_to_string(&out_path).unwrap();
        let report: janus::forensic::ForensicReport = serde_yaml::from_str(&json).unwrap();
        assert_eq!(report.seed, 42);
        assert_eq!(report.distributional_tests.len(), 2);
        assert_eq!(report.correlation_distance.n_variables, 2);
        assert!(report.timestamp.ends_with('Z'));
        assert!(report
            .dataset_fingerprint_real
            .starts_with("fnv1a64-schema:"));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn forensic_eval_rejects_incompatible_schemas_and_missing_files() {
        let dir = std::env::temp_dir().join(format!("janus-forensic-err-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let real_path = dir.join("real.csv");
        let synth_path = dir.join("synth.csv");
        let empty_path = dir.join("empty.csv");

        fs::write(&real_path, "age,score\n20,1.0\n30,2.0\n").unwrap();
        fs::write(&synth_path, "age,other\n22,1.2\n32,2.1\n").unwrap();
        fs::write(&empty_path, "age,score\n").unwrap();

        assert!(run_forensic_eval(&real_path, &synth_path, 42, None).is_err());
        assert!(run_forensic_eval(&dir.join("missing.csv"), &synth_path, 42, None).is_err());
        assert!(run_forensic_eval(&empty_path, &real_path, 42, None).is_err());

        fs::remove_dir_all(dir).unwrap();
    }
}
