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
    Run {
        study: PathBuf,
        fixture: PathBuf,
        output: PathBuf,
    },
    Generate {
        study: PathBuf,
        generator: PathBuf,
        output: PathBuf,
        #[arg(long)]
        evidence_registry: Option<PathBuf>,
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
            generator,
            output,
            evidence_registry,
        } => {
            let study: Study = load(&study)?;
            let config: GeneratorConfig = load(&generator)?;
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
}
