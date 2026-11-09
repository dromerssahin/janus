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
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}
#[derive(Subcommand)]
enum Cmd {
    Validate {
        study: PathBuf,
        fixture: PathBuf,
    },
    Run {
        study: PathBuf,
        fixture: PathBuf,
        output: PathBuf,
    },
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
        Cmd::Validate { study, fixture } => {
            validate(&load(&study)?, &load(&fixture)?)?;
            println!("valid")
        }
        Cmd::Run {
            study,
            fixture,
            output,
        } => {
            if output.exists() {
                return Err("output directory already exists".into());
            }
            let r = run(&load(&study)?, &load(&fixture)?)?;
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
