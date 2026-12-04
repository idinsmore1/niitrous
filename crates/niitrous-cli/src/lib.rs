//! The `niitrous` command. A library so the Python package can ship the same command
//! (`niitrous._core.cli_main`) without a second implementation.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use niitrous_core::config::{self, Settings};
use niitrous_core::{Error, Result};
use serde_json::{Map, Value};

#[derive(Parser)]
#[command(name = "niitrous", version, about = "Fast DICOM to NIfTI conversion")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the DICOM series found in the input, without converting
    Scan {
        /// DICOM directories or files
        #[arg(required = true)]
        sources: Vec<PathBuf>,
        /// Print the series as JSON
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        options: SettingOptions,
    },
    /// Convert every series in the input to NIfTI
    Convert {
        /// DICOM directories or files
        #[arg(required = true)]
        sources: Vec<PathBuf>,
        /// Output directory, or a .nii / .nii.gz file when the input is one series
        #[arg(required = true)]
        out: PathBuf,
        #[command(flatten)]
        options: SettingOptions,
    },
    /// Show or create the settings file
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Print the path of the settings file
    Path,
    /// Print the settings in effect, as JSON
    Show,
    /// Write a settings file with the defaults
    Init {
        /// Overwrite an existing file
        #[arg(long)]
        force: bool,
    },
}

/// Per-run overrides of the settings file.
#[derive(Args)]
struct SettingOptions {
    /// Voxel orientation of the output: RAS (default), LAS or native
    #[arg(long, value_name = "CODE")]
    orientation: Option<String>,
    /// Turn off all input validation checks
    #[arg(long)]
    lenient: bool,
    /// Do not write JSON sidecars
    #[arg(long)]
    no_sidecar: bool,
    /// Worker threads (0 = one per core)
    #[arg(short = 'j', long, value_name = "N")]
    threads: Option<usize>,
    /// Override any setting, e.g. --set gzip_level=1 (repeatable)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
}

impl SettingOptions {
    fn overrides(&self) -> Result<Map<String, Value>> {
        let mut map = Map::new();
        if let Some(orientation) = &self.orientation {
            map.insert("orientation".into(), Value::String(orientation.clone()));
        }
        if self.lenient {
            map.insert("strict".into(), Value::Bool(false));
        }
        if self.no_sidecar {
            map.insert("sidecar".into(), Value::Bool(false));
        }
        if let Some(threads) = self.threads {
            map.insert("threads".into(), Value::from(threads));
        }
        for pair in &self.set {
            let (key, value) = pair
                .split_once('=')
                .ok_or_else(|| Error::Config(format!("--set expects KEY=VALUE, got `{pair}`")))?;
            map.insert(key.trim().to_owned(), parse_value(value));
        }
        Ok(map)
    }

    /// The settings file with these options applied on top.
    fn settings(&self) -> Result<Settings> {
        load()?.with_overrides(&self.overrides()?)
    }
}

/// `--set` values are JSON where they parse as JSON (`1`, `false`, `["a"]`) and plain
/// strings otherwise (`RAS`).
fn parse_value(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

fn load() -> Result<Settings> {
    let loaded = Settings::load()?;
    for key in &loaded.unknown_keys {
        eprintln!(
            "warning: {}: ignoring unknown setting `{key}`",
            loaded.path.display()
        );
    }
    Ok(loaded.settings)
}

/// Runs the command line. `args` includes the program name, like `std::env::args_os()`.
pub fn run<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    ExitCode::from(run_status(args))
}

/// Like [`run`], returning the exit status as a number: 0 on success, 1 on failure,
/// 2 on a usage error.
pub fn run_status<I, T>(args: I) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(e) => {
            // Covers --help and --version (status 0) as well as usage errors (status 2).
            let _ = e.print();
            return e.exit_code().clamp(0, 255) as u8;
        }
    };
    match execute(cli.command) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn execute(command: Command) -> Result<()> {
    match command {
        Command::Scan {
            sources,
            json,
            options,
        } => {
            let series = niitrous_core::scan(&sources, &options.settings()?)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&series).expect("series serialize")
                );
            } else {
                for s in &series {
                    println!(
                        "{:>5}  {:<40}  {:<8}  {} files",
                        s.number.map(|n| n.to_string()).unwrap_or_default(),
                        s.description_normalized,
                        s.vendor.as_str(),
                        s.files.len(),
                    );
                }
            }
            Ok(())
        }
        Command::Convert {
            sources,
            out,
            options,
        } => {
            let outcomes = niitrous_core::convert(&sources, &out, &options.settings()?)?;
            let mut failed = 0;
            for outcome in &outcomes {
                match &outcome.result {
                    Ok(outputs) => println!("{}", outputs.nifti.display()),
                    Err(e) => {
                        failed += 1;
                        eprintln!("failed: series {}: {e}", outcome.series.uid);
                    }
                }
            }
            if failed > 0 {
                return Err(Error::Unsupported {
                    code: "SERIES_FAILED",
                    message: format!("{failed} of {} series failed", outcomes.len()),
                });
            }
            Ok(())
        }
        Command::Config { action } => match action {
            ConfigAction::Path => {
                println!("{}", config::config_path()?.display());
                Ok(())
            }
            ConfigAction::Show => {
                print!("{}", load()?.to_json_pretty());
                Ok(())
            }
            ConfigAction::Init { force } => {
                let path = config::config_path()?;
                if path.exists() && !force {
                    return Err(Error::Config(format!(
                        "{} already exists; pass --force to overwrite it",
                        path.display()
                    )));
                }
                Settings::default().save_to(&path)?;
                println!("{}", path.display());
                Ok(())
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use serde_json::json;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn convert_takes_sources_then_out() {
        let cli = Cli::try_parse_from(["niitrous", "convert", "a", "b", "out"]).unwrap();
        let Command::Convert { sources, out, .. } = cli.command else {
            panic!("not convert")
        };
        assert_eq!(sources, [PathBuf::from("a"), PathBuf::from("b")]);
        assert_eq!(out, PathBuf::from("out"));
        assert!(Cli::try_parse_from(["niitrous", "convert", "only-one"]).is_err());
    }

    #[test]
    fn flags_and_set_become_overrides() {
        let cli = Cli::try_parse_from([
            "niitrous",
            "convert",
            "in",
            "out",
            "--orientation",
            "RAS",
            "--lenient",
            "--no-sidecar",
            "-j",
            "4",
            "--set",
            "gzip_level=1",
            "--set",
            "compression=none",
            "--set",
            r#"sidecar_exclude=["PatientName"]"#,
        ])
        .unwrap();
        let Command::Convert { options, .. } = cli.command else {
            panic!("not convert")
        };
        let overrides = options.overrides().unwrap();
        assert_eq!(
            Value::Object(overrides.clone()),
            json!({
                "orientation": "RAS", "strict": false, "sidecar": false, "threads": 4,
                "gzip_level": 1, "compression": "none", "sidecar_exclude": ["PatientName"],
            })
        );
        let settings = Settings::default().with_overrides(&overrides).unwrap();
        assert_eq!(settings.gzip_level, 1);
        assert!(!settings.strict);
    }

    #[test]
    fn bad_set_is_rejected() {
        let cli = Cli::try_parse_from(["niitrous", "scan", "in", "--set", "novalue"]).unwrap();
        let Command::Scan { options, .. } = cli.command else {
            panic!("not scan")
        };
        assert!(options.overrides().is_err());
    }
}
