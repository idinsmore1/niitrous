//! The `niitrous` CLI. Exposed as a library so the Python package can invoke the
//! same entry point (`niitrous._core.cli_main`) without maintaining a second
//! implementation.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
use niitrous_core::config::{self, Settings};
use niitrous_core::{Error, Result};
use serde_json::{Map, Value};

#[derive(Parser)]
#[command(
    name = "niitrous",
    version,
    about = "Fast DICOM-to-NIfTI converter and neuroimaging file inspector"
)]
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
    /// Inspect NIfTI, Analyze, and MGH image headers without loading voxel data
    Info {
        /// Image files
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Include all raw header fields
        #[arg(long)]
        header: bool,
        /// Print output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Resample an image to new voxel sizes, keeping its axes and origin
    Resample {
        /// Image to read
        input: PathBuf,
        /// Image to write; the file name chooses format and compression
        output: PathBuf,
        /// New voxel size in mm: one value, or one per axis as X,Y,Z
        // One argument, so it can stand before or after the paths.
        #[arg(long, required = true, value_delimiter = ',', value_name = "MM")]
        spacing: Vec<f64>,
        /// nearest, linear, or cubic (B-spline)
        #[arg(long, default_value = "linear", value_name = "MODE")]
        interpolation: niitrous_io::Interpolation,
        /// Treat values as labels: never blend them (segmentations)
        #[arg(long)]
        label: bool,
        /// Number of worker threads (0 = one per CPU core)
        #[arg(short = 'j', long, value_name = "N")]
        threads: Option<usize>,
    },
    /// Show or create the settings file
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Print the path to the settings file
    Path,
    /// Print the active settings as JSON
    Show,
    /// Create a settings file with default values
    Init {
        /// Overwrite an existing file
        #[arg(long)]
        force: bool,
    },
}

/// Per-run overrides for settings loaded from disk.
#[derive(Args)]
struct SettingOptions {
    /// Output voxel orientation: RAS (default), LAS, or native
    #[arg(long, value_name = "CODE")]
    orientation: Option<String>,
    /// Disable all input validation checks
    #[arg(long)]
    lenient: bool,
    /// Do not write JSON sidecars
    #[arg(long)]
    no_sidecar: bool,
    /// Write a header-only reference DICOM (.dcm) alongside each NIfTI
    #[arg(long)]
    reference_dicom: bool,
    /// Number of worker threads (0 = one per CPU core)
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
        if self.reference_dicom {
            map.insert("reference_dicom".into(), Value::Bool(true));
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

    /// Loads the settings file and applies these CLI overrides.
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

/// Runs the CLI like [`run`], returning a numeric exit code: 0 on success, 1 on error,
/// or 2 on invalid arguments.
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
    if let Command::Resample { spacing, .. } = &cli.command
        && !matches!(spacing.len(), 1 | 3)
    {
        let _ = Cli::command()
            .error(
                clap::error::ErrorKind::WrongNumberOfValues,
                "--spacing takes one value, or three as X,Y,Z",
            )
            .print();
        return 2;
    }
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
                    message: format!("{failed} of {} series failed to convert", outcomes.len()),
                });
            }
            Ok(())
        }
        Command::Info {
            files,
            header,
            json,
        } => {
            let described: Vec<Value> = files
                .iter()
                .map(|path| describe(path, header))
                .collect::<Result<_>>()?;
            if json {
                let out = match described.as_slice() {
                    [one] => one.clone(),
                    _ => Value::Array(described),
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out).expect("a description serializes")
                );
            } else {
                for (index, description) in described.iter().enumerate() {
                    if index > 0 {
                        println!();
                    }
                    print!("{}", description_text(description));
                }
            }
            Ok(())
        }
        Command::Resample {
            input,
            output,
            spacing,
            interpolation,
            label,
            threads,
        } => {
            let spacing = match spacing[..] {
                [one] => [one; 3],
                [x, y, z] => [x, y, z],
                _ => unreachable!("run_status refuses other counts"),
            };
            // Compression and threads as the settings file has them, like `convert`.
            let mut options = load()?.write_options();
            options.threads = threads.unwrap_or(options.threads);
            niitrous_io::pool::install(options.threads, || {
                let image = niitrous_io::load(&input)?;
                // In the type the file stores, not the float64 its scaling reads as.
                image.resample(spacing, interpolation, label)?.save_as(
                    &output,
                    &options,
                    image.dtype(),
                )
            })??;
            println!("{}", output.display());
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
                        "{} already exists. Pass --force to overwrite it.",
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

/// Builds the `niitrous info` summary for a single file by reading only its header.
fn describe(path: &std::path::Path, with_header: bool) -> Result<Value> {
    let image = niitrous_io::load(path)?;
    let header = &image.header;
    let proxy = image
        .proxy()
        .expect("newly loaded image should be backed by a file proxy");
    let codec = match proxy.source().codec() {
        niitrous_io::compress::Codec::None => "none".to_owned(),
        // Indexed gzip files support random access and parallel decompression.
        other if proxy.source().is_seekable() => {
            format!("{} (indexed)", format!("{other:?}").to_lowercase())
        }
        other => format!("{other:?}").to_lowercase(),
    };
    let mut out = Map::new();
    let mut put = |key: &str, value: Value| {
        out.insert(key.to_owned(), value);
    };
    put("path", Value::from(path.display().to_string()));
    put("format", Value::from(header.format()));
    put("shape", Value::from(image.shape().to_vec()));
    put("dtype", Value::from(image.dtype().name()));
    put("zooms", Value::from(header.zooms()));
    put(
        "axcodes",
        image.axcodes().map(Value::from).unwrap_or(Value::Null),
    );
    put(
        "affine",
        Value::from(
            image
                .affine
                .iter()
                .map(|row| row.to_vec())
                .collect::<Vec<_>>(),
        ),
    );
    put(
        "scaling",
        match proxy.is_scaled() {
            true => Value::from(vec![proxy.slope(), proxy.inter()]),
            false => Value::Null,
        },
    );
    put("byte_order", Value::from(header.endian().symbol()));
    put("compression", Value::from(codec));
    put("data_offset", Value::from(proxy.offset()));
    if let Some(nifti) = header.as_nifti() {
        let (space, time) = nifti.units();
        put("units", Value::from(vec![space, time]));
        put("qform_code", Value::from(nifti.qform_code));
        put("sform_code", Value::from(nifti.sform_code));
        put(
            "extensions",
            Value::from(
                image
                    .extensions
                    .iter()
                    .map(|e| Value::from(vec![i64::from(e.code), e.content.len() as i64]))
                    .collect::<Vec<_>>(),
            ),
        );
    }
    if let Some(niitrous_io::header::Value::Text(text)) = header.get("descrip") {
        put("description", Value::from(text));
    }
    if with_header {
        use niitrous_io::header::Value as Field;
        let fields: Map<String, Value> = header
            .fields()
            .into_iter()
            .filter_map(|name| {
                let value = match header.get(name)? {
                    Field::Int(x) => Value::from(x),
                    Field::Float(x) => Value::from(x),
                    Field::Text(x) => Value::from(x),
                    Field::Ints(x) => Value::from(x),
                    Field::Floats(x) => Value::from(x),
                };
                Some((name.to_owned(), value))
            })
            .collect();
        put("header", Value::Object(fields));
    }
    Ok(Value::Object(out))
}

/// Formats a JSON value for human-readable display, trimming trailing zeros and
/// floating-point noise.
fn tidy(value: &Value) -> String {
    match value {
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or_default();
            let text = format!("{x:.6}");
            let text = text.trim_end_matches('0').trim_end_matches('.');
            if text.is_empty() || text == "-0" {
                "0".to_owned()
            } else {
                text.to_owned()
            }
        }
        Value::String(text) => text.clone(),
        Value::Array(items) => items.iter().map(tidy).collect::<Vec<_>>().join(", "),
        Value::Null => "none".to_owned(),
        other => other.to_string(),
    }
}

fn description_text(description: &Value) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let Value::Object(fields) = description else {
        return out;
    };
    for (key, value) in fields {
        match (key.as_str(), value) {
            ("path", Value::String(path)) => {
                let _ = writeln!(out, "{path}");
            }
            ("affine", Value::Array(rows)) => {
                let _ = writeln!(out, "  affine");
                for row in rows {
                    let cells: Vec<String> = row
                        .as_array()
                        .map(|cells| cells.iter().map(|c| format!("{:>12}", tidy(c))).collect())
                        .unwrap_or_default();
                    let _ = writeln!(out, "    {}", cells.join(" "));
                }
            }
            ("axcodes", Value::String(codes)) => {
                let _ = writeln!(out, "  {:<12} {codes}", "orientation");
            }
            ("shape", Value::Array(sizes)) => {
                let sizes: Vec<String> = sizes.iter().map(tidy).collect();
                let _ = writeln!(out, "  {:<12} {}", "shape", sizes.join(" x "));
            }
            ("extensions", Value::Array(items)) => {
                let text: Vec<String> = items
                    .iter()
                    .filter_map(Value::as_array)
                    .map(|e| format!("code {} ({} bytes)", tidy(&e[0]), tidy(&e[1])))
                    .collect();
                if !text.is_empty() {
                    let _ = writeln!(out, "  {:<12} {}", "extensions", text.join(", "));
                }
            }
            ("header", Value::Object(header)) => {
                let _ = writeln!(out, "  header");
                for (name, value) in header {
                    let _ = writeln!(out, "    {name:<16} {}", tidy(value));
                }
            }
            ("scaling", Value::Array(scaling)) => {
                let _ = writeln!(
                    out,
                    "  {:<12} value * {} + {}",
                    "scaling",
                    tidy(&scaling[0]),
                    tidy(&scaling[1])
                );
            }
            ("byte_order", Value::String(symbol)) => {
                let order = if symbol == "<" {
                    "little-endian"
                } else {
                    "big-endian"
                };
                let _ = writeln!(out, "  {:<12} {order}", "byte order");
            }
            (key, value) => {
                let _ = writeln!(out, "  {:<12} {}", key.replace('_', " "), tidy(value));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_describes_an_image_from_its_header() {
        use niitrous_io::{Image, VoxelData, WriteOptions};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.nii.gz");
        let affine = [
            [-2.0, 0.0, 0.0, 90.0],
            [0.0, 2.0, 0.0, -126.0],
            [0.0, 0.0, 2.5, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Image::new(VoxelData::I16(vec![0; 24]), &[2, 3, 4], affine)
            .unwrap()
            .save(&path, &WriteOptions::default())
            .unwrap();
        let description = describe(&path, true).unwrap();
        assert_eq!(description["format"], "nifti1");
        assert_eq!(description["shape"], json!([2, 3, 4]));
        assert_eq!(description["dtype"], "int16");
        assert_eq!(description["axcodes"], "LAS");
        assert_eq!(description["zooms"], json!([2.0, 2.0, 2.5]));
        assert_eq!(description["compression"], "gzip (indexed)");
        assert_eq!(description["scaling"], Value::Null);
        assert_eq!(description["header"]["sizeof_hdr"], 348);
        let text = description_text(&description);
        assert!(text.contains("shape        2 x 3 x 4"), "{text}");
        assert!(
            text.contains("orientation  LAS") && text.contains("sizeof_hdr"),
            "{text}"
        );
        assert!(text.contains("zooms        2, 2, 2.5"), "{text}");
        assert!(describe(&dir.path().join("missing.nii"), false).is_err());
    }
    use serde_json::json;

    #[test]
    fn resample_writes_the_new_grid() {
        use niitrous_io::{Image, VoxelData, WriteOptions};
        let dir = tempfile::tempdir().unwrap();
        let (input, output) = (dir.path().join("in.nii"), dir.path().join("out.nii.gz"));
        let mut affine = niitrous_io::affine::IDENTITY;
        affine[2][2] = 3.0;
        Image::new(VoxelData::U8(vec![4; 24]), &[2, 3, 4], affine)
            .unwrap()
            .save(&input, &WriteOptions::default())
            .unwrap();
        let args = ["niitrous", "resample", "--spacing", "1,1,1.5", "--label"];
        let args = args
            .iter()
            .map(OsString::from)
            .chain([input.into(), output.clone().into()]);
        assert_eq!(run_status(args), 0);
        let description = describe(&output, false).unwrap();
        assert_eq!(description["shape"], json!([2, 3, 8]));
        assert_eq!(description["zooms"], json!([1.0, 1.0, 1.5]));
        assert_eq!(description["dtype"], "uint8");

        // A scaled int16 file stays int16, and two or four spacings are a usage error.
        let scaled = dir.path().join("scaled.nii");
        // Halves do not fit int16 as they are, so they are stored with a scaling.
        let halves = (0..24).map(|i| f64::from(i) / 2.0 - 1024.0).collect();
        Image::new(VoxelData::F64(halves), &[2, 3, 4], affine)
            .unwrap()
            .save_as(&scaled, &WriteOptions::default(), niitrous_io::DType::I16)
            .unwrap();
        assert_eq!(
            niitrous_io::load(&scaled)
                .unwrap()
                .read()
                .unwrap()
                .dtype()
                .name(),
            "float64"
        );
        let run = |spacing: &str| {
            // Once with the option before the paths, once after: both must work.
            let paths: [OsString; 2] = [scaled.clone().into(), output.clone().into()];
            let options = ["--interpolation", "cubic", "--spacing", spacing].map(OsString::from);
            let command = ["niitrous", "resample"].map(OsString::from);
            let before = command.iter().chain(&options).chain(&paths).cloned();
            let after = command.iter().chain(&paths).chain(&options).cloned();
            (run_status(before), run_status(after))
        };
        assert_eq!(run("1.5"), (0, 0));
        let description = describe(&output, false).unwrap();
        assert_eq!(description["dtype"], "int16");
        assert_eq!(description["shape"], json!([1, 2, 8]));
        let values = niitrous_io::load(&output).unwrap().read().unwrap();
        let VoxelData::F64(values) = values else {
            panic!("not scaled")
        };
        assert!(
            values.iter().all(|v| (-1024.1..=-1012.4).contains(v)),
            "{values:?}"
        );
        assert_eq!(run("1,2"), (2, 2));
        assert_eq!(run("1,1,1,1"), (2, 2));
    }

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
            "--reference-dicom",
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
                "orientation": "RAS", "strict": false, "sidecar": false,
                "reference_dicom": true, "threads": 4,
                "gzip_level": 1, "compression": "none", "sidecar_exclude": ["PatientName"],
            })
        );
        let settings = Settings::default().with_overrides(&overrides).unwrap();
        assert_eq!(settings.gzip_level, 1);
        assert!(!settings.strict);
        assert!(settings.reference_dicom);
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
