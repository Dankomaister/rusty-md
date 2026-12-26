//! Command-line entry point. Backends are execution choices, never part of a script.
use rusty_md::{Backend, Protocol};
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "Usage: rusty-md --backend portable|avx512 [--workers N] [--check] INPUT

  --backend NAME  Required. Select portable CPU or AVX-512, with no fallback.
  --workers N     Fixed CPU team size including the caller (default 1).
  --check         Compile and evaluate the initial state without running the script.
  -h, --help      Show this help.
  -V, --version   Show the package version.

Data and output paths in INPUT are relative to its directory.";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut backend = None;
    let mut workers = None;
    let mut check = false;
    let mut path = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("-V" | "--version") => {
                println!("rusty-md {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            Some("--check") => check = true,
            Some("--backend") => {
                if backend.is_some() {
                    return Err("duplicate --backend".into());
                }
                let name = args.next().ok_or("--backend requires portable or avx512")?;
                backend = Some(match name.to_str() {
                    Some("portable") => Backend::Portable,
                    Some("avx512") => Backend::Avx512,
                    _ => {
                        return Err(format!(
                            "unsupported backend {name:?}, expected portable or avx512"
                        )
                        .into());
                    }
                });
            }
            Some("--workers") => {
                if workers.is_some() {
                    return Err("duplicate --workers".into());
                }
                workers = Some(
                    args.next()
                        .and_then(|n| n.to_str()?.parse::<usize>().ok())
                        .filter(|n| (1..=1024).contains(n))
                        .ok_or("--workers requires an integer in 1..=1024")?,
                );
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option {flag:?}").into());
            }
            _ if path.is_none() => path = Some(PathBuf::from(arg)),
            _ => return Err("expected exactly one input path".into()),
        }
    }
    let backend = backend.ok_or("missing --backend, choose portable or avx512")?;
    if !backend.is_available() {
        return Err("requested AVX-512 backend unavailable on this CPU or OS".into());
    }
    let path = path.ok_or("missing input file")?;
    let protocol = Protocol::read(&path)?;
    if check {
        protocol.check(backend, workers.unwrap_or(1))?;
        println!("{} checked on {backend:?}", path.display());
    } else {
        protocol.execute(backend, workers.unwrap_or(1), io::stdout().lock())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rusty-md: {e}");
            ExitCode::FAILURE
        }
    }
}
