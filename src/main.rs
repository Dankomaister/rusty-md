//! Command-line entry point. Backends are execution choices, never part of a script.
use rusty_md::{Backend, CudaDevices, Protocol};
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "Usage: rusty-md --backend portable|avx512|cuda [--workers N | --device N[,N...]] [--check] INPUT

  --backend NAME  Required. Select the CPU or CUDA implementation explicitly.
  --workers N     Fixed CPU team size including the caller (default 1).
  --device IDS    CUDA ordinal or comma-separated list (default 0).
  --devices IDS   Equivalent to --device.
  --check         Compile and evaluate the initial state without running the script.
  -h, --help      Show this help.
  -V, --version   Show the package version.

Data and output paths in INPUT are relative to its directory.";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut backend = None;
    let mut workers = None;
    let mut devices = None;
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
                let name = args
                    .next()
                    .ok_or("--backend requires portable, avx512 or cuda")?;
                backend = Some(match name.to_str() {
                    Some("portable") => Backend::Portable,
                    Some("avx512") => Backend::Avx512,
                    Some("cuda") => Backend::cuda(&[0])?,
                    _ => {
                        return Err(format!(
                            "unsupported backend {name:?}, expected portable, avx512 or cuda"
                        )
                        .into());
                    }
                });
            }
            Some("--device" | "--devices") => {
                if devices.is_some() {
                    return Err("duplicate --device".into());
                }
                let ids = args
                    .next()
                    .ok_or("--device requires a CUDA ordinal or list")?;
                devices = Some(
                    ids.to_str()
                        .ok_or("invalid --device")?
                        .parse::<CudaDevices>()?,
                );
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
    let backend = backend.ok_or("missing --backend, choose portable, avx512 or cuda")?;
    let backend = match backend {
        Backend::Cuda(default) => {
            if workers.is_some() {
                return Err("--workers is a CPU option. Select CUDA devices with --device".into());
            }
            Backend::Cuda(devices.unwrap_or(default))
        }
        _ if devices.is_some() => return Err("--device requires --backend cuda".into()),
        _ => backend,
    };
    backend.require_available()?;
    let path = path.ok_or("missing input file")?;
    let protocol = Protocol::read(&path)?;
    if check {
        protocol.check(backend, workers.unwrap_or(1))?;
        println!("{} checked on {backend:?}", path.display());
    } else {
        protocol.run(backend, workers.unwrap_or(1), io::stdout().lock())?;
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
