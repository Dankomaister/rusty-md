use rusty_md::Backend;

pub fn backend(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
) -> Result<Backend, Box<dyn std::error::Error>> {
    let backend = match (args.next().as_deref(), args.next().as_deref()) {
        (Some("--backend"), Some("portable")) => Backend::Portable,
        (Some("--backend"), Some("avx512")) => Backend::Avx512,
        (Some("--backend"), Some("cuda")) => match args.peek().map(String::as_str) {
            Some("--device") => {
                args.next();
                let id = args.next().ok_or("missing device ordinal")?.parse()?;
                Backend::cuda(&[id])?
            }
            Some("--devices") => {
                args.next();
                Backend::Cuda(args.next().ok_or("missing device list")?.parse()?)
            }
            _ => Backend::cuda(&[0])?,
        },
        _ => return Err("choose --backend portable, avx512 or cuda [--devices IDS]".into()),
    };
    if args.peek().is_some_and(|s| s.starts_with("--")) {
        return Err("unexpected option after backend selection".into());
    }
    Ok(backend)
}
