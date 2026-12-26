use rusty_md::Backend;

pub fn backend(args: &mut impl Iterator<Item = String>) -> Result<Backend, &'static str> {
    match (args.next().as_deref(), args.next().as_deref()) {
        (Some("--backend"), Some("portable")) => Ok(Backend::Portable),
        (Some("--backend"), Some("avx512")) => Ok(Backend::Avx512),
        _ => Err("choose --backend portable or --backend avx512"),
    }
}
