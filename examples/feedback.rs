//! An ideal gas of four iron atoms. Illustrates backend-resident feedback,
//! a captured cohort, live geometry and explicit scalar and point requests.
//! Run at the repository root with --backend portable, avx512 or cuda.
mod support;
use rusty_md::{
    Analysis, Ensemble, Initialization, Measurement, Potential, Sampling, SimulationSpec, System,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let backend = support::backend(&mut args)?;
    if args.next().is_some() {
        return Err("unexpected positional argument".into());
    }
    let system = System::read_xyz("examples/iron.xyz")?;
    let cell = system.cell;
    let mut spec = SimulationSpec::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 2.,
        },
    );
    spec.ensemble = Ensemble::Svr {
        temperature: 300.,
        tau: 100.,
        seed: 713,
    };
    let mut md = spec.start_with(
        backend,
        1,
        Sampling::None,
        Initialization {
            thermal: Some((300., 4815)),
            repeats: None,
        },
    )?;
    let iron = md
        .group_expression("element Fe", &[], &[])?
        .capture(md.spatial()?)?;
    let mut msd = Measurement::for_group(Analysis::Msd, &md, iron.clone())?;
    let sphere = md.geometry_expression(
        "sphere center fe.com_x fe.com_y fe.com_z A radius (1.2 * fe.rg) A periodic",
        &[("fe", iron.clone())],
    )?;
    let near = md.group_expression("inside feed", &[], &[("feed", sphere.clone())])?;
    // The target reads both the moving region and the cluster's current size.
    md.set_temperature_expression("300 + fe.rg + near.count", &[("fe", iron), ("near", near)])?;
    md.advance(50)?;
    md.set_temperature_ramp(310., 25.)?;
    md.advance(50)?;
    let displacement = msd.sample(&md)?.values[0];
    let point = md.sample_region(&sphere, 47, 1, 1000)?;
    let inside = backend.wrap_positions(&[(cell, point)])?;
    println!(
        "{} steps, MSD {displacement:.6} A^2, sampled point {:?} A",
        md.step(),
        inside[0]
    );
    assert_eq!(md.try_statistics()?.force_evaluations, 101);
    Ok(())
}
