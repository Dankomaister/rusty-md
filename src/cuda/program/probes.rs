//! Validation-only kernels. Exercise the same device functions that
//! serve physical trajectories, even outside the range of public systems.
use super::*;
use cuda_device::{cuda_module, kernel};

#[cuda_module]
mod probes {
    use super::*;
    use crate::thermostat::Control;

    #[kernel]
    pub fn exact_probe(input: u64, output: u64, shifts: u64, n: usize) {
        use crate::exact;
        let i = force::index();
        if i >= n {
            return;
        }
        let x = Array::<[f64; 20]>::at(input).get(i);
        let point = |k: usize| [x[k], x[k + 1], x[k + 2]];
        let (a, b, m) = (point(0), point(3), point(6));
        let h = [point(9), point(12), point(15)];
        let (order, d) = exact::distance(a, b, m, &h, x[18], x[19]);
        let delta = exact::device_displacement(a, b, m, &h);
        let p = exact::device_displacement([0.; 3], b, m, &h);
        // Exercise the fast cutoff and direction code independently of the
        // exact fallback. A zero sign below denotes an inconclusive screen.
        let (mut cell, _) = geometry::screen_cell(h);
        for (j, axis) in h.iter().enumerate() {
            if axis[j].abs() <= 2. * (x[18] + x[19]) {
                cell.single = 0;
            }
        }
        cell.shifts = Array::at(shifts).offset(i * storage::TRANSLATIONS);
        geometry::prepare_translations(&cell);
        let mut y = [0.; 28];
        if let Some((inside, d)) = geometry::screen::<true>(&cell, a, b, m, x[18], x[19]) {
            y[15] = if inside { -1. } else { 1. };
            if inside {
                y[16..19].copy_from_slice(&d);
            }
        }
        if let Some((inside, d)) = geometry::screen::<false>(&cell, a, b, m, x[18], x[19]) {
            y[20] = if inside { -1. } else { 1. };
            if inside {
                y[21..24].copy_from_slice(&d);
            }
        }
        if let Some(inside) = geometry::screen_list(&cell, a, b, m, x[18], x[19]) {
            y[19] = if inside { -1. } else { 1. };
        }
        // The pair force screen tests the strict physical cutoff alone.
        // The independent sign includes the skin, so compare only when
        // the two distances coincide.
        if x[19] == 0.
            && let Some((inside, d, _)) = geometry::screen_force(&cell, a, b, m, x[18])
        {
            y[24] = if inside { -1. } else { 1. };
            if inside {
                y[25..28].copy_from_slice(&d);
            }
        }
        y[0] = order as i8 as f64;
        y[4] = u8::from(exact::exceeds(a, b, x[19])) as f64;
        y[5] = exact::sum(x[..18].iter().copied());
        for k in 0..3 {
            y[1 + k] = d[k];
            y[6 + k] = p[k];
            y[9 + k] = exact::face(b, &h, k, -(m[k] as i64)) as i8 as f64;
            y[12 + k] = delta[k];
        }
        Array::at(output).set(i, y);
    }

    #[kernel]
    pub fn reverse_momenta(address: u64, result: u64) {
        let v = storage::view(address);
        let i = force::index();
        if i < v.n {
            v.v.set(i, v.v.get(i).map(|x| -x));
        }
        if i == 0 {
            let mut chain = v.chain.get(0);
            let state = chain.reverse_chain();
            v.chain.set(0, chain);
            Array::at(result).set(0, state);
        }
    }
}

impl Resident {
    // Reverse all momenta in place. Preserve the cached force, list
    // references, thermostat coordinates and the rest of the integrator.
    pub(crate) fn reverse_momenta(&mut self) -> Result<[[f64; 4]; 2]> {
        let r = &self.ranks[0];
        let s = &r.stream;
        let output = allocation(s, 1)?;
        let probe = probes::load(s.context()).map_err(|e| Error(e.to_string()))?;
        // SAFETY: Each active row has one writer. The first thread owns
        // the chain and the single eight-component diagnostic record.
        unsafe {
            probe.reverse_momenta(s, grid(self.n, 128), r.addr(), output.cu_deviceptr())?;
        }
        self.host.advance();
        read(s, &output)
    }
}

pub(super) fn devices() -> CudaDevices {
    match crate::test_hardware::required_cuda() {
        Some(crate::Backend::Cuda(d)) => d,
        None => CudaDevices::new(&[0]).unwrap(),
        _ => unreachable!(),
    }
}

#[test]
fn setups_share_context_owners_but_not_live_streams() -> Result<()> {
    fn open() -> Result<Vec<Arc<CudaStream>>> {
        programs(devices())?
            .iter()
            .map(|code| Ok(code.context.new_stream()?))
            .collect()
    }

    let first = open()?;
    let second = std::thread::spawn(open).join().unwrap()?;
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(&second) {
        assert!(Arc::ptr_eq(a.context(), b.context()));
        assert_ne!(a.cu_stream(), b.cu_stream());
    }
    Ok(())
}

#[test]
fn rejected_storage_preserves_live_device_state() -> Result<()> {
    for code in programs(devices())? {
        let ctx = &code.context;
        let s = ctx.new_stream()?;
        let before = Buffer::from_host(&s, &[0x0123_4567_89ab_cdef_u64])?;
        // A representable size beyond physical memory exercises the
        // pre-allocation check without consuming the machine's free RAM.
        let error = allocation::<u8>(&s, isize::MAX as usize).err().unwrap();
        let message = error.to_string();
        assert!(
            message.contains(&format!("device {}", ctx.ordinal())),
            "{message}"
        );
        assert!(message.contains("available"), "{message}");
        let error = allocation::<u64>(&s, usize::MAX).err().unwrap();
        assert!(error.to_string().contains("size overflow"), "{error}");
        let after = allocation::<u32>(&s, 1)?;
        assert_eq!(read(&s, &before)?, 0x0123_4567_89ab_cdef);
        assert_eq!(read(&s, &after)?, 0);
    }
    Ok(())
}

#[test]
fn exact_arithmetic_oracle() -> Result<()> {
    use std::io::{BufReader, Read};
    type Trial = [f64; 32];
    let mut simple = [0.; 32];
    simple[..2].copy_from_slice(&[3., 4.]);
    simple[18] = 5.;
    simple[21..26].copy_from_slice(&[-3., -4., 0., 1., 7.]);
    let mut input: BufReader<Box<dyn Read>> =
        if let Some(path) = std::env::var_os("RMD_EXACT_INPUT") {
            BufReader::new(Box::new(std::fs::File::open(path)?))
        } else {
            let bytes = 1u64
                .to_le_bytes()
                .into_iter()
                .chain(simple.into_iter().flat_map(f64::to_le_bytes))
                .collect::<Vec<_>>();
            BufReader::new(Box::new(std::io::Cursor::new(bytes)))
        };
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    let count = usize::try_from(u64::from_le_bytes(header)).unwrap();
    assert!(count > 0);
    // Exercise every requested GPU with the same independent vectors.
    let programs = programs(devices())?;
    let streams = programs
        .iter()
        .map(|code| code.context.new_stream())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let modules = programs
        .iter()
        .map(|code| probes::load(&code.context).map_err(|e| Error(e.to_string())))
        .collect::<Result<Vec<_>>>()?;
    let mut translated = 0;
    let mut force_screens = 0;
    const BATCH: usize = 8192;
    for start in (0..count).step_by(BATCH) {
        let n = BATCH.min(count - start);
        let mut rows = Vec::<Trial>::with_capacity(n);
        let mut values = Vec::<[f64; 20]>::with_capacity(n);
        for _ in 0..n {
            let mut raw = [0_u8; size_of::<Trial>()];
            input.read_exact(&mut raw)?;
            let x: Trial = std::array::from_fn(|j| {
                f64::from_le_bytes(raw[j * 8..j * 8 + 8].try_into().unwrap())
            });
            values.push(x[..20].try_into().unwrap());
            rows.push(x);
        }
        for (stream, code) in streams.iter().zip(&modules) {
            let data = Buffer::from_host(stream, &values)?;
            let out = allocation::<[f64; 28]>(stream, n)?;
            let shifts = allocation::<storage::Translation>(stream, n * storage::TRANSLATIONS)?;
            // SAFETY: Each lane reads one checked input and owns one
            // output and its 27 shifts. Retain all through the download.
            unsafe {
                code.exact_probe(
                    stream,
                    grid(n, 64),
                    data.cu_deviceptr(),
                    out.cu_deviceptr(),
                    shifts.cu_deviceptr(),
                    n,
                )?;
            }
            for (i, y) in prefix(stream, &out, n)?.into_iter().enumerate() {
                let x = &rows[i];
                for sign in [y[15], y[19], y[20], y[24]] {
                    if sign != 0. {
                        assert_eq!(
                            sign, x[20],
                            "incorrect image classification for {:?}",
                            values[i]
                        );
                    }
                }
                translated += usize::from(y[15] < 0. && y[20] < 0. && x[6..9] != [0.; 3]);
                force_screens += usize::from(y[24] != 0.);
                for base in [15, 20, 24] {
                    if y[base] >= 0. {
                        continue;
                    }
                    for k in 0..3 {
                        // Either sign of an exact zero is equivalent.
                        let (actual, want) = (y[base + 1 + k], x[21 + k]);
                        assert!(
                            actual == want,
                            "incorrect screened displacement for {:?}, screen {base}, axis {k}: {actual:?} != {want:?}",
                            values[i]
                        );
                    }
                }
                let expected = x[20..].iter().chain(&x[21..24]);
                for (j, (a, &b)) in y.into_iter().zip(expected).enumerate() {
                    assert!(
                        a.to_bits() == b.to_bits(),
                        "device {} trial {} field {j}: {a:?} != {b:?}, {:?}",
                        stream.context().ordinal(),
                        start + i,
                        values[i]
                    );
                }
            }
        }
    }
    assert_eq!(input.read(&mut header)?, 0);
    eprintln!("{translated} translated displacements checked on the force path");
    eprintln!("{force_screens} conclusive pair force screens checked");
    eprintln!(
        "{count} exact arithmetic trials matched on each of {:?}",
        devices()
    );
    Ok(())
}

#[test]
fn image_search_tracks_the_live_species_after_deletion() -> Result<()> {
    use crate::{Atom, Backend, Edit, Nep4, Simulation};
    let fit: Nep4 = concat!(
        "nep4 2 Ar C\ncutoff 3 2 10 2 0 0\nn_max 0 0\n",
        "basis_size 0 0\nl_max 1 0 0\nANN 1 0\n",
        "1 1 0 1 1 1 0 1 0 1 1 1 1 1 1 1 1 1 1",
    )
    .parse()?;
    let search = |s: &Simulation| -> Result<_> {
        let g = s.gpu().unwrap();
        let c = prefix(&g.ranks[0].stream, &g.data.cell, 1)?[0];
        Ok((c.cutoff, c.single))
    };
    for tilt in [0., 1.] {
        let lattice = crate::Cell::new([[8., 0., 0.], [tilt, 8., 0.], [0., 0., 8.]])?;
        let system = System::new(lattice, ["Ar"; 2], vec![[0., 1., 1.], [2., 1., 1.]])?;
        let mut md = Simulation::new(
            system,
            fit.clone(),
            Settings {
                backend: Backend::Cuda(devices()),
                skin: 0.,
                ..Settings::default()
            },
        )?;
        let initial = search(&md)?;
        assert_eq!(initial, (3., usize::from(tilt == 0.)));
        let carbon = Atom::new("C", [4., 1., 1.])?;
        let id = md.insert(carbon.clone())?;
        assert_eq!(search(&md)?, (10., 0));
        assert_eq!(md.trial(Edit::Delete(id), |_| false)?, None);
        assert_eq!(search(&md)?, (10., 0));
        md.delete(id)?;
        assert_eq!(search(&md)?, initial);
        md.insert(carbon)?;
        md.insert(Atom::new("C", [6., 1., 1.])?)?;
        let group = md.group_expression("element C", &[], &[])?;
        assert_eq!(md.delete_group(&group)?, 2);
        assert_eq!(search(&md)?, initial);
        assert_eq!(md.try_statistics()?.buffered_entries, 2);
    }
    Ok(())
}

#[test]
fn unchanged_nhc_preserves_the_device_chain_and_subcycles() -> Result<()> {
    use crate::{Backend, KB, MASS_VELOCITY_TO_EV, Simulation};
    let mut system = System::new(
        crate::Cell::orthorhombic([48.; 3])?,
        ["Ar"; 500],
        (0..500)
            .map(|i| [i % 8, (i / 8) % 8, i / 64].map(|x| 6. * x as f64))
            .collect(),
    )?;
    let speed = (3. * KB * 1500. / (system.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
    system.velocities.fill([speed, 0., 0.]);
    let ensemble = Ensemble::NoseHoover {
        temperature: 300.,
        tau: 20.,
    };
    let start = || {
        Simulation::new(
            system.clone(),
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 2.,
            },
            Settings {
                ensemble,
                backend: Backend::Cuda(devices()),
                ..Settings::default()
            },
        )
    };
    let snapshot = |md: &Simulation| {
        let gpu = md.gpu().unwrap();
        let mut chain = [Chain::new(300., 20., 1., 1500, 0.)];
        gpu.data
            .chain
            .copy_to_host(&gpu.ranks[0].stream, &mut chain)
            .unwrap();
        chain[0].diagnostic()
    };
    let mut reference = start()?;
    let mut samples = Vec::new();
    reference.run_samples(12, |s| samples.push(s))?;
    // A flat ramp visits the single-lane first half-step, whereas a
    // constant prescription updates independent links in two lanes.
    let mut driven = start()?;
    driven.set_temperature_ramp(300., 24.)?;
    driven.run_samples(12, |s| assert_eq!(s, samples[s.step as usize - 1]))?;
    assert_eq!(snapshot(&driven), snapshot(&reference));
    assert_eq!(driven.system(), reference.system());
    for repeat in [false, true] {
        let mut md = start()?;
        md.advance(3)?;
        let before = snapshot(&md);
        assert_eq!(before.2, 3);
        if repeat {
            md.set_ensemble(ensemble)?;
        }
        let after = snapshot(&md);
        eprintln!("step 3 repeat={repeat} (eta, z, cycles, half_dt) {before:?} -> {after:?}");
        assert_eq!(after, before);
        md.run_samples(9, |s| assert_eq!(s, samples[s.step as usize - 1]))?;
        assert_eq!(md.system(), reference.system());
        assert_eq!(snapshot(&md), snapshot(&reference));
    }
    // A real retargeting keeps the link coordinates and friction rates
    // but chooses the integration resolution for the new target.
    let mut md = start()?;
    md.advance(3)?;
    let before = snapshot(&md);
    md.set_ensemble(Ensemble::NoseHoover {
        temperature: 600.,
        tau: 20.,
    })?;
    let after = snapshot(&md);
    assert_eq!((before.0, before.1), (after.0, after.1));
    assert_eq!(after.2, 2);
    md.set_ensemble(Ensemble::NoseHoover {
        temperature: 600.,
        tau: 40.,
    })?;
    let reset = snapshot(&md);
    assert_eq!((reset.0, reset.1), ([0.; 4], [0.; 4]));
    Ok(())
}
