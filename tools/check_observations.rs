//! Replay tools/observation_stress.rmd independently from the CLI's unwrapped
//! XYZ records. The standalone checker uses only the Rust standard library.
//! See docs/VALIDATION.md for capture and replay commands. Each result here
//! uses that trajectory's own positions and velocities. This allows different
//! floating-point trajectories to be checked at the same tolerances.
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::Command;

const ORIGINAL: usize = 108;
const EDGE: f64 = 3. * 5.4;
const VOLUME: f64 = EDGE * EDGE * EDGE;
const KB: f64 = 1.380649e-23 / 1.602176634e-19;
const MASS: f64 = 1.66053906892e-27 * 1e10 / 1.602176634e-19;
const BINS: usize = 24;
// Capture the scheduled readings before the edits. Capture both sides of
// a bulk deletion even when it fires on the same step as an insertion.
const EXTRA: &str = "output xyz to init.xyz
output xyz to pre.xyz every 1 step
output print step atoms t temperature pressure kinetic potential max_force near.count marker.com_x marker.com_y marker.com_z marker.rg target_temperature particle_edits to live.dat every 1 step
output result isolated to isolated.dat every 5 steps
output result shear to shear.dat every 7 steps
output result g to g.dat every 3 steps
output result d to d.dat every 9 steps
output result dif to dif.dat every 9 steps
output result valid to valid.dat every 2 steps
";
const INSERTED: &str = "output xyz to inserted.xyz every 50 steps
output print step atoms newest near.count particle_edits kinetic potential pressure max_force to edits.dat every 50 steps
";
const DELETED: &str = "output xyz to deleted.xyz every 100 steps
output print step atoms newest near.count particle_edits kinetic potential pressure max_force to edits.dat every 100 steps
";

fn capture(exe: &Path, dir: &Path, steps: usize, selection: &[String]) {
    assert!(
        !selection.is_empty(),
        "pass the CLI's explicit backend arguments"
    );
    let exe = exe.canonicalize().unwrap();
    fs::create_dir(dir).expect("choose a new output directory");
    fs::copy("examples/argon-fcc.xyz", dir.join("argon-fcc.xyz")).unwrap();
    let plain = fs::read_to_string("tools/observation_stress.rmd")
        .unwrap()
        .replace("../examples/argon-fcc.xyz", "argon-fcc.xyz")
        .replace("run 25000 steps", &format!("run {} steps", steps / 2));
    let diag = plain
        .replace("modify insert Ne", &format!("{EXTRA}modify insert Ne"))
        .replace(
            "modify delete select",
            &format!("{INSERTED}modify delete select"),
        )
        .replace(
            "output print step atoms newest t isolated",
            &format!("{DELETED}output print step atoms newest t isolated"),
        );
    assert!(diag.contains(EXTRA) && diag.contains(INSERTED) && diag.contains(DELETED));
    assert_eq!(
        diag.replace(EXTRA, "")
            .replace(INSERTED, "")
            .replace(DELETED, ""),
        plain
    );
    let run = |name: &str, body: &str| {
        let path = format!("{name}.rmd");
        fs::write(dir.join(&path), body).unwrap();
        let out = Command::new(&exe)
            .current_dir(dir)
            .args(selection)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        fs::write(dir.join(format!("{name}.out")), &out.stdout).unwrap();
        out.stdout
    };
    assert!(
        run("plain", &plain) == run("diag", &diag),
        "additional observations changed the output"
    );
}

struct Rows {
    name: &'static str,
    input: BufReader<File>,
    text: String,
}

impl Rows {
    fn new(root: &Path, name: &'static str) -> Self {
        let file = File::open(root.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        Self {
            name,
            input: BufReader::new(file),
            text: String::new(),
        }
    }
    fn line(&mut self) -> &str {
        self.text.clear();
        assert!(
            self.input.read_line(&mut self.text).unwrap() > 0,
            "{} ended early",
            self.name
        );
        self.text.trim()
    }
    fn finish(mut self) {
        self.text.clear();
        assert_eq!(
            self.input.read_line(&mut self.text).unwrap(),
            0,
            "extra data in {}",
            self.name
        );
    }
    fn numbers<const N: usize>(&mut self) -> [f64; N] {
        let mut words = self.line().split_whitespace();
        let row = std::array::from_fn(|_| words.next().unwrap().parse().unwrap());
        assert!(words.next().is_none());
        row
    }
    // Output step and time, name, sample count, actual sample time, lag and population.
    fn result<const N: usize>(
        &mut self,
        name: &str,
        step: usize,
        period: usize,
        origin: usize,
        n: usize,
    ) -> [f64; N] {
        let mut words = self.line().split_whitespace();
        assert_eq!(words.next().unwrap().parse::<usize>().unwrap(), step);
        assert_eq!(real(&mut words), step as f64 / 2.);
        assert_eq!(words.next(), Some(name));
        assert_eq!(real(&mut words), (step / period) as f64);
        assert_eq!(real(&mut words), step as f64 / 2.);
        assert_eq!(real(&mut words), (step - origin) as f64 / 2.);
        assert_eq!(real(&mut words), n as f64);
        let row = std::array::from_fn(|_| real(&mut words));
        assert!(words.next().is_none());
        row
    }
    fn frame(&mut self, step: usize, insertions: usize, deletions: usize) -> Vec<Atom> {
        let n = ORIGINAL + insertions - 2 * deletions;
        assert_eq!(self.line().parse::<usize>().unwrap(), n);
        let header = self.line();
        let (cell, rest) = header
            .strip_prefix("Lattice=\"")
            .unwrap()
            .split_once('"')
            .unwrap();
        let values = cell
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values, [EDGE, 0., 0., 0., EDGE, 0., 0., 0., EDGE]);
        assert!(rest.ends_with(&format!(" Step={step} Time={}", step as f64 / 2.)));
        // Each bulk deletion retires exactly two Ne IDs. All original
        // IDs remain in their original order throughout the script.
        (0..n)
            .map(|i| {
                let mut fields = self.line().split_whitespace();
                let original = i < ORIGINAL;
                assert_eq!(fields.next(), Some(if original { "Ar" } else { "Ne" }));
                let x = std::array::from_fn(|_| real(&mut fields));
                let v = std::array::from_fn(|_| real(&mut fields));
                let mass = real(&mut fields);
                assert_eq!(mass, if original { 39.948 } else { 20.1797 });
                let id = fields.next().unwrap().parse::<i64>().unwrap();
                let expected = if original {
                    i + 1
                } else {
                    i + 1 + 2 * deletions
                };
                assert_eq!(id, expected as i64);
                assert!(fields.next().is_none());
                Atom { x, v, mass }
            })
            .collect()
    }
}

fn real(fields: &mut std::str::SplitWhitespace<'_>) -> f64 {
    let x = fields.next().unwrap().parse::<f64>().unwrap();
    assert!(x.is_finite());
    x
}

type Point = [f64; 3];
#[derive(PartialEq, Debug)]
struct Atom {
    x: Point,
    v: Point,
    mass: f64,
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn image(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| {
        let dx = a[k] - b[k];
        dx - EDGE * (dx / EDGE).round()
    })
}

struct Group {
    center: Point,
    rg: f64,
    count: usize,
    v2: f64,
}

fn group(rows: &[Atom]) -> Group {
    // The marker is the equal-mass pair with IDs 1 and 2. Unwrap at ID 1.
    let d = image(rows[1].x, rows[0].x);
    let center = std::array::from_fn(|k| rows[0].x[k] + 0.5 * d[k]);
    let rg = 0.5 * dot(d, d).sqrt();
    let mut g = Group {
        center,
        rg,
        count: 0,
        v2: 0.,
    };
    for atom in rows {
        let offset = image(atom.x, center);
        if dot(offset, offset) <= (2. + 0.1 * rg).powi(2) {
            g.count += 1;
            g.v2 += dot(atom.v, atom.v);
        }
    }
    g
}

#[derive(Default)]
struct State {
    potential: f64,
    kinetic: f64,
    trace: f64,
}

impl State {
    fn pressure(&self) -> f64 {
        (2. * self.kinetic + self.trace) / (3. * VOLUME)
    }
}

#[derive(Default)]
struct Frame {
    all: State,
    original: State,
    shear: Point,
    bins: [usize; BINS],
    peak: f64,
}

fn shear(flux: &mut Point, d: Point, scale: f64) {
    for (s, (a, b)) in flux.iter_mut().zip([(0, 1), (0, 2), (1, 2)]) {
        *s += scale * d[a] * d[b];
    }
}

fn reference(rows: &[Atom]) -> Frame {
    // Both cutoffs are below half the cubic cell edge. Visit every unordered
    // pair once. An original Ar pair contributes to the isolated system too.
    let mut frame = Frame::default();
    // At most two inserted rows coexist, immediately before deletion.
    let mut forces = [[0.; 3]; ORIGINAL + 2];
    for (i, atom) in rows.iter().enumerate() {
        let m = atom.mass * MASS;
        let kinetic = 0.5 * m * dot(atom.v, atom.v);
        frame.all.kinetic += kinetic;
        if i < ORIGINAL {
            frame.original.kinetic += kinetic;
            shear(&mut frame.shear, atom.v, m);
        }
        for (j, other) in rows[..i].iter().enumerate() {
            let d = image(atom.x, other.x);
            let r2 = dot(d, d);
            assert!(r2 > 0.);
            if r2 < 7. * 7. {
                let b = (r2.sqrt() * BINS as f64 / 7.) as usize;
                frame.bins[b] += 1;
            }
            if r2 >= 6.7 * 6.7 {
                continue;
            }
            let z = 2.2 * 2.2 / r2;
            let p = z * z * z;
            let u = 4. * 0.005 * (p * p - p);
            let c = 24. * 0.005 * (2. * p * p - p) / r2;
            for (k, dx) in d.into_iter().enumerate() {
                forces[i][k] += c * dx;
                forces[j][k] -= c * dx;
            }
            frame.all.potential += u;
            frame.all.trace += r2 * c;
            if i < ORIGINAL {
                frame.original.potential += u;
                frame.original.trace += r2 * c;
                shear(&mut frame.shear, d, c);
            }
        }
    }
    for f in forces {
        frame.peak = frame.peak.max(dot(f, f).sqrt());
    }
    frame
}

#[derive(Default)]
struct Errors {
    peak: f64,
    fraction: f64,
    count: usize,
}

#[derive(Default)]
struct Checks {
    step: usize,
    errors: BTreeMap<&'static str, Errors>,
}

impl Checks {
    fn check(&mut self, field: &'static str, got: f64, expected: f64) {
        let (atol, rtol) = match field {
            "peak force" => (2e-13, 2e-13),
            "potential" | "pressure" | "isolated" => (5e-13, 5e-13),
            "rdf" | "radius" | "target" => (1e-13, 1e-13),
            "viscosity" => (1e-20, 1e-12),
            _ => (1e-14, 1e-12),
        };
        let limit = atol + rtol * expected.abs();
        let delta = (got - expected).abs();
        assert!(
            expected.is_finite() && delta <= limit,
            "step {} {field}: got {got:e}, expected {expected:e}, limit {limit:e}",
            self.step
        );
        let rec = self.errors.entry(field).or_default();
        rec.peak = rec.peak.max(delta);
        rec.fraction = rec.fraction.max(delta / limit);
        rec.count += 1;
    }
}

#[derive(Default)]
struct History {
    first: Point,
    previous: Point,
    viscosity: f64,
    origin: usize,
    resets: usize,
    previous_step: usize,
    edited: bool,
    temperature: f64,
    msd: f64,
    diffusion: f64,
    isolated: f64,
    valid: bool,
    near: usize,
    rdf: [f64; BINS],
    samples: usize,
}

impl History {
    fn new(rows: &[Atom]) -> Self {
        let first = reference(rows).shear;
        Self {
            first,
            previous: first,
            near: group(rows).count,
            ..Self::default()
        }
    }

    fn target(&self, step: usize, steps: usize) -> f64 {
        // Compute before updating this step's results. The membership can
        // change at the end of the preceding step, after the last sample.
        let feedback = if step <= steps / 2 {
            f64::from(step > 1 && self.temperature < 63.)
        } else {
            f64::from(self.isolated > 0.) + self.rdf[12] / self.samples as f64
        };
        60. + feedback + 0.1 * self.near as f64
    }

    fn flux(&mut self, step: usize, current: Point) {
        // A population change invalidates even the Ar-only shear origin.
        if self.edited {
            self.first = current;
            self.origin = step;
            self.viscosity = 0.;
            self.resets += 1;
            self.edited = false;
        } else {
            let dt = (step - self.previous_step) as f64 / 2.;
            let area = dt * (dot(self.first, self.previous) + dot(self.first, current)) / 2.;
            self.viscosity += 1.602176634e-4 * area / (3. * VOLUME * KB * 60.);
        }
        self.previous_step = step;
        self.previous = current;
    }

    fn output(&self, file: &mut Rows, checks: &mut Checks) {
        let s = checks.step;
        let [step, n, last, t, u, shear, rdf, d, dif, valid] = file.numbers();
        assert_eq!(
            [step, n, last],
            [s as f64, ORIGINAL as f64, (ORIGINAL + s / 50) as f64]
        );
        checks.check("temperature", t, self.temperature);
        checks.check("isolated", u, self.isolated);
        checks.check("viscosity", shear, self.viscosity);
        checks.check("rdf", rdf, self.rdf[12] / self.samples as f64);
        checks.check("msd", d, self.msd);
        checks.check("diffusion", dif, self.diffusion);
        assert_eq!(valid, f64::from(self.valid));
    }
}

fn check_edit(checks: &mut Checks, records: &mut Rows, state: &[Atom], changes: usize) -> usize {
    let step = checks.step;
    let [s, n, id, count, edits, k, u, p, peak] = records.numbers();
    let near = group(state).count;
    assert_eq!(
        [s, n, id, count, edits],
        [step, state.len(), ORIGINAL + step / 50, near, changes].map(|x| x as f64)
    );
    let frame = reference(state);
    checks.check("kinetic", k, frame.all.kinetic);
    checks.check("potential", u, frame.all.potential);
    checks.check("pressure", p, frame.all.pressure());
    checks.check("peak force", peak, frame.peak);
    near
}

fn verify(root: &Path, steps: usize) {
    let open = |name| Rows::new(root, name);
    let mut init = open("init.xyz");
    let mut pre = open("pre.xyz");
    let mut inserted = open("inserted.xyz");
    let mut deleted = open("deleted.xyz");
    let mut live = open("live.dat");
    let mut edits = open("edits.dat");
    let mut out = open("plain.out");
    let mut iso = open("isolated.dat");
    let mut shear = open("shear.dat");
    let mut rdf = open("g.dat");
    let mut msd = open("d.dat");
    let mut dif = open("dif.dat");
    let mut valid = open("valid.dat");
    let start = init.frame(0, 0, 0);
    let mut h = History::new(&start);
    let mut checks = Checks::default();
    let mut changes = 0;

    for step in 1..=steps {
        checks.step = step;
        let rows = pre.frame(step, (step - 1) / 50, (step - 1) / 100);
        let n = rows.len();
        let f = reference(&rows);
        let g = group(&rows);
        let [
            clock,
            pop,
            t,
            temp,
            p,
            k,
            u,
            peak,
            near,
            x,
            y,
            z,
            rg,
            target,
            count,
        ] = live.numbers();
        assert_eq!(
            [clock, pop, near, count],
            [step as f64, n as f64, g.count as f64, changes as f64]
        );
        checks.check("target", target, h.target(step, steps));
        h.temperature = 2. * f.all.kinetic / (3. * n as f64 * KB);
        h.near = g.count;
        checks.check("scheduled temperature", t, h.temperature);
        checks.check("temperature", temp, h.temperature);
        checks.check("kinetic", k, f.all.kinetic);
        checks.check("potential", u, f.all.potential);
        checks.check("pressure", p, f.all.pressure());
        checks.check("peak force", peak, f.peak);
        for (c, m) in [x, y, z].into_iter().zip(g.center) {
            checks.check("center", c, m);
        }
        checks.check("gyration", rg, g.rg);

        if step % 5 == 0 {
            let [value] = iso.result("isolated", step, 5, step, ORIGINAL);
            h.isolated = f.original.potential + f.original.kinetic + f.original.pressure();
            checks.check("isolated", value, h.isolated);
        }
        if step % 7 == 0 {
            h.flux(step, f.shear);
            let [value] = shear.result("shear", step, 7, h.origin, ORIGINAL);
            checks.check("viscosity", value, h.viscosity);
        }
        if step % 3 == 0 {
            // Average separately normalized frames with a changing N.
            h.samples += 1;
            let dr = 7. / BINS as f64;
            let pairs = (n * (n - 1) / 2) as f64;
            for (j, population) in f.bins.iter().enumerate() {
                let [bin, radius, value] = rdf.result("g", step, 3, 0, n);
                assert_eq!(bin, j as f64);
                checks.check("radius", radius, (j as f64 + 0.5) * dr);
                let shell = 4. * PI / 3. * dr.powi(3) * (3 * j * j + 3 * j + 1) as f64;
                h.rdf[j] += VOLUME * (*population as f64) / (pairs * shell);
                checks.check("rdf", value, h.rdf[j] / h.samples as f64);
            }
        }
        if step % 9 == 0 {
            // The origin cohort survives every edit. Use unwrapped positions.
            let sum = rows
                .iter()
                .zip(&start)
                .map(|(r, s)| {
                    let d = std::array::from_fn(|i| r.x[i] - s.x[i]);
                    dot(d, d)
                })
                .sum::<f64>();
            h.msd = sum / ORIGINAL as f64;
            h.diffusion = h.msd / (3. * step as f64);
            let [d] = msd.result("d", step, 9, 0, ORIGINAL);
            let [a] = dif.result("dif", step, 9, 0, ORIGINAL);
            checks.check("msd", d, h.msd);
            checks.check("diffusion", a, h.diffusion);
        }
        if step % 2 == 0 {
            let [value] = valid.result("valid", step, 2, step, h.near);
            h.valid = h.near == 0 || g.v2 > 0.;
            assert_eq!(value, f64::from(h.valid));
        }

        if step % 50 == 0 {
            let next = inserted.frame(step, step / 50, (step - 1) / 100);
            assert_eq!(rows, &next[..n]);
            for r in &rows {
                let d = image(next[n].x, r.x);
                assert!(dot(d, d) >= 2.3 * 2.3);
            }
            changes += 1;
            h.edited = true;
            h.near = check_edit(&mut checks, &mut edits, &next, changes);
        }
        if step % 100 == 0 {
            let next = deleted.frame(step, step / 50, step / 100);
            assert_eq!(next, &rows[..ORIGINAL]);
            changes += 1;
            h.near = check_edit(&mut checks, &mut edits, &next, changes);
        }
        if step % 1000 == 0 {
            h.output(&mut out, &mut checks);
        }
    }
    assert_eq!(h.resets, steps / 50 - 1);
    assert_eq!(changes, 3 * steps / 100);
    assert_eq!(
        out.numbers(),
        [
            steps,
            ORIGINAL,
            ORIGINAL + steps / 50,
            steps,
            steps / 5,
            steps / 7,
            steps / 3,
            steps / 9,
            steps / 9,
            steps / 2
        ]
        .map(|a| a as f64)
    );
    for f in [
        init, pre, inserted, deleted, live, edits, out, iso, shear, rdf, msd, dif, valid,
    ] {
        f.finish();
    }
    assert_eq!(checks.errors.len(), 15);
    println!("quantity,count,max_abs,max_fraction");
    for (field, e) in checks.errors {
        println!("{field},{},{:e},{:e}", e.count, e.peak, e.fraction);
    }
    eprintln!(
        "{steps} steps, {changes} edits, {} viscosity resets",
        h.resets
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "expected BINARY|--replay DIRECTORY STEPS [--backend NAME ...]"
    );
    let root = Path::new(&args[1]);
    let steps = args[2].parse::<usize>().unwrap();
    assert!(matches!(steps, 1000 | 50000), "choose 1000 or 50000 steps");
    if args[0] == "--replay" {
        assert_eq!(args.len(), 3);
        assert!(
            fs::read(root.join("plain.out")).unwrap() == fs::read(root.join("diag.out")).unwrap(),
            "mismatched output"
        );
    } else {
        capture(Path::new(&args[0]), root, steps, &args[3..]);
    }
    verify(root, steps);
}
