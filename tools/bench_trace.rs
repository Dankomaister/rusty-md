//! Optional per-step diagnostic. One-step segments keep the simulation,
//! list state, output schedule and worker assignments intact. The timers
//! include their own overhead. Never use traces as throughput benchmarks.
use super::{Result, Simulation, black_box};
use rusty_md::{Statistics, WorkerProfile};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

pub(super) struct Trace {
    file: BufWriter<File>,
    steps: Vec<(Duration, Statistics, Duration)>,
    assignments: Vec<WorkerProfile>,
    width: usize,
}

impl Trace {
    pub fn from_env(steps: u64, width: usize) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("RMD_TRACE") else {
            return Ok(None);
        };
        let steps = usize::try_from(steps)?;
        let mut file = BufWriter::new(File::create_new(path)?);
        write!(
            file,
            "rep,step,rebuild,sampled,active,packet_width,wall,list,binning,rebasing,packing,search,assembly,balance,layout,refresh,compute,reduce,mean,longest,forward,moments,invariants,network,backward"
        )?;
        for i in 0..width {
            for field in [
                "delay",
                "elapsed",
                "first",
                "centers",
                "edges",
                "packets",
                "skipped_packets",
                "radial_lanes",
                "angular_packets",
                "joined_packets",
                "angular_lanes",
                "batches",
                "direct_centers",
                "grouped_centers",
                "radial_slots",
                "angular_slots",
                "forward",
                "moments",
                "invariants",
                "network",
                "backward",
            ] {
                write!(file, ",{field}{i}")?;
            }
        }
        writeln!(file, ",wrapping")?;
        Ok(Some(Self {
            file,
            steps: vec![Default::default(); steps],
            assignments: vec![
                WorkerProfile::default();
                steps.checked_mul(width).ok_or("trace too large")?
            ],
            width,
        }))
    }

    pub fn record(&mut self, sim: &mut Simulation) -> Result<()> {
        for (step, assignments) in self
            .steps
            .iter_mut()
            .zip(self.assignments.chunks_exact_mut(self.width))
        {
            let start = Instant::now();
            sim.run(1, |frame| {
                black_box(frame.sample);
            })?;
            *step = (start.elapsed(), sim.statistics(), sim.last_wrapping_time());
            let workers = sim.worker_profiles();
            assignments[..workers.len()].copy_from_slice(workers);
            assignments[workers.len()..].fill(WorkerProfile::default());
        }
        Ok(())
    }

    pub fn save(&mut self, rep: usize, mut before: Statistics) -> Result<()> {
        let file = &mut self.file;
        for (&(wall, stats, wrapping), assignments) in self
            .steps
            .iter()
            .zip(self.assignments.chunks_exact(self.width))
        {
            write!(
                file,
                "{rep},{},{},{},{},{},{}",
                stats.force_evaluations - 1,
                stats.neighbor_builds - before.neighbor_builds,
                stats.energy_evaluations - before.energy_evaluations,
                stats.active_workers,
                assignments
                    .iter()
                    .map(|w| w.packet_width)
                    .max()
                    .unwrap_or(0),
                wall.as_nanos()
            )?;
            let a = stats.profile;
            let b = before.profile;
            for d in [
                a.rebuild - b.rebuild,
                a.binning - b.binning,
                a.rebasing - b.rebasing,
                a.packing - b.packing,
                a.search - b.search,
                a.assembly - b.assembly,
                a.balance - b.balance,
                a.layout - b.layout,
                a.refresh - b.refresh,
                a.compute - b.compute,
                a.reduce - b.reduce,
                a.worker_mean - b.worker_mean,
                a.worker_longest - b.worker_longest,
                a.forward - b.forward,
                a.moments - b.moments,
                a.invariants - b.invariants,
                a.network - b.network,
                a.backward - b.backward,
            ] {
                write!(file, ",{}", d.as_nanos())?;
            }
            for w in assignments {
                write!(
                    file,
                    ",{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    w.delay.as_nanos(),
                    w.elapsed.as_nanos(),
                    w.first,
                    w.centers,
                    w.edges,
                    w.packets,
                    w.skipped_packets,
                    w.radial_lanes,
                    w.angular_packets,
                    w.joined_packets,
                    w.angular_lanes,
                    w.batches,
                    w.direct_centers,
                    w.grouped_centers,
                    w.radial_slots,
                    w.angular_slots
                )?;
                for d in [w.forward, w.moments, w.invariants, w.network, w.backward] {
                    write!(file, ",{}", d.as_nanos())?;
                }
            }
            // Existing columns keep their positions. Charge each list once.
            let ns = if stats.neighbor_builds != before.neighbor_builds {
                wrapping.as_nanos()
            } else {
                0
            };
            writeln!(file, ",{ns}")?;
            before = stats;
        }
        file.flush()?;
        Ok(())
    }
}
