//! An event's clock is relative to registration, independent of how run
//! statements are split. Multiply from the origin to avoid adding drift.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Deadline {
    pub step: u64,
    // Nominal ordering within one completed step, in trillionths of a step.
    offset: i64,
}

const EVENT_LIMIT: usize = 1_000_000;

#[derive(Clone, Copy)]
pub(super) enum Period {
    Steps(u64),
    Fraction { numerator: u64, denominator: u64 },
}

impl Period {
    pub(super) fn new(n: Number, unit: Option<f64>, dt: f64, every: bool) -> Result<Self> {
        if every && !positive(n.float()) {
            return invalid("every requires a positive interval");
        }
        let Some(scale) = unit else {
            let steps = n.integer("MD steps")?;
            if steps == u64::MAX {
                return invalid("step counter overflow");
            }
            return Ok(Self::Steps(steps));
        };
        let time = n.float() * scale;
        let ratio = time / dt;
        if ratio < 0. || !ratio.is_finite() || ratio >= u64::MAX as f64 {
            return invalid("physical time outside the representable step range");
        }
        if n.truth() && ratio == 0. {
            return invalid("physical time underflow");
        }
        let tolerance = 8. * f64::EPSILON * ratio;
        let nearest = ratio.round();
        if (ratio - nearest).abs() <= tolerance {
            return Ok(Self::Steps(nearest as u64));
        }
        if !every {
            return Ok(Self::Steps(ratio.ceil() as u64));
        }
        if ratio <= 1. / (EVENT_LIMIT + 1) as f64 {
            return invalid("more than one million events on one MD step");
        }

        // Recover simple rational periods once at registration. For example
        // 0.07 fs / 0.1 fs and 0.12 fs / 0.1 fs must meet at 8.4 steps
        // and every multiple of it, even thousands of steps later. Use
        // continued-fraction convergents within input rounding precision.
        let mut x = ratio;
        let (mut prev, mut curr) = ((0u64, 1u64), (1u64, 0u64));
        loop {
            let a = x.floor() as u64;
            let next = |u: u64, v: u64| {
                a.checked_mul(u)
                    .and_then(|n| n.checked_add(v))
                    .ok_or_else(|| Error("unrepresentable physical period".into()))
            };
            let numerator = next(curr.0, prev.0)?;
            let denominator = next(curr.1, prev.1)?;
            if (numerator as f64 / denominator as f64 - ratio).abs() <= tolerance {
                return Ok(Self::Fraction {
                    numerator,
                    denominator,
                });
            }
            prev = curr;
            curr = (numerator, denominator);
            x = x.fract().recip();
        }
    }

    pub fn deadline(self, start: u64, tick: u64) -> Option<Deadline> {
        let (delta, offset) = match self {
            Self::Steps(n) => (n.checked_mul(tick)?, 0),
            Self::Fraction {
                numerator,
                denominator,
            } => {
                let t = u128::from(numerator) * u128::from(tick);
                let d = u128::from(denominator);
                let steps = t.div_ceil(d);
                let remaining = steps * d - t;
                let offset = (remaining * 1_000_000_000_000 + d / 2) / d;
                (u64::try_from(steps).ok()?, -(offset as i64))
            }
        };
        let step = start.checked_add(delta)?;
        (step < u64::MAX).then_some(Deadline { step, offset })
    }
}

impl Length {
    pub fn new(value: Expr, unit: Option<f64>, dt: f64, every: bool) -> Result<Self> {
        let fixed = value
            .constant()
            .map(|n| Period::new(n, unit, dt, every))
            .transpose()?;
        Ok(Self { value, unit, fixed })
    }

    fn resolve(&self, ctx: &Context<'_>, every: bool) -> Result<Period> {
        if let Some(period) = self.fixed {
            return Ok(period);
        }
        Period::new(self.value.eval(ctx)?, self.unit, ctx.md.options().dt, every)
    }

    pub fn interval(&self, ctx: &Context<'_>) -> Result<Period> {
        self.resolve(ctx, true)
    }

    pub fn target(&self, ctx: &Context<'_>) -> Result<u64> {
        self.resolve(ctx, false)?
            .deadline(ctx.md.step(), 1)
            .map(|d| d.step)
            .ok_or_else(|| Error("step counter overflow".into()))
    }
}

impl Environment {
    // An event must keep only the accumulators and spatial bindings it
    // actually reads. A full environment clone pins unrelated histograms.
    fn capture(&self, action: &Action) -> Self {
        let mut env = Self {
            #[cfg(feature = "cuda")]
            device: self.device.capture(),
            vars: self.vars.clone(),
            results: vec![None; self.results.len()],
            groups: vec![None; self.groups.len()],
            regions: vec![None; self.regions.len()],
        };
        match action {
            Action::Sample(slot, _) => {
                env.results[*slot] = self.results[*slot].clone();
                if let Track::Value { expr, .. } = &*self.result(*slot).track.borrow() {
                    expr.capture(self, &mut env);
                }
            }
            Action::Write(format, dest) => {
                if let Some(h) = dest.group {
                    env.groups[h.slot] = self.groups[h.slot].clone();
                }
                match format {
                    Format::Result(slot, _) => env.results[*slot] = self.results[*slot].clone(),
                    Format::Print(columns) => {
                        for c in columns {
                            if let Column::Numeric(x) = c {
                                x.capture(self, &mut env);
                            }
                        }
                    }
                    Format::Xyz | Format::Thermo => (),
                }
            }
            Action::Modify(change) => match change {
                Change::Insert {
                    position,
                    velocity,
                    mass,
                    ..
                } => {
                    for x in position.iter().chain(velocity).chain([mass]) {
                        x.capture(self, &mut env);
                    }
                }
                Change::Delete(x) => x.capture(self, &mut env),
                Change::DeleteGroup(h) => env.groups[h.slot] = self.groups[h.slot].clone(),
                Change::Random(ins) => {
                    env.regions[ins.region.slot] = self.regions[ins.region.slot].clone();
                    for (h, _) in &ins.avoid {
                        env.groups[h.slot] = self.groups[h.slot].clone();
                    }
                    for x in ins.parameters() {
                        x.capture(self, &mut env);
                    }
                }
            },
        }
        env
    }
}

pub(super) struct Event {
    pub action: Action,
    pub env: Environment,
    pub at: At,
    origin: u64,
    period: Period,
    tick: u64,
    deadline: Option<Deadline>,
}

#[derive(Default)]
pub(super) struct Schedule {
    #[cfg(feature = "cuda")]
    pub queue: crate::cuda::Queue,
    pub events: Vec<Event>,
    // (nominal deadline, declaration order, demand immediately after event)
    due: Vec<(Deadline, usize, Need)>,
}

impl Schedule {
    pub fn register(&mut self, action: Action, at: At, period: Period, ctx: &Context<'_>) {
        let origin = ctx.md.step();
        self.events.push(Event {
            env: ctx.env.capture(&action),
            action,
            at,
            origin,
            period,
            tick: 1,
            deadline: period.deadline(origin, 1),
        });
    }

    pub fn boundary(&self, target: u64) -> u64 {
        self.events
            .iter()
            .filter_map(|e| e.deadline.map(|d| d.step))
            .fold(target, u64::min)
    }

    pub fn prepare(&mut self, step: u64, mut need: Need) -> Result<Need> {
        self.due.clear();
        for (i, e) in self.events.iter_mut().enumerate() {
            while let Some(d) = e.deadline.filter(|d| d.step == step) {
                if self.due.len() >= EVENT_LIMIT {
                    return Err(e.at.error("more than one million events on one MD step"));
                }
                self.due.push((d, i, Need::Forces));
                e.tick = e
                    .tick
                    .checked_add(1)
                    .ok_or_else(|| e.at.error("event counter overflow"))?;
                e.deadline = e.period.deadline(e.origin, e.tick);
            }
        }
        self.due
            .sort_unstable_by_key(|&(deadline, i, _)| (deadline, i));
        for (_, index, post) in self.due.iter_mut().rev() {
            *post = need;
            need = self.events[*index].action.before(need);
        }
        Ok(need)
    }

    pub fn ready(&self) -> impl Iterator<Item = (&Event, Need)> {
        self.due
            .iter()
            .map(|&(_, i, after)| (&self.events[i], after))
    }
}

#[cfg(feature = "cuda")]
impl Schedule {
    // Queue the leading sample registrations, including at the end of a
    // run or just before an edit or output. The first other action can
    // change the state or expose a result, so the remaining registrations
    // stay in order for the interpreter at the completion boundary.
    pub fn defer(&mut self, md: &Simulation, step: u64, need: Need) -> Result<bool> {
        let Some(g) = md.gpu() else {
            return Ok(false);
        };
        let count = self
            .due
            .iter()
            .take_while(|&&(_, i, _)| matches!(self.events[i].action, Action::Sample(..)))
            .count();
        if count == 0 || !self.queue.fits(count, self.events.len()) {
            return Ok(false);
        }
        for &(_, i, _) in &self.due[..count] {
            let e = &self.events[i];
            if self
                .queue
                .ready(g, i)
                .map_err(|error| e.at.annotate(error))?
            {
                continue;
            }
            let Action::Sample(slot, fields) = e.action else {
                unreachable!()
            };
            let result = e.env.result(slot);
            let plan = match &*result.track.borrow() {
                Track::Measurement(m) => m.sampler(g, fields, i),
                Track::Value { expr, group, .. } => {
                    let ctx = Context {
                        md,
                        env: &e.env,
                        subset: None,
                    };
                    crate::cuda::Sampler::value(
                        g,
                        fields,
                        i,
                        group.as_ref(),
                        expr.device(&ctx),
                        result.device.as_ref().unwrap().clone(),
                    )
                }
            }
            .map_err(|error| e.at.annotate(error))?;
            self.queue.install(i, plan);
        }
        for (_, i, _) in self.due.drain(..count) {
            self.queue.push(step, need, i);
        }
        Ok(self.due.is_empty())
    }
}
