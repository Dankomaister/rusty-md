//! Track steps left to an unavoidable second deletion. Use a relative
//! countdown so unknown progress before registration cannot age a new
//! schedule. Conditionally taken transfers must be joined at their targets.
use super::*;
use std::cell::Cell;

// An unknown ordinary value is still immutable once captured. Give it a
// fresh version per assignment (including loop visits), shared by copies.
// Branches share the counter, never the versions of independent assignments.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Identity {
    Concrete(AtomId),
    Captured(usize),
}

impl Identity {
    fn known(value: Number) -> Option<Self> {
        value.integer("atom ID").ok().map(Self::Concrete)
    }
}

type Due = (Deadline, At, Option<Number>);
#[derive(Clone, Default)]
struct Path {
    slots: Vec<Option<Number>>,
    identities: Vec<Option<Identity>>,
    next: Rc<Cell<usize>>,
    steps: u64,
    due: Option<Due>,
    // First guaranteed deletion by value. Two registrations can
    // conflict even when neither schedule reaches its own second tick.
    first: BTreeMap<Identity, (Deadline, At)>,
}

impl Path {
    fn fresh(&self) -> Identity {
        let version = self.next.get();
        self.next.set(version + 1);
        Identity::Captured(version)
    }

    fn identity(&self, x: &Expr, value: Option<Number>) -> Option<Identity> {
        value
            .and_then(Identity::known)
            .or_else(|| self.identities[x.slot()?])
    }

    fn invalidate(&mut self, body: &Block) {
        assignments(body, &mut |i| {
            self.slots[i] = None;
            self.identities[i] = Some(self.fresh());
        });
    }

    fn advance(&mut self, n: u64) {
        self.steps = self.steps.saturating_add(n);
        if let Some((d, ..)) = &mut self.due {
            d.step = d.step.saturating_sub(n);
        }
        for (when, _) in self.first.values_mut() {
            when.step = when.step.saturating_sub(n);
        }
    }

    fn conflict(&mut self, when: Deadline, at: At, id: Option<Number>) {
        if self.due.is_none_or(|(old, ..)| when < old) {
            self.due = Some((when, at, id));
        }
    }

    fn deletion(
        &mut self,
        id: Option<Number>,
        key: Option<Identity>,
        at: At,
        period: schedule::Period,
    ) {
        let Some(first) = period.deadline(0, 1) else {
            return;
        };
        if let Some(key) = key {
            let mut event = (first, at);
            if let Some(earlier) = self.first.get_mut(&key) {
                // Keep the earlier deadline and diagnose the later one. At
                // equal nominal times the previous registration fires first.
                if first < earlier.0 {
                    std::mem::swap(earlier, &mut event);
                }
                self.conflict(event.0, event.1, id);
            } else {
                self.first.insert(key, event);
            }
        }
        // An immediate deletion has a zero delay and no second tick.
        if first.step != 0
            && let Some(next) = period.deadline(0, 2)
        {
            self.conflict(next, at, id);
        }
    }

    // Only claim progress common to all incoming paths. Unreachable
    // edges contribute nothing, unlike a reachable run of zero steps.
    fn join(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(mut a), Some(b)) => {
                a.steps = a.steps.min(b.steps);
                a.due = match (a.due, b.due) {
                    (Some(x), Some(y)) => Some(if x.0 >= y.0 { x } else { y }),
                    _ => None,
                };
                // A first deletion is guaranteed only when both paths
                // have one. Use the longer delay as an upper bound.
                let common = |left, right| {
                    let x = *a.first.get(&left)?;
                    let y = *b.first.get(&right)?;
                    Some(if x.0 >= y.0 { x } else { y })
                };
                let mut first: BTreeMap<_, _> = a
                    .first
                    .keys()
                    .filter_map(|&id| Some((id, common(id, id)?)))
                    .collect();
                // A merged variable can still be captured twice. Two merged
                // slots alias only if their values coincide on both edges.
                let mut merged = BTreeMap::new();
                for (i, right) in b.identities.into_iter().enumerate() {
                    let left = a.identities[i];
                    if left != right {
                        let key = *merged.entry((left, right)).or_insert_with(|| a.fresh());
                        if let (Some(x), Some(y)) = (left, right)
                            && let Some(event) = common(x, y)
                        {
                            first.insert(key, event);
                        }
                        a.identities[i] = Some(key);
                    }
                }
                a.first = first;
                merge_slots(&mut a.slots, b.slots);
                Some(a)
            }
            (a, b) => a.or(b),
        }
    }
}

#[derive(Default)]
struct Transfers {
    exit: Option<Path>,
    repeat: Option<Path>,
}

struct Analysis<'a> {
    spec: &'a SimulationSpec,
    // Each syntactic loop has a bounded allowance shared by all visits,
    // including across iterations of an enclosing loop. Unrelated earlier
    // loops cannot exhaust a later registration's allowance.
    extra: BTreeMap<(usize, usize), u128>,
}

pub(super) fn second(code: &Block, spec: &SimulationSpec, variables: usize) -> Option<Due> {
    fn needed(code: &Block) -> bool {
        use Instruction::*;
        code.iter().any(|s| match &s.instruction {
            Act(Action::Modify(Change::Delete(_)), _) => true,
            For { body, .. } | While(_, body) => needed(body),
            If(_, a, b) => needed(a) || needed(b),
            _ => false,
        })
    }
    if !needed(code) {
        return None;
    }
    let state = Path {
        slots: vec![None; variables],
        identities: vec![None; variables],
        ..Path::default()
    };
    Analysis {
        spec,
        extra: BTreeMap::new(),
    }
    .block(code, state, &mut Transfers::default())?
    .due
}

impl Analysis<'_> {
    fn reserve(&mut self, body: &Block, visits: u128) -> u128 {
        let Some(stmt) = body.first() else { return 0 };
        let left = self
            .extra
            .entry((stmt.at.line, stmt.at.column))
            .or_insert(64);
        let granted = visits.min(*left);
        *left -= granted;
        granted
    }

    fn block(&mut self, code: &Block, mut path: Path, transfers: &mut Transfers) -> Option<Path> {
        use Instruction::*;
        for stmt in code {
            let known = |x: &Expr| x.known(self.spec, &path.slots).ok().flatten();
            let period = |len: &Length, every| {
                len.fixed.or_else(|| {
                    schedule::Period::new(known(&len.value)?, len.unit, self.spec.dt, every).ok()
                })
            };
            match &stmt.instruction {
                Store(i, x) => {
                    let value = known(x);
                    path.identities[*i] =
                        Some(path.identity(x, value).unwrap_or_else(|| path.fresh()));
                    path.slots[*i] = value;
                }
                Run(len) => {
                    if let Some(d) = period(len, false).and_then(|p| p.deadline(0, 1)) {
                        path.advance(d.step);
                    }
                }
                Act(Action::Modify(Change::Delete(id)), delay) if id.fixed_with(&known) => {
                    let interval = match delay {
                        Some(len) => period(len, true),
                        None => Some(schedule::Period::Steps(0)),
                    };
                    if let Some(interval) = interval {
                        let value = known(id);
                        path.deletion(value, path.identity(id, value), stmt.at, interval);
                    }
                }
                If(cond, yes, no) => {
                    path = if let Some(c) = known(cond) {
                        self.block(if c.truth() { yes } else { no }, path, transfers)?
                    } else {
                        Path::join(
                            self.block(yes, path.clone(), transfers),
                            self.block(no, path, transfers),
                        )?
                    };
                }
                Continue | Break => {
                    let edge = if matches!(stmt.instruction, Continue) {
                        &mut transfers.repeat
                    } else {
                        &mut transfers.exit
                    };
                    *edge = Path::join(edge.take(), Some(path));
                    return None;
                }
                For {
                    index,
                    start,
                    stop,
                    stride,
                    inclusive,
                    body,
                } => {
                    let int = |x: &Expr| known(x)?.integer::<i128>("loop bound").ok();
                    if let (Some(a), Some(b), Some(by)) = (int(start), int(stop), int(stride))
                        && by != 0
                    {
                        if (by > 0 && a <= b) || (by < 0 && a >= b) {
                            let distance = a.abs_diff(b);
                            let n = if *inclusive {
                                (distance / by.unsigned_abs()).saturating_add(1)
                            } else {
                                distance.div_ceil(by.unsigned_abs())
                            };
                            path = self.trips(body, path, *index, a, by, n)?;
                        }
                    } else {
                        path.invalidate(body);
                    }
                }
                While(cond, body) => {
                    let mut edges = Transfers::default();
                    loop {
                        match cond.known(self.spec, &path.slots).ok().flatten() {
                            Some(c) if !c.truth() => break,
                            Some(_) if self.reserve(body, 1) != 0 => (),
                            _ => {
                                path.invalidate(body);
                                break;
                            }
                        }
                        let normal = self.block(body, path, &mut edges);
                        let Some(next) = Path::join(normal, edges.repeat.take()) else {
                            path = edges.exit.take()?;
                            break;
                        };
                        path = next;
                    }
                    path = Path::join(edges.exit, Some(path))?;
                }
                _ => (),
            }
        }
        Some(path)
    }

    fn trips(
        &mut self,
        body: &Block,
        mut path: Path,
        index: usize,
        mut i: i128,
        by: i128,
        mut n: u128,
    ) -> Option<Path> {
        if n > 1
            && let Some(total) = series(body, index, i, by, n)
        {
            path.advance(total);
            return Some(path);
        }
        let mut exit = None;
        let mut extra = self.reserve(body, n.saturating_sub(1));
        while n > 0 {
            let mut edges = Transfers::default();
            // Keep the last two concrete indices for descending deadlines
            // and final captures. An earlier break still joins these paths.
            let suffix = if n > extra + 1 && (1..=2).contains(&extra) {
                i128::try_from(n - extra)
                    .ok()
                    .and_then(|k| by.checked_mul(k))
                    .and_then(|d| i.checked_add(d))
            } else {
                None
            };
            let summarize = n > 1 && (extra == 0 || suffix.is_some());
            let prefix = std::mem::take(&mut path.steps);
            if summarize {
                // One conservative iteration stands for all skipped indices.
                // Discard loop-carried assignments before and after the body.
                path.invalidate(body);
                path.slots[index] = None;
                path.identities[index] = Some(path.fresh());
            } else {
                path.slots[index] = Some(Number::Int(i));
                path.identities[index] = Identity::known(Number::Int(i));
            }
            let normal = self.block(body, path, &mut edges);
            let may_break = edges.exit.is_some();
            if let Some(p) = &mut edges.exit {
                p.steps = p.steps.saturating_add(prefix)
            }
            exit = Path::join(exit, edges.exit);
            let Some(mut next) = Path::join(normal, edges.repeat) else {
                return exit;
            };
            if summarize {
                if !may_break {
                    let skipped = n - 1 - extra;
                    next.advance(
                        next.steps
                            .saturating_mul(u64::try_from(skipped).unwrap_or(u64::MAX)),
                    );
                }
                next.invalidate(body);
            }
            next.steps = next.steps.saturating_add(prefix);
            path = next;
            if let Some(value) = suffix {
                i = value;
                n = extra;
                extra -= 1;
                continue;
            }
            if summarize || n == 1 {
                break;
            }
            extra -= 1;
            n -= 1;
            i = i.checked_add(by)?;
        }
        Path::join(exit, Some(path))
    }
}

// Sum a long sequence of split runs with a direct index duration as an
// integer progression, including descending ranges.
fn series(body: &Block, index: usize, first: i128, stride: i128, n: u128) -> Option<u64> {
    let mut total = 0_u128;
    for stmt in body {
        match &stmt.instruction {
            Instruction::Continue => break,
            Instruction::Run(len) if len.unit.is_none() && len.value.slot() == Some(index) => {
                let last = first.checked_add(stride.checked_mul(i128::try_from(n - 1).ok()?)?)?;
                let sum = u128::try_from(first)
                    .ok()?
                    .checked_add(u128::try_from(last).ok()?)?;
                total = total.saturating_add(sum.saturating_mul(n) / 2);
            }
            Instruction::Run(len) => {
                total = total
                    .saturating_add(n.saturating_mul(u128::from(len.fixed?.deadline(0, 1)?.step)))
            }
            _ => return None,
        }
    }
    Some(u64::try_from(total).unwrap_or(u64::MAX))
}
