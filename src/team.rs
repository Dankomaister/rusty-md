//! A synchronous, reusable fork/join team. The caller participates as
//! worker zero. No task queue, heap allocation or system call is needed
//! on an ordinary dispatch while the other workers are spinning.
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::Result;

pub(crate) const MAX_WORKERS: usize = 1024;

const IDLE: u8 = 0;
const READY: u8 = 1;
const ASLEEP: u8 = 2;
const STOP: u8 = 3;
const FAILED: u8 = 4;

#[repr(align(128))]
struct Mailbox {
    state: AtomicU8,
    task: AtomicPtr<Header>,
    failure: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

struct Header {
    execute: unsafe fn(*const Header, usize),
}

// repr(C) puts the header at offset zero. A mailbox may retain an old
// pointer while idle. It is read only after READY and before completion,
// when Team::run keeps the associated closure and slices alive.
#[repr(C)]
struct Task<'a, T, F> {
    header: Header,
    data: *mut T,
    f: &'a F,
}

unsafe fn execute<T: Send, F: Fn(usize, &mut T) + Sync>(ptr: *const Header, i: usize) {
    // SAFETY: published by run with matching T,F and repr(C) header. No
    // worker mutates the task. The associated release/acquire handshakes
    // bound this borrow strictly inside the stack lifetime in run.
    let task = unsafe { &*ptr.cast::<Task<'_, T, F>>() };
    // SAFETY: each participating index is in bounds and uniquely assigned
    // to one worker. The caller accesses only element zero until join.
    let item = unsafe { &mut *task.data.add(i) };
    (task.f)(i, item);
}

impl Mailbox {
    fn listen(&self, id: usize) {
        let mut spins = 0;
        loop {
            match self.state.load(Acquire) {
                READY => {
                    let task = self.task.load(Relaxed);
                    // SAFETY: the acquire above observes a complete, live
                    // task. We signal completion only after all uses end.
                    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                        ((*task).execute)(task, id);
                    }));
                    let status = if let Err(payload) = result {
                        *self.failure.lock().unwrap() = Some(payload);
                        FAILED
                    } else {
                        IDLE
                    };
                    self.state.store(status, Release);
                    spins = 0;
                }
                STOP => return,
                FAILED => thread::yield_now(),
                ASLEEP => thread::park(),
                IDLE if spins >= 4096 => {
                    let _ = self.state.compare_exchange(IDLE, ASLEEP, AcqRel, Relaxed);
                }
                _ => {
                    std::hint::spin_loop();
                    spins += 1;
                }
            }
        }
    }
}

struct Worker {
    inbox: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}
impl Worker {
    fn signal(&self, status: u8) {
        if self.inbox.state.swap(status, Release) == ASLEEP {
            self.thread.as_ref().unwrap().thread().unpark();
        }
    }
    fn join_task(&self) -> bool {
        let mut spins = 0;
        loop {
            match self.inbox.state.load(Acquire) {
                READY if spins < 4096 => {
                    std::hint::spin_loop();
                    spins += 1;
                }
                READY => thread::yield_now(),
                FAILED => {
                    self.inbox.state.store(IDLE, Release);
                    return false;
                }
                _ => return true,
            }
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.signal(STOP);
        let _ = self.thread.take().unwrap().join();
    }
}

// Assign one contiguous range to each worker using a cumulative cost.
pub(crate) fn partition<T>(
    work: &mut [T],
    n: usize,
    cost: impl Fn(usize) -> u64,
    mut assign: impl FnMut(&mut T, std::ops::Range<usize>),
) {
    let chunks = ranges(work.len(), n, cost);
    for (w, r) in work.iter_mut().zip(chunks) {
        assign(w, r)
    }
}

// A nondecreasing prefix cost lets us find each boundary without scanning
// every row. Reserve at least one row per remaining range, then round to
// the nearest boundary. A single range never needs a cost lookup.
pub(crate) fn ranges(
    count: usize,
    n: usize,
    cost: impl Fn(usize) -> u64,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    debug_assert!((1..=n).contains(&count));
    let mut start = 0;
    (1..=count).map(move |index| {
        if index == count {
            return start..n;
        }
        let target = (u128::from(cost(n)) * index as u128 / count as u128) as u64;
        let mut end = start + 1;
        let mut limit = n - (count - index);
        while end < limit {
            let mid = end + (limit - end) / 2;
            if cost(mid) < target {
                end = mid + 1;
            } else {
                limit = mid;
            }
        }
        if end > start + 1 && cost(end).abs_diff(target) > cost(end - 1).abs_diff(target) {
            end -= 1;
        }
        let range = start..end;
        start = end;
        range
    })
}

pub(crate) struct Team {
    workers: Vec<Worker>,
}
impl Team {
    pub fn len(&self) -> usize {
        self.workers.len() + 1
    }
    pub fn new(count: usize) -> Result<Self> {
        debug_assert!((1..=MAX_WORKERS).contains(&count));
        let mut workers = Vec::new();
        for id in 1..count {
            let inbox = Arc::new(Mailbox {
                state: AtomicU8::new(IDLE),
                task: AtomicPtr::new(std::ptr::null_mut()),
                failure: Mutex::new(None),
            });
            let input = Arc::clone(&inbox);
            let thread = thread::Builder::new()
                .name(format!("rusty-md-{id}"))
                .spawn(move || input.listen(id))?;
            workers.push(Worker {
                inbox,
                thread: Some(thread),
            });
        }
        let mut team = Self { workers };
        // Even a helper unused by the first list and force calculations
        // must finish thread startup (including any runtime allocations)
        // before setup returns. Reuse the normal join with zero-sized jobs.
        // Do this only after all spawns succeeded so a partial team can
        // still shut down normally on a spawn error.
        team.run(&mut vec![(); count], |_, _| {});
        Ok(team)
    }

    /// Synchronously lend disjoint items and a shared closure to exactly
    /// data.len() workers. The other team members remain idle.
    pub fn run<T: Send, F: Fn(usize, &mut T) + Sync>(&mut self, data: &mut [T], f: F) {
        if data.is_empty() {
            return;
        }
        if data.len() == 1 {
            f(0, &mut data[0]);
            return;
        }
        let active = &self.workers[..data.len() - 1];
        let task = Task {
            header: Header {
                execute: execute::<T, F>,
            },
            data: data.as_mut_ptr(),
            f: &f,
        };
        let ptr = std::ptr::from_ref(&task).cast::<Header>().cast_mut();
        // Nothing may unwind past this stack frame between publication and
        // the last join. The only user code here runs under catch_unwind.
        for worker in active {
            worker.inbox.task.store(ptr, Relaxed);
            worker.signal(READY);
        }
        // SAFETY: the caller holds the exclusive slice loan. Workers access
        // indices 1..data.len(), never zero, until they acknowledge.
        let result = catch_unwind(AssertUnwindSafe(|| f(0, unsafe { &mut *task.data })));
        let mut success = true;
        for worker in active {
            success &= worker.join_task();
        }
        let mut failure = result.err();
        if !success {
            for worker in active {
                let other = worker.inbox.failure.lock().unwrap().take();
                failure = failure.or(other);
            }
        }
        if let Some(payload) = failure {
            resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contiguous_partitions_cover_heavy_first_middle_and_last_sites() {
        for n in 1..=24 {
            for heavy in 0..n {
                // A large weight tests both the nonempty bound and the
                // extra bits needed in the cumulative share calculation.
                let cost = |i: usize| i as u64 + u64::from(i > heavy) * (u64::MAX - 32);
                for k in 1..=n {
                    let mut work = vec![0..0; k];
                    partition(&mut work, n, cost, |w, r| *w = r);
                    let mut next = 0;
                    for w in work {
                        assert_eq!(w.start, next);
                        assert!(!w.is_empty());
                        next = w.end;
                    }
                    assert_eq!(next, n);
                }
            }
        }
    }

    #[test]
    fn varying_participation_and_parking() {
        let mut team = Team::new(5).unwrap();
        let mut data = [0; 5];
        let mut expected = data;
        for iteration in 0..2000 {
            if iteration % 500 == 0 {
                thread::sleep(std::time::Duration::from_millis(2));
            }
            let n = iteration % 5 + 1;
            team.run(&mut data[..n], |i, slot| *slot += i + iteration);
            for (i, total) in expected[..n].iter_mut().enumerate() {
                *total += i + iteration;
            }
            assert_eq!(data, expected);
        }
    }

    #[test]
    fn panic_waits_for_the_other_borrowers() {
        let mut team = Team::new(4).unwrap();
        for bad in 0..4 {
            let mut data = [0; 4];
            let failed = catch_unwind(AssertUnwindSafe(|| {
                team.run(&mut data, |i, v| {
                    assert_ne!(i, bad);
                    *v += 1;
                });
            }));
            assert!(failed.is_err());
            assert_eq!(data.iter().sum::<usize>(), 3);
            team.run(&mut data, |_, v| *v += 1);
            assert_eq!(data.iter().sum::<usize>(), 7);
        }
    }
}
