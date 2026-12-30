//! An immutable resolved operand can outlive the geometry that produced it.
//! Return its backing allocation only when the last sibling or reader drops
//! it. Clearing its children immediately is important in a nested DAG.
use super::{Bounds, Result};
use std::sync::{Arc, Mutex, OnceLock};

struct Entry<T> {
    value: T,
    projection: OnceLock<Result<Bounds>>,
}

impl<T> Entry<T> {
    fn new(value: T) -> Self {
        Self {
            value,
            projection: OnceLock::new(),
        }
    }
}

#[derive(Clone)]
pub(super) struct Operands<T> {
    data: Arc<Entry<T>>,
    store: Option<Arc<Store<T>>>,
}

struct Store<T> {
    empty: fn() -> T,
    // At a step boundary the previous and current snapshots can both be
    // in use. Longer-lived snapshots owned by an API caller are independent.
    available: Mutex<[Option<Arc<Entry<T>>>; 2]>,
}

impl<T> Operands<T> {
    // The pair of operands and its Boolean operation are immutable.
    // A recycled backing allocation always receives a fresh entry.
    pub fn projection(&self, make: impl FnOnce() -> Result<Bounds>) -> Result<Bounds> {
        self.data.projection.get_or_init(make).clone()
    }

    pub fn fixed(value: T) -> Self {
        Self {
            data: Arc::new(Entry::new(value)),
            store: None,
        }
    }

    pub fn reusable(empty: fn() -> T) -> impl Fn(T) -> Self {
        let store = Arc::new(Store {
            empty,
            available: Mutex::new(std::array::from_fn(|_| Some(Arc::new(Entry::new(empty()))))),
        });
        move |value| {
            let slot = store
                .available
                .lock()
                .unwrap()
                .iter_mut()
                .find_map(Option::take);
            // An external reader on another thread might still be dropping
            // its last handle. Only reuse storage with exclusive access.
            let data = if let Some(mut data) = slot
                && let Some(v) = Arc::get_mut(&mut data)
            {
                *v = Entry::new(value);
                data
            } else {
                Arc::new(Entry::new(value))
            };
            Self {
                data,
                store: Some(store.clone()),
            }
        }
    }
}

impl<T> Drop for Operands<T> {
    fn drop(&mut self) {
        if let Some(store) = &self.store
            && let Some(v) = Arc::get_mut(&mut self.data)
        {
            // Release descendants before locking a return slot.
            *v = Entry::new((store.empty)());
            let mut slots = store.available.lock().unwrap();
            if let Some(free) = slots.iter_mut().find(|x| x.is_none()) {
                *free = Some(self.data.clone());
            }
        }
    }
}

impl<T> std::ops::Deref for Operands<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.data.value
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Operands<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.data.value.fmt(f)
    }
}
