//! How many threads reading, decompressing and writing use.
//!
//! Work runs on rayon. By default that is rayon's shared pool (one thread per core,
//! or `RAYON_NUM_THREADS`), or the pool of a caller already inside one.
//! [`set_threads`] changes the default for the whole process, and [`install`] runs
//! one piece of work on a pool of a given size. Pools are made once per size and
//! kept.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::error::{Error, Result};

static DEFAULT: AtomicUsize = AtomicUsize::new(0);

fn pools() -> &'static Mutex<HashMap<usize, Arc<ThreadPool>>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    POOLS.get_or_init(Default::default)
}

/// Sets the number of threads used when a call does not name one; 0 goes back to
/// rayon's shared pool.
pub fn set_threads(threads: usize) {
    DEFAULT.store(threads, Ordering::Relaxed);
}

/// The number set by [`set_threads`]; 0 when it was not set.
pub fn threads() -> usize {
    DEFAULT.load(Ordering::Relaxed)
}

/// The number of threads `install(threads, ..)` would run on.
pub fn effective_threads(threads: usize) -> usize {
    match resolve(threads) {
        0 => rayon::current_num_threads(),
        n => n,
    }
}

fn resolve(threads: usize) -> usize {
    if threads == 0 {
        self::threads()
    } else {
        threads
    }
}

/// Runs `work` on `threads` threads: 0 means the [`set_threads`] default, and when
/// that is 0 too, the pool the caller is in (rayon's shared one, unless the caller
/// installed its own).
pub fn install<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T> {
    let threads = resolve(threads);
    if threads == 0
        || (rayon::current_thread_index().is_some() && rayon::current_num_threads() == threads)
    {
        return Ok(work());
    }
    let pool = {
        let mut pools = pools().lock().unwrap_or_else(|e| e.into_inner());
        match pools.get(&threads) {
            Some(pool) => pool.clone(),
            None => {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("niitrous-{i}"))
                    .build()
                    .map_err(|e| {
                        Error::Io(std::io::Error::other(format!(
                            "cannot start {threads} threads: {e}"
                        )))
                    })?;
                let pool = Arc::new(pool);
                pools.insert(threads, pool.clone());
                pool
            }
        }
    };
    Ok(pool.install(work))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_runs_on_the_size_asked_for() {
        assert_eq!(install(3, rayon::current_num_threads).unwrap(), 3);
        assert_eq!(install(1, rayon::current_num_threads).unwrap(), 1);
        // Inside a pool, 0 stays there.
        assert_eq!(
            install(2, || install(0, rayon::current_num_threads).unwrap()).unwrap(),
            2
        );
        assert_eq!(effective_threads(5), 5);
    }
}
