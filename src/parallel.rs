use std::sync::atomic::{AtomicUsize, Ordering};

/// Returns the default number of worker threads to use.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Executes `work(item_idx, &mut local_scratch)` across `0..total_items` in parallel using
/// dynamic atomic chunk stealing, with each worker thread lazily constructing one reusable
/// scratch workspace via `init_scratch`.
pub fn parallel_for<S, Init, F>(
    total_items: usize,
    chunk_size: usize,
    num_threads: usize,
    init_scratch: Init,
    work: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(usize, &mut S) + Sync,
{
    if total_items == 0 {
        return;
    }
    let threads = num_threads.max(1).min(total_items);
    let step = chunk_size.max(1);

    if threads == 1 || total_items <= step {
        let mut scratch = init_scratch();
        for idx in 0..total_items {
            work(idx, &mut scratch);
        }
        return;
    }

    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let next_ref = &next;
            let init_ref = &init_scratch;
            let work_ref = &work;
            scope.spawn(move || {
                let mut scratch = init_ref();
                loop {
                    let start = next_ref.fetch_add(step, Ordering::Relaxed);
                    if start >= total_items {
                        break;
                    }
                    let end = (start + step).min(total_items);
                    for idx in start..end {
                        work_ref(idx, &mut scratch);
                    }
                }
            });
        }
    });
}
