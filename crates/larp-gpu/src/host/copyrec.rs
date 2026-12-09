//! Parallel copy-list recording for large disjoint copy batches
//! (`LARP_COPY_PARALLEL=1`, on by default).
//!
//! Each submission's `heapfeed` + `small_send` batch averages ~750-900
//! `CopyBufferRegion` calls (6,500-8,000/frame), taking 3.6-4.4 ms/frame on
//! the single submit thread (`SmallCopies`). Because `copy_runs` already
//! guarantees that every copy inside `runs[0]` writes a disjoint destination
//! byte range, large runs (>= 256 coalesced copies) are split across the submit
//! thread and up to 3 persistent worker threads, each recording onto its own
//! copy command list / thread-local command allocator in parallel, then
//! submitted together in one `ExecuteCommandLists` call. Any WAW-dependent
//! tail runs (`runs[1..]`) follow on a barriered tail list in the same
//! submission batch.

#![allow(clippy::wildcard_imports)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use super::*;

const WORKERS: usize = 3;
const MAX_CHUNKS: usize = WORKERS + 1;
const MIN_PER_CHUNK: usize = 128;
const PARALLEL_THRESHOLD: usize = MIN_PER_CHUNK * 2;

/// `LARP_COPY_PARALLEL`: on by default (`0` / `off` / `false` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = match std::env::var("LARP_COPY_PARALLEL").ok().as_deref() {
            Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
            None => true,
        };
        tracing::info!(
            on = enabled,
            workers = MAX_CHUNKS,
            "copy queue: parallel copy-list recording (LARP_COPY_PARALLEL)"
        );
        enabled
    })
}

/// Sorts `run` by `(to, from, at)` and coalesces consecutive contiguous copies
/// into `(copy_index, total_len)` pairs.
pub(super) fn coalesce_run(copies: &[CopyRef<'_>], run: &mut [usize]) -> Vec<(usize, u64)> {
    if run.len() > 1 {
        run.sort_unstable_by_key(|&i| {
            let c = &copies[i];
            (c.to.as_raw() as usize, c.from.as_raw() as usize, c.at)
        });
    }
    let mut out = Vec::with_capacity(run.len());
    let mut i = 0;
    while i < run.len() {
        let first_idx = run[i];
        let first = &copies[first_idx];
        let mut len = first.len;
        let to_raw = first.to.as_raw();
        let from_raw = first.from.as_raw();
        while i + 1 < run.len() {
            let next = &copies[run[i + 1]];
            if next.class as usize == first.class as usize
                && next.to.as_raw() == to_raw
                && next.from.as_raw() == from_raw
                && first.at + len == next.at
                && first.offset + len == next.offset
            {
                len += next.len;
                i += 1;
            } else {
                break;
            }
        }
        out.push((first_idx, len));
        i += 1;
    }
    out
}

/// Computes the number of parallel chunks for `merged_len` coalesced copies.
#[inline]
pub(super) fn chunk_count(merged_len: usize) -> usize {
    if merged_len < PARALLEL_THRESHOLD {
        1
    } else {
        (merged_len / MIN_PER_CHUNK).clamp(2, MAX_CHUNKS)
    }
}

type ChunkResult = Result<(ID3D12CommandList, [u64; 2 * COPY_CLASSES]), windows::core::Error>;

struct ChunkTask {
    host_ptr: usize,
    number: u64,
    copies_ptr: usize,
    copies_len: usize,
    merged_ptr: usize,
    merged_len: usize,
    start: usize,
    end: usize,
    out_ptr: usize,
    done_ptr: usize,
}

#[derive(Default)]
struct WorkerSlot {
    gen_id: u64,
    task: Option<ChunkTask>,
}

struct CopyPool {
    slots: [(Mutex<WorkerSlot>, Condvar); WORKERS],
}

fn pool() -> &'static CopyPool {
    static POOL: OnceLock<CopyPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let p = CopyPool {
            slots: std::array::from_fn(|_| (Mutex::new(WorkerSlot::default()), Condvar::new())),
        };
        // Spawn persistent worker threads referencing the leaked/OnceLock slots.
        // We initialize threads after `POOL` is constructed via `spawn_workers`.
        p
    })
}

fn ensure_workers() -> &'static CopyPool {
    let p = pool();
    static SPAWNED: OnceLock<()> = OnceLock::new();
    SPAWNED.get_or_init(|| {
        for w in 0..WORKERS {
            let _ = std::thread::Builder::new()
                .name(format!("larp-copy-rec-{}", w + 1))
                .spawn(move || worker_loop(w));
        }
    });
    p
}

struct DoneGuard(*const AtomicUsize);
impl Drop for DoneGuard {
    fn drop(&mut self) {
        // SAFETY: `record_parallel` blocks until `done == active`, so this
        // atomic stays live for the full worker task even on panic.
        unsafe { (*self.0).fetch_add(1, Ordering::Release) };
    }
}

fn worker_loop(w: usize) {
    frame_thread();
    let (lock, cv) = &pool().slots[w];
    let mut seen = 0u64;
    // Per-worker copy command list ring: eliminates all `COPY_LISTS` mutex
    // contention across the 4 copy threads and lets finished leases drop
    // (`allocator.Reset()`) off the submit thread's critical path.
    let mut local_pool: Vec<CopyList> = Vec::with_capacity(16);
    loop {
        let task = {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while guard.gen_id == seen || guard.task.is_none() {
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            seen = guard.gen_id;
            guard.task.take().expect("checked is_some")
        };
        let mut deferred_lease: Option<crate::allocators::Lease> = None;
        {
            let _done = DoneGuard(task.done_ptr as *const AtomicUsize);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: `record_parallel` waits for `done == active` before
                // returning, keeping `Host`, `copies`, `merged`, and `out[w]` alive
                // and immutable/disjoint for the entire duration of this call.
                unsafe {
                    let host = &*(task.host_ptr as *const Host);
                    let copies = std::slice::from_raw_parts(task.copies_ptr as *const CopyRef<'_>, task.copies_len);
                    let merged = std::slice::from_raw_parts(task.merged_ptr as *const (usize, u64), task.merged_len);
                    record_worker_chunk(
                        host,
                        task.number,
                        &mut local_pool,
                        &mut deferred_lease,
                        copies,
                        &merged[task.start..task.end],
                    )
                }
            }));
            let slot_out = task.out_ptr as *mut Option<ChunkResult>;
            // SAFETY: each worker owns its distinct slot `out[w]`; submit thread
            // does not read `out[w]` until `done` reaches `active` (Release/Acquire).
            unsafe {
                *slot_out = Some(match res {
                    Ok(r) => r,
                    Err(_) => Err(windows::core::Error::from_hresult(
                        windows::Win32::Foundation::E_FAIL,
                    )),
                });
            }
        }
        // Reclaim finished leases AFTER signaling `done`, so any
        // `allocator.Reset()` runs off the submit thread's critical path.
        drop(deferred_lease);
        let finished = FINISHED.load(Ordering::Acquire);
        for (n, lease, _) in &mut local_pool {
            if *n <= finished {
                lease.take();
            }
        }
    }
}

fn record_worker_chunk(
    host: &Host,
    number: u64,
    local_pool: &mut Vec<CopyList>,
    deferred_lease: &mut Option<crate::allocators::Lease>,
    copies: &[CopyRef<'_>],
    chunk: &[(usize, u64)],
) -> ChunkResult {
    let finished = FINISHED.load(Ordering::Acquire);
    let kept = local_pool
        .iter()
        .position(|(n, ..)| *n <= finished)
        .map(|i| local_pool.swap_remove(i));
    let list = match kept {
        Some((_, lease, list)) => {
            *deferred_lease = lease;
            list
        }
        None => host.closed_list(crate::allocators::COPY).ok_or_else(|| {
            windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
        })?,
    };
    let lease = crate::allocators::open(crate::allocators::COPY, &list)?;
    let mut local = [0u64; 2 * COPY_CLASSES];
    // SAFETY: `list` is open on this worker's thread-local copy allocator;
    // buffers live until submission `number` finishes.
    unsafe {
        for &(idx, len) in chunk {
            let c = &copies[idx];
            list.CopyBufferRegion(c.to, c.at, c.from, c.offset, len);
            local[2 * c.class as usize] += 1;
            local[2 * c.class as usize + 1] += len;
        }
        list.Close()?;
    }
    lease.closed();
    let cmd: ID3D12CommandList = list.cast()?;
    local_pool.push((number, Some(lease), list));
    Ok((cmd, local))
}

fn record_head_chunk(
    host: &Host,
    copies: &[CopyRef<'_>],
    chunk: &[(usize, u64)],
) -> Result<(Small, [u64; 2 * COPY_CLASSES]), windows::core::Error> {
    let Some((lease, list)) = host.copy_list() else {
        return Err(windows::core::Error::from_hresult(
            windows::Win32::Foundation::E_FAIL,
        ));
    };
    let mut local = [0u64; 2 * COPY_CLASSES];
    // SAFETY: `list` is open on this thread's copy allocator; buffers live
    // until submission `number` finishes.
    unsafe {
        for &(idx, len) in chunk {
            let c = &copies[idx];
            list.CopyBufferRegion(c.to, c.at, c.from, c.offset, len);
            local[2 * c.class as usize] += 1;
            local[2 * c.class as usize + 1] += len;
        }
        list.Close()?;
    }
    lease.closed();
    Ok(((lease, list), local))
}

/// Attempts to record `runs[0]` across `2..=4` threads in parallel (plus
/// optional barriered tail list for `runs[1..]`) and execute them in one
/// `ExecuteCommandLists` call. Returns `true` if the entire `runs` batch was
/// handled, or `false` to fall back to the single-threaded path.
pub(super) fn try_send(
    host: &Host,
    number: u64,
    copies: &[CopyRef<'_>],
    runs: &mut [Vec<usize>],
) -> bool {
    if !on() || runs.is_empty() || runs[0].len() < PARALLEL_THRESHOLD {
        return false;
    }
    let merged = coalesce_run(copies, &mut runs[0]);
    let n_chunks = chunk_count(merged.len());
    if n_chunks < 2 {
        return false;
    }
    let p = ensure_workers();
    let active = n_chunks - 1;
    let per = merged.len().div_ceil(n_chunks);
    let done = AtomicUsize::new(0);
    let mut worker_out: [Option<ChunkResult>; WORKERS] = [None, None, None];

    // Dispatch chunks `1..n_chunks` to persistent copy-recorder workers.
    for w in 0..active {
        let start = (w + 1) * per;
        let end = ((w + 2) * per).min(merged.len());
        let task = ChunkTask {
            host_ptr: std::ptr::from_ref(host) as usize,
            number,
            copies_ptr: copies.as_ptr() as usize,
            copies_len: copies.len(),
            merged_ptr: merged.as_ptr() as usize,
            merged_len: merged.len(),
            start,
            end,
            out_ptr: std::ptr::from_mut(&mut worker_out[w]) as usize,
            done_ptr: std::ptr::from_ref(&done) as usize,
        };
        let (lock, cv) = &p.slots[w];
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.gen_id = guard.gen_id.wrapping_add(1);
        guard.task = Some(task);
        cv.notify_one();
    }

    // Record chunk 0 on the submit thread while workers run in parallel.
    let head_end = per.min(merged.len());
    let head_res = record_head_chunk(host, copies, &merged[..head_end]);

    // If WAW tail runs exist (`runs[1..]`), record them on a barriered tail list
    // on the submit thread while workers finish chunks `1..n_chunks`.
    let tail_res: Option<Result<(Small, [u64; 2 * COPY_CLASSES]), bool>> = if runs.len() > 1 {
        if let Some((lease, list)) = host.copy_list() {
            if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
                let global = D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COPY,
                    SyncAfter: D3D12_BARRIER_SYNC_COPY,
                    AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                    AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                };
                let mut local = [0u64; 2 * COPY_CLASSES];
                let recorded = unsafe {
                    (|| -> windows::core::Result<()> {
                        for run in &mut runs[1..] {
                            // Barrier orders all parallel `runs[0]` lists (and prior tail runs)
                            // strictly before this overlapping run on the same copy queue.
                            list7.Barrier(&[group]);
                            let m = coalesce_run(copies, run);
                            for (idx, len) in m {
                                let c = &copies[idx];
                                list.CopyBufferRegion(c.to, c.at, c.from, c.offset, len);
                                local[2 * c.class as usize] += 1;
                                local[2 * c.class as usize + 1] += len;
                            }
                        }
                        list.Close()?;
                        Ok(())
                    })()
                };
                lease.closed();
                match recorded {
                    Ok(()) => Some(Ok(((lease, list), local))),
                    Err(e) => {
                        fail(format_args!("copies tail list could not be recorded ({e})"));
                    }
                }
            } else {
                // Pre-enhanced-barrier hardware: drop unused list and submit tail runs after.
                let _ = unsafe { list.Close() };
                lease.closed();
                Some(Err(true))
            }
        } else {
            fail(format_args!("no list for the copy queue"));
        }
    } else {
        None
    };

    // Wait for all `active` workers to complete before reading `worker_out` or
    // returning (guarantees stack/slice pointers stay live).
    let mut spins = 0u32;
    while done.load(Ordering::Acquire) < active {
        if spins < 256 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }

    let mut submit_smalls: Vec<Small> = Vec::with_capacity(2);
    let mut cmd_lists: [Option<ID3D12CommandList>; MAX_CHUNKS + 1] = [None, None, None, None, None];
    let mut cmd_count = 0usize;
    let mut total_local = [0u64; 2 * COPY_CLASSES];
    let add_counts = |dst: &mut [u64; 2 * COPY_CLASSES], src: [u64; 2 * COPY_CLASSES]| {
        for (d, s) in dst.iter_mut().zip(src) {
            *d += s;
        }
    };

    match head_res {
        Ok((small, local)) => {
            let cmd = small.1.cast::<ID3D12CommandList>().unwrap_or_else(|e| {
                fail(format_args!("copies head list cast failed ({e})"));
            });
            cmd_lists[cmd_count] = Some(cmd);
            cmd_count += 1;
            submit_smalls.push(small);
            add_counts(&mut total_local, local);
        }
        Err(e) => fail(format_args!("copies could not be recorded on copy queue ({e})")),
    }
    for slot in worker_out.iter_mut().take(active) {
        match slot.take().expect("worker completed") {
            Ok((cmd, local)) => {
                cmd_lists[cmd_count] = Some(cmd);
                cmd_count += 1;
                add_counts(&mut total_local, local);
            }
            Err(e) => fail(format_args!("copies worker failed on copy queue ({e})")),
        }
    }

    let mut fallback_tail = false;
    match tail_res {
        Some(Ok((small, local))) => {
            let cmd = small.1.cast::<ID3D12CommandList>().unwrap_or_else(|e| {
                fail(format_args!("copies tail list cast failed ({e})"));
            });
            cmd_lists[cmd_count] = Some(cmd);
            cmd_count += 1;
            submit_smalls.push(small);
            add_counts(&mut total_local, local);
        }
        Some(Err(_)) => fallback_tail = true,
        None => {}
    }

    // Submit all parallel lists (+ optional barriered tail list) in one call.
    unsafe {
        crate::submitzones::host(|| {
            host.copy_queue.ExecuteCommandLists(&cmd_lists[..cmd_count]);
        });
    }

    let list_count = cmd_count as u64;
    if !submit_smalls.is_empty() {
        let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        for (lease, list) in submit_smalls {
            pool.push((number, Some(lease), list));
        }
    }
    for (idx, val) in total_local.into_iter().enumerate() {
        if val != 0 {
            COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
        }
    }
    COPY_COUNTS[COPY_LIST_COUNT].fetch_add(list_count, Ordering::Relaxed);
    COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);

    // If enhanced barriers were unavailable and tail runs remain, clear `runs[0]`
    // so caller submits `runs[1..]` sequentially; otherwise we're 100% done!
    if fallback_tail {
        runs[0].clear();
        false
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_count_scales_cleanly_with_batch_size() {
        assert_eq!(chunk_count(0), 1);
        assert_eq!(chunk_count(255), 1);
        assert_eq!(chunk_count(256), 2);
        assert_eq!(chunk_count(383), 2);
        assert_eq!(chunk_count(384), 3);
        assert_eq!(chunk_count(512), 4);
        assert_eq!(chunk_count(4000), 4);
    }
}
