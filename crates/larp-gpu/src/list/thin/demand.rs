//! `LARP_TRANSLATOR_DEMAND_PRIO=1` (off by default; the idea of vodka
//! v0.7.3's demand priority, skuza-oss, GPL-3.0-or-later; written anew for
//! these recordings): a translating thread (`larp-list-*`) runs above normal
//! priority only while it translates a recording a title thread is blocked
//! on (a submission of its list, [`super::submitted`]; a call outside the
//! stream, [`super::for_external`]), and goes back to the priority it had
//! when the wait or its run of the recording ends. Translation nobody waits
//! for stays at the threads' own priority, so it cannot hold up the one a
//! frame waits for at equal priority.
//!
//! A translating thread says which recording it runs ([`working`]) and a
//! title thread which it waits for ([`waits`]), both under the recording's
//! own lock ([`Demand`]): whichever comes second raises the thread, and
//! every raise and every lowering happens under that lock while the thread
//! is still named there, so no raise can land after the thread has moved on
//! to other work. A title thread that translates the recording itself names
//! no thread and nothing is raised.
//!
//! Off: no guard is made, no lock is taken and no priority is read or set.

use std::sync::{Arc, Mutex, MutexGuard};

use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, GetThreadPriority, OpenThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION,
};

use crate::cpuports::{self as ports, TRANSLATOR_DEMAND};

use super::Recording;

/// Who waits for a recording and which of our threads translates it.
#[derive(Default)]
pub(super) struct Demand(Mutex<State>);

#[derive(Default)]
struct State {
    /// Title threads blocked on the recording now.
    waiting: u32,
    /// The translating thread running it (its handle as an address; 0: none,
    /// or a title thread).
    worker: usize,
    /// That thread is raised: the priority it had, and when it was raised.
    raised: Option<(i32, std::time::Instant)>,
}

impl Demand {
    pub(super) const fn new() -> Self {
        Demand(Mutex::new(State { waiting: 0, worker: 0, raised: None }))
    }

    fn held(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl State {
    /// Raises the translating thread if one runs the recording, a title
    /// thread waits for it and it is below above-normal priority.
    fn raise(&mut self) {
        if self.worker == 0 || self.waiting == 0 || self.raised.is_some() {
            return;
        }
        // SAFETY: a handle of a translating thread, which lives as long as the process.
        let before = unsafe { GetThreadPriority(self.worker as _) };
        // (The error value is the largest: left too.)
        if before >= THREAD_PRIORITY_ABOVE_NORMAL {
            return;
        }
        // SAFETY: as above.
        if unsafe { SetThreadPriority(self.worker as _, THREAD_PRIORITY_ABOVE_NORMAL) } != 0 {
            self.raised = Some((before, std::time::Instant::now()));
            TRANSLATOR_DEMAND.add(ports::TD_RAISED, 1);
        }
    }

    /// Puts a raised thread back to the priority it had.
    fn lower(&mut self) {
        if let Some((before, at)) = self.raised.take() {
            // SAFETY: as in `raise`; `worker` is still the thread that was raised.
            unsafe { SetThreadPriority(self.worker as _, before) };
            let us = u64::try_from(at.elapsed().as_micros()).unwrap_or(u64::MAX);
            TRANSLATOR_DEMAND.add(ports::TD_RAISED_US, us);
            TRANSLATOR_DEMAND.most(ports::TD_LONGEST_US, us);
        }
    }
}

/// This thread's handle with the rights to read and set its priority,
/// opened once per thread (translating threads live as long as the process).
fn this_thread() -> Option<usize> {
    thread_local! {
        static OWN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let own = OWN.get();
    if own != 0 {
        return Some(own);
    }
    // SAFETY: a plain call for this thread's own id.
    let handle =
        unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId()) } as usize;
    (handle != 0).then(|| {
        OWN.set(handle);
        handle
    })
}

/// A translating thread runs `recording` while this lives (`None` with the
/// switch off): raised at once if a title thread already waits for it.
pub(super) fn working(recording: &Recording) -> Option<Working<'_>> {
    if !ports::translator_demand_prio() {
        return None;
    }
    let thread = this_thread()?;
    let mut s = recording.demand.held();
    s.worker = thread;
    s.raise();
    drop(s);
    Some(Working(&recording.demand))
}

/// [`working`]'s guard: the run ended; a raised thread goes back.
pub(super) struct Working<'a>(&'a Demand);

impl Drop for Working<'_> {
    fn drop(&mut self) {
        let mut s = self.0.held();
        s.lower();
        s.worker = 0;
    }
}

/// A title thread is blocked on `recording` while this lives (`None` with
/// the switch off): a translating thread running it is raised, now or when
/// one takes it.
pub(super) fn waits(recording: &Arc<Recording>) -> Option<Waiting> {
    if !ports::translator_demand_prio() {
        return None;
    }
    let mut s = recording.demand.held();
    s.waiting += 1;
    let found = s.worker != 0;
    s.raise();
    drop(s);
    TRANSLATOR_DEMAND.add(if found { ports::TD_WAITS_ON_WORKER } else { ports::TD_WAITS_ELSE }, 1);
    Some(Waiting(recording.clone()))
}

/// [`waits`]' guard: with the last wait gone, a raised thread goes back.
pub(super) struct Waiting(Arc<Recording>);

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut s = self.0.demand.held();
        s.waiting -= 1;
        if s.waiting == 0 {
            s.lower();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Demand, this_thread};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
        THREAD_PRIORITY_NORMAL,
    };

    fn now() -> i32 {
        // SAFETY: a plain call on this thread.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    /// The steps `working`, `waits` and their guards take, without the switch.
    fn begin(d: &Demand) {
        let mut s = d.held();
        s.worker = this_thread().expect("a handle");
        s.raise();
    }
    fn end(d: &Demand) {
        let mut s = d.held();
        s.lower();
        s.worker = 0;
    }
    fn wait(d: &Demand) {
        let mut s = d.held();
        s.waiting += 1;
        s.raise();
    }
    fn waited(d: &Demand) {
        let mut s = d.held();
        s.waiting -= 1;
        if s.waiting == 0 {
            s.lower();
        }
    }

    fn on_a_thread(f: impl FnOnce() + Send + 'static) {
        std::thread::spawn(f).join().unwrap();
    }

    /// Nobody waits: the thread keeps its priority through the run.
    #[test]
    fn work_nobody_waits_for_is_not_raised() {
        on_a_thread(|| {
            let d = Demand::new();
            begin(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            end(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
        });
    }

    /// The wait comes first: raised when the thread takes the recording, and
    /// back at normal when its run ends, though the wait still stands.
    #[test]
    fn a_wait_before_the_run_raises_at_its_start() {
        on_a_thread(|| {
            let d = Demand::new();
            wait(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL, "no thread runs it yet");
            begin(&d);
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            end(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            waited(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL, "nothing is set on a thread that moved on");
        });
    }

    /// The run comes first: raised by the wait, held while any wait stands,
    /// and back at normal when the last one ends, the run still going.
    #[test]
    fn a_wait_during_the_run_raises_until_the_last_wait_ends() {
        on_a_thread(|| {
            let d = Demand::new();
            begin(&d);
            wait(&d);
            wait(&d);
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            waited(&d);
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            waited(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            end(&d);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
        });
    }

    /// A thread already above that level is left as it is.
    #[test]
    fn a_thread_above_is_left() {
        on_a_thread(|| {
            // SAFETY: a plain call on this thread.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
            let d = Demand::new();
            begin(&d);
            wait(&d);
            assert_eq!(now(), THREAD_PRIORITY_HIGHEST);
            waited(&d);
            end(&d);
            assert_eq!(now(), THREAD_PRIORITY_HIGHEST);
        });
    }

    /// The raise is made from the waiting thread, on the running one.
    #[test]
    fn the_waiting_thread_raises_the_running_one() {
        let d = std::sync::Arc::new(Demand::new());
        let (running, is_running) = std::sync::mpsc::channel();
        let (raised, is_raised) = std::sync::mpsc::channel::<()>();
        let worker = {
            let d = d.clone();
            std::thread::spawn(move || {
                begin(&d);
                running.send(()).unwrap();
                is_raised.recv().unwrap();
                let during = now();
                end(&d);
                (during, now())
            })
        };
        is_running.recv().unwrap();
        wait(&d);
        raised.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), (THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL));
        waited(&d);
    }
}
