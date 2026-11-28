//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.
//!
//! `VICTORY_PIPELINE_WINDOW=1` (off by default) waits the way
//! ZSlayerHQ/victory-world-runtime 99f8834 does: 12 s per title frame and
//! kind (graphics, compute), a window the recording threads wait in
//! together ([`Sharing::Window`]), so a draw is not dropped because another
//! thread is waiting or because its pipeline is still being made after half
//! a second.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    pub(crate) shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    pub(super) key: String,
    used: AtomicBool,
    /// Why it is not made, if it is not ([`left_out`]).
    left_out: Option<&'static str>,
    /// When a worker began it ([`slow`]).
    begun: OnceLock<Instant>,
}

/// Why a pipeline with these shaders is not made, if it is not.
fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if without_structures(shaders) {
        Some("shades ray-tracing hits, left out")
    } else if too_dear(shaders) {
        Some("too dear to compile, left out")
    } else {
        None
    }
}

/// Whether some compute shader of `shaders` holds `name`.
fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container_contains(name))
}

/// Whether a shader is left out for what it costs the host's driver:
/// `CS_ScreenProbes_ActivateRays` of the title
/// (39f0e9aeb156a61c, 66,501 instructions, 9,948 branches). As translated
/// before the clean-up passes (`emit::shader_opt`), AMD's took a core and
/// 0.8 GB more every 10 s for it and did not finish (RX 7800 XT: 47 GB after
/// 8 minutes); cleaned up, it takes 85 s and 1.3 GB, once.
///
/// Left out by default: on an RTX 5080 with ray tracing off it cost ~20 ms
/// a frame on the card (bench, warmup 150: 250.9 ms with it, 231.4 without;
/// 164.7 / 142.2 ms on the GPU) and the prison window looked the same.
/// `VICTORY_ACTIVATE_RAYS=1` makes it.
fn too_dear(shaders: &[Arc<Shader>]) -> bool {
    static OUT: OnceLock<bool> = OnceLock::new();
    let out = *OUT
        .get_or_init(|| activate_rays_out(std::env::var_os("VICTORY_ACTIVATE_RAYS").as_deref()));
    out && named(shaders, b"CS_ScreenProbes_ActivateRays")
}

/// Whether `VICTORY_ACTIVATE_RAYS` (its value, if set) leaves the program
/// out: unless it is `1`.
fn activate_rays_out(var: Option<&std::ffi::OsStr>) -> bool {
    var.is_none_or(|v| v != "1")
}

#[cfg(test)]
mod activate_rays_tests {
    use super::activate_rays_out;
    use std::ffi::OsStr;

    #[test]
    fn left_out_unless_one() {
        assert!(activate_rays_out(None));
        assert!(activate_rays_out(Some(OsStr::new("0"))));
        assert!(activate_rays_out(Some(OsStr::new(""))));
        assert!(!activate_rays_out(Some(OsStr::new("1"))));
    }
}

/// Whether a shader only shades what the console's ray-tracing structures
/// were hit by: about 1,000 compute programs of the title, all bound
/// at the world's first frame, each 5 to 9 s of AMD's compiler. They stood in
/// the queue before the passes that make the picture, and with the structure
/// builder off there is no hit to shade.
/// `VICTORY_RT_RESOLVE=1` makes them, as does the builder being on.
fn without_structures(shaders: &[Arc<Shader>]) -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    let on = |name| std::env::var_os(name).is_some_and(|v| v == "1");
    let made = *MADE.get_or_init(|| on("VICTORY_RT_RESOLVE") || on("VICTORY_BVH_BUILDER"));
    !made && named(shaders, b"CS_RaytracingResolve")
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let (graphics, desc) = match graphics {
            Some(g) => {
                let (shared, desc) = GraphicsState::intern(g);
                (Some(shared), desc)
            }
            None => (None, String::new()),
        };
        let key = key_with_desc(&shaders, &desc);
        let left_out = left_out(&shaders);
        Pending {
            shaders,
            graphics,
            left_out,
            begun: OnceLock::new(),
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key,
            used: AtomicBool::new(false),
        }
    }

    fn make(&self) {
        let _ = self.begun.set(Instant::now());
        self.made
            .get_or_init(|| HostPipeline::new(&self.shaders, self.graphics.as_deref()));
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Identifies the title pipeline by its shader containers and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    key_with_desc(shaders, &graphics.map(GraphicsState::describe).unwrap_or_default())
}

fn key_with_desc(shaders: &[Arc<Shader>], graphics_desc: &str) -> String {
    let mut key = blake3::Hasher::new();
    for shader in shaders {
        key.update(shader.stage.as_bytes());
        key.update(shader.hash.as_bytes());
    }
    key.update(graphics_desc.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some(p.left_out.map_or_else(
            || format!("being made {:?}", p.shaders),
            str::to_owned,
        )),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads (with [`window`] on,
/// per kind of pipeline).
fn wait_budget() -> Duration {
    #[cfg(test)]
    if let Some(budget) = TEST_BUDGET.get() {
        return budget;
    }
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(if window() { WINDOW_WAIT_MS } else { 500 });
        tracing::info!(millis, window = window(), "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Whether the host's driver has been at `p` for longer than most take
/// (one of the title's takes 85 s): no frame waits for it.
fn slow(p: &Pending) -> bool {
    // A pass a title runs once (it unpacks a model, say) is lost if its
    // pipeline is not there; a draw comes again in the next frame.
    let most = if p.computes() { 10 } else { 3 };
    p.begun.get().is_some_and(|at| at.elapsed() > Duration::from_secs(most))
}

/// What a frame may wait while a world loads: pipelines are asked for by
/// the hundred then, and a pass the title runs once is lost if its
/// pipeline is not there. All such waits of a run together are bounded;
/// the title's GPU watchdog bounds one frame's (30 s).
const LOADING_FRAME: Duration = Duration::from_secs(4);
/// The same for compute pipelines, waited for apart: the passes that unpack
/// a world's models are dispatched once, and in a run whose pipelines were
/// all still to be loaded 130 of them were dropped, and with them walls,
/// floor, ceiling and faces (they never came back).
const LOADING_FRAME_COMPUTE: Duration = Duration::from_secs(12);

/// `VICTORY_PIPELINE_GATE_S`: the bound on all of them (0: none of them).
fn loading_left(spent: Duration) -> Duration {
    static TOTAL: OnceLock<Duration> = OnceLock::new();
    let total = *TOTAL.get_or_init(|| {
        let seconds = std::env::var("VICTORY_PIPELINE_GATE_S")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(120);
        Duration::from_secs(seconds)
    });
    total.saturating_sub(spent)
}

#[cfg(test)]
thread_local! {
    /// A test's own frame budget, on its thread alone.
    static TEST_BUDGET: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_PIPELINE_WINDOW=1`: the picture before frame rate. A frame
/// waits for pipelines still being made rather than drop their draws and
/// dispatches, up to [`WINDOW_WAIT_MS`] for each kind (graphics, compute),
/// the threads together ([`Sharing::Window`]). Off by default.
/// ZSlayerHQ/victory-world-runtime 99f8834 made this its default; on an
/// RTX 5070 it gave three frames of 20-24 s while the world's graphics
/// pipelines were made (that repository's issue 2).
fn window() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WINDOW").is_some_and(|v| v == "1"))
}

/// The budget with [`window`] on (`VICTORY_PIPELINE_WAIT_MS` still sets
/// it). At worst a frame waits twice this, both kinds' windows used up one
/// after the other, which stays under the title's GPU watchdog: it ends a
/// run whose frame takes more than 30 s (decision 0007).
const WINDOW_WAIT_MS: u64 = 12_000;

/// The title's GPU watchdog: one frame of more than this ends the run.
const TITLE_WATCHDOG: Duration = Duration::from_secs(30);

// Both kinds' windows, one after the other, stay under the watchdog.
const _: () = assert!(2 * WINDOW_WAIT_MS < TITLE_WATCHDOG.as_millis() as u64);
/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    // A pipeline `VICTORY_SKIP_PIPELINES` names (or marked `left_out`) is not
    // started early either: the early list keeps what an earlier run drew with,
    // skipped or not, and the host compile the skip avoids would run here.
    if p.left_out.is_some() || super::skipped_shader(&p.shaders).is_some() {
        return;
    }
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// How the threads that wait in one frame share its budget
/// (`VICTORY_PIPELINE_WAIT_SHARED`). By default a thread that waits takes
/// what is left of it and gives back what it did not use
/// ([`Sharing::Reserve`]); with [`window`] on the budget is a window of
/// waiting time ([`Sharing::Window`]); `window` and `reserve` pick either
/// way, `0` the way before both. Counted only when a wait had ended, the
/// budget was one per thread: each of the title's five recording threads
/// began its first wait of a frame with nothing counted yet and waited the
/// whole half second, 2.5 s of waiting in every frame in which pipelines
/// were being made (runs 34-49: "2504 ms waiting for pipelines" in each
/// such frame).
fn shared_budget() -> Sharing {
    static ON: OnceLock<Sharing> = OnceLock::new();
    *ON.get_or_init(|| sharing_from(std::env::var("VICTORY_PIPELINE_WAIT_SHARED").ok().as_deref(), window()))
}

/// How the threads that wait in one frame count its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sharing {
    /// The budget is a window of waiting time: every thread may wait while
    /// the time in which some thread has waited in this frame is shorter,
    /// and nothing is reserved, so no thread drops a pipeline because
    /// another is waiting. The threads' waits together take at most the
    /// budget. Reserved, a thread that waited took the rest of the budget
    /// and every other thread's new pipeline in that frame was dropped at
    /// once (victory-world-runtime: a run of about 835 drops as "being
    /// made" whose frame lines show at most 9 ms waited).
    Window,
    /// A thread that waits takes what is left of the budget and gives back
    /// what it did not use; another thread asking meanwhile gets nothing.
    Reserve,
    /// `0`: each thread counts its waits once they have ended.
    PerThread,
}

/// The way of counting the switch's value asks for; with [`window`] on
/// the window is the default.
fn sharing_from(value: Option<&str>, window: bool) -> Sharing {
    match value.map(str::trim) {
        Some("0") => Sharing::PerThread,
        Some("reserve") => Sharing::Reserve,
        Some("window") => Sharing::Window,
        _ if window => Sharing::Window,
        _ => Sharing::Reserve,
    }
}

/// One frame's waiting (for one kind of pipeline, with [`window`] on).
#[derive(Debug)]
struct FrameWait {
    frame: u64,
    /// The waiting counted against the budget so far (the window: time in
    /// which some thread waited, up to `since`).
    spent: Duration,
    /// The window: threads waiting now, and since when one has been.
    waiting: u32,
    since: Option<Instant>,
}

impl FrameWait {
    const fn new() -> FrameWait {
        FrameWait { frame: u64::MAX, spent: Duration::ZERO, waiting: 0, since: None }
    }

    /// A thread is to wait in `frame` at `now`: how long it may.
    fn begin(&mut self, sharing: Sharing, frame: u64, budget: Duration, now: Instant) -> Duration {
        if self.frame != frame {
            *self = FrameWait { frame, ..FrameWait::new() };
        }
        if sharing == Sharing::Window {
            let open = self.since.map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
            let left = budget.saturating_sub(self.spent + open);
            if !left.is_zero() {
                if self.waiting == 0 {
                    self.since = Some(now);
                }
                self.waiting += 1;
            }
            return left;
        }
        let left = budget.saturating_sub(self.spent);
        if sharing == Sharing::Reserve {
            self.spent += left;
        }
        left
    }

    /// The thread that [`begin`](Self::begin) gave `left` (more than
    /// nothing) in `frame` has waited `waited`, and stops at `now`. A frame
    /// that began meanwhile has its own budget.
    fn end(&mut self, sharing: Sharing, frame: u64, left: Duration, waited: Duration, now: Instant) {
        if self.frame != frame {
            return;
        }
        match sharing {
            Sharing::Window => {
                self.waiting = self.waiting.saturating_sub(1);
                if self.waiting == 0
                    && let Some(at) = self.since.take()
                {
                    self.spent += now.saturating_duration_since(at);
                }
            }
            Sharing::Reserve => self.spent = self.spent.saturating_sub(left - waited),
            Sharing::PerThread => self.spent += waited,
        }
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let base_budget = wait_budget();
    if base_budget.is_zero() || slow(p) {
        return;
    }
    // What was waited past the budget since the start, in milliseconds; the
    // second of each is the compute pipelines'.
    static LOADINGS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let compute = p.computes();
    let past_total = &LOADINGS[usize::from(compute)];
    let loading = loading_left(Duration::from_millis(past_total.load(Ordering::Relaxed)));
    let budget = base_budget.max((if compute { LOADING_FRAME_COMPUTE } else { LOADING_FRAME }).min(loading));
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); one for each kind (others, compute).
    static FRAMES: [Mutex<FrameWait>; 2] = [const { Mutex::new(FrameWait::new()) }; 2];
    let frame_wait = &FRAMES[usize::from(compute)];
    let sharing = shared_budget();
    let started = Instant::now();
    let left = frame_wait.lock().unwrap_or_else(|e| e.into_inner()).begin(sharing, frame, budget, started);
    if left.is_zero() {
        return;
    }
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() && !slow(p) {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        // Woken now and then to see whether it has become a slow one.
        let rest = rest.min(Duration::from_millis(250));
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    let past = waited.saturating_sub(base_budget);
    past_total.fetch_add(past.as_millis() as u64, Ordering::Relaxed);
    frame_wait.lock().unwrap_or_else(|e| e.into_inner()).end(sharing, frame, left, waited, Instant::now());
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// The next pipeline to make, and whether it is an "early" one. Requested ones come first;
    /// an early one only where `early_ok` (not too many workers on early ones already) and
    /// where it needs no translation (`ready`): an early pipeline of a shader the cache does
    /// not hold would put the translator on every worker at the title's start, and is left
    /// for its first use instead.
    fn pop_kind(&mut self, early_ok: bool, ready: impl Fn(&Pending) -> bool) -> Popped {
        if let Some(p) = self.requested.pop_front() {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Popped {
                made: Some((p, false)),
                skipped: 0,
            };
        }
        let mut skipped = 0;
        while early_ok && let Some(p) = self.early.pop_front() {
            // An early entry can have been promoted and claimed already.
            if p.queue_state.load(Ordering::Relaxed) != EARLY {
                continue;
            }
            if !ready(&p) {
                p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                skipped += 1;
                continue;
            }
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Popped {
                made: Some((p, true)),
                skipped,
            };
        }
        Popped {
            made: None,
            skipped,
        }
    }
}

/// What [`Queue::pop_kind`] found.
struct Popped {
    made: Option<(Arc<Pending>, bool)>,
    skipped: usize,
}

/// How many workers may make early pipelines at once, of `workers`: a quarter of them, at
/// least one (`VICTORY_EARLY_WORKERS` sets it; 0 sets no limit).
fn early_cap_for(workers: usize, setting: Option<&str>) -> usize {
    match setting.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => workers.div_ceil(4).max(1),
    }
}

/// Workers making an early pipeline now. Changed only under the queue's lock.
static EARLY_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// The most workers on early pipelines at once ([`early_cap_for`]).
static EARLY_CAP: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Whether every shader of `p` is translated already or in the shader cache.
fn translations_ready(p: &Pending) -> bool {
    p.shaders.iter().all(|s| s.is_cached())
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> (Arc<Pending>, bool) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let early_ok = EARLY_ACTIVE.load(Ordering::Relaxed) < EARLY_CAP.load(Ordering::Relaxed);
        let found = queue.pop_kind(early_ok, translations_ready);
        if found.skipped > 0 {
            WAITING.fetch_sub(found.skipped as u64, Ordering::Relaxed);
        }
        if let Some((p, early)) = found.made {
            if early {
                EARLY_ACTIVE.fetch_add(1, Ordering::Relaxed);
            }
            return (p, early);
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// A worker is done with an early pipeline: another may take one.
fn early_done() {
    let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    EARLY_ACTIVE.fetch_sub(1, Ordering::Relaxed);
    drop(queue);
    AVAILABLE.notify_all();
}

/// Number of background pipeline compile workers for a machine with `cores`
/// logical processors.
fn pipeline_worker_count(cores: usize) -> usize {
    (cores / 2).clamp(2, 12)
}

/// Starts the workers (half the logical processors, 2 to 12, or
/// `VICTORY_PIPELINE_THREADS`) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = std::env::var("VICTORY_PIPELINE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                pipeline_worker_count(std::thread::available_parallelism().map_or(4, |n| n.get()))
            })
            .clamp(1, 12);
        let cap = early_cap_for(
            workers,
            std::env::var("VICTORY_EARLY_WORKERS").ok().as_deref(),
        );
        EARLY_CAP.store(cap, Ordering::Relaxed);
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(|| {
                    let mut low = None;
                    let mut set_low = |want: bool| {
                        if low != Some(want) {
                            low = Some(want);
                            // SAFETY: a plain call on our own thread.
                            unsafe {
                                use windows::Win32::System::Threading::*;
                                let level = if want { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_NORMAL };
                                let _ = SetThreadPriority(GetCurrentThread(), level);
                            }
                        }
                    };
                    loop {
                        let (p, early) = next();
                        set_low(early);
                        p.make();
                        if early {
                            early_done();
                        }
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod window_tests {
    use super::{FrameWait, Sharing, sharing_from};
    use std::time::{Duration, Instant};

    /// Two threads ask for pipelines still being made in one frame, the
    /// second 1 ms after the first: with the window both may wait, inside
    /// one window of the frame's budget, and neither drops its pipeline
    /// because the other is waiting. The window bounds their waiting
    /// together: once some thread has waited its whole length, a thread
    /// that asks gets nothing. A new frame has a window of its own.
    #[test]
    fn two_threads_in_one_frame_both_wait_inside_the_window() {
        let sharing = sharing_from(None, true);
        assert_eq!(sharing, Sharing::Window);
        let (budget, t0, ms) = (Duration::from_secs(12), Instant::now(), Duration::from_millis(1));
        let mut w = FrameWait::new();
        let a = w.begin(sharing, 7, budget, t0);
        let b = w.begin(sharing, 7, budget, t0 + ms);
        assert_eq!(a, budget);
        assert_eq!(b, budget - ms, "the second thread drops its pipeline at once: {sharing:?} gives it {b:?}");
        // Both made after 2 s: 2 s of the window gone.
        w.end(sharing, 7, a, Duration::from_secs(2), t0 + Duration::from_secs(2));
        w.end(sharing, 7, b, Duration::from_secs(2) - ms, t0 + Duration::from_secs(2));
        assert_eq!(w.begin(sharing, 7, budget, t0 + Duration::from_secs(5)), Duration::from_secs(10));
        // That thread waits out the rest: the window is used up.
        w.end(sharing, 7, Duration::from_secs(10), Duration::from_secs(10), t0 + Duration::from_secs(15));
        assert_eq!(w.begin(sharing, 7, budget, t0 + Duration::from_secs(16)), Duration::ZERO);
        // The next frame.
        assert_eq!(w.begin(sharing, 8, budget, t0 + Duration::from_secs(17)), budget);
    }

    /// By default (the window off) a thread that waits reserves the rest:
    /// a second thread gets nothing while the first waits, and gets back
    /// what the first did not use. `0`: each thread counts only waits that
    /// have ended.
    #[test]
    fn the_default_way_of_counting_is_unchanged() {
        assert_eq!(sharing_from(None, false), Sharing::Reserve);
        assert_eq!(sharing_from(Some("1"), false), Sharing::Reserve);
        assert_eq!(sharing_from(Some("window"), false), Sharing::Window);
        assert_eq!(sharing_from(Some("reserve"), true), Sharing::Reserve);
        assert_eq!(sharing_from(Some("0"), true), Sharing::PerThread);
        let (budget, t0) = (Duration::from_millis(500), Instant::now());
        let mut w = FrameWait::new();
        assert_eq!(w.begin(Sharing::Reserve, 1, budget, t0), budget);
        assert_eq!(w.begin(Sharing::Reserve, 1, budget, t0), Duration::ZERO);
        w.end(Sharing::Reserve, 1, budget, Duration::from_millis(200), t0);
        assert_eq!(w.begin(Sharing::Reserve, 1, budget, t0), Duration::from_millis(300));
        let mut w = FrameWait::new();
        assert_eq!(w.begin(Sharing::PerThread, 1, budget, t0), budget);
        assert_eq!(w.begin(Sharing::PerThread, 1, budget, t0), budget);
        w.end(Sharing::PerThread, 1, budget, Duration::from_millis(100), t0);
        assert_eq!(w.begin(Sharing::PerThread, 1, budget, t0), Duration::from_millis(400));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);
        // No frame budget on this thread (`VICTORY_PIPELINE_WAIT_MS=0`): the
        // request is not waited for, where `VICTORY_PIPELINE_WINDOW=1` would
        // wait out a 12 s window for a pipeline that is never made.
        super::TEST_BUDGET.set(Some(Duration::ZERO));

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        let first = |queue: &mut Queue| queue.pop_kind(true, |_| true).made;
        let (p, early) = first(&mut queue).unwrap();
        assert!(Arc::ptr_eq(&p, &requested) && !early);
        let (p, early) = first(&mut queue).unwrap();
        assert!(Arc::ptr_eq(&p, &promoted) && !early);
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        let (p, early) = first(&mut queue).unwrap();
        assert!(Arc::ptr_eq(&p, &earlier) && early);
        assert!(first(&mut queue).is_none());
    }

    #[test]
    fn early_workers_are_a_quarter_of_them_and_one_at_least() {
        assert_eq!(early_cap_for(8, None), 2);
        assert_eq!(early_cap_for(4, None), 1);
        assert_eq!(early_cap_for(5, None), 2);
        assert_eq!(early_cap_for(2, None), 1);
        assert_eq!(early_cap_for(1, None), 1);
        assert_eq!(early_cap_for(8, Some("3")), 3);
        assert_eq!(early_cap_for(8, Some("0")), usize::MAX);
        assert_eq!(early_cap_for(8, Some("many")), 2);
    }

    #[test]
    fn early_pipelines_wait_for_a_free_early_worker_and_requested_ones_do_not() {
        let early = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        queue.push(&early, EARLY);
        assert!(queue.pop_kind(false, |_| true).made.is_none());
        assert_eq!(early.queue_state.load(Ordering::Relaxed), EARLY);
        queue.push(&requested, REQUESTED);
        let taken = queue.pop_kind(false, |_| true).made.unwrap();
        assert!(Arc::ptr_eq(&taken.0, &requested) && !taken.1);
        let taken = queue.pop_kind(true, |_| true).made.unwrap();
        assert!(Arc::ptr_eq(&taken.0, &early) && taken.1);
    }

    #[test]
    fn an_early_pipeline_that_needs_a_translation_is_left_for_its_first_use() {
        let ready = Arc::new(Pending::new(Vec::new(), None));
        let cold = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        queue.push(&cold, EARLY);
        queue.push(&ready, EARLY);
        let only_ready = |p: &Pending| std::ptr::eq(p, Arc::as_ptr(&ready));
        let popped = queue.pop_kind(true, only_ready);
        assert_eq!(popped.skipped, 1);
        let (p, early) = popped.made.unwrap();
        assert!(Arc::ptr_eq(&p, &ready) && early);
        assert_eq!(cold.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(queue.push(&cold, REQUESTED), Some(true));
        let (p, early) = queue.pop_kind(true, |_| false).made.unwrap();
        assert!(Arc::ptr_eq(&p, &cold) && !early);
    }

    #[test]
    fn pipeline_worker_count_scales_with_cores() {
        assert_eq!(pipeline_worker_count(2), 2);
        assert_eq!(pipeline_worker_count(4), 2);
        assert_eq!(pipeline_worker_count(8), 4);
        assert_eq!(pipeline_worker_count(16), 8);
        assert_eq!(pipeline_worker_count(28), 12);
        assert_eq!(pipeline_worker_count(64), 12);
    }
}
