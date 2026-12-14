//! Optional aggregate tracing and F10 status. Never report input per event.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Once};

pub(super) const RECORDED: usize = 0;
pub(super) const RESET: usize = 1;
pub(super) const CAMERA: usize = 2;
pub(super) const DEPTH: usize = 3;
pub(super) const BLOCKED: usize = 4;
pub(super) const REJECTED: usize = 5;
pub(super) const MISMATCH: usize = 6;
pub(super) const IDLE: usize = 7;
pub(super) const APPLIED: usize = 8;
pub(super) const FAILURE: usize = 9;
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(super) static FAILED: AtomicBool = AtomicBool::new(false);
static LAST: AtomicU64 = AtomicU64::new(0);
pub(super) static PROBE: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("LARP_FRAME_WARP_PROBE").is_some_and(|v| v == "1"));

pub(super) fn count(which: usize) {
    if *PROBE {
        COUNTS[which].fetch_add(1, Relaxed);
    }
}

pub(super) fn failed(error: &str) {
    count(FAILURE);
    if !FAILED.swap(true, Relaxed) {
        tracing::warn!(
            error,
            "Reflex 2: Late Warp disabled for this run, showing unmodified frames"
        );
    }
}

pub(super) fn applied(
    size: [u32; 2],
    render: [u32; 2],
    format: i32,
    frame: u64,
    age_us: u64,
    turn: [f64; 2],
) {
    static FIRST: Once = Once::new();
    let previous = LAST.swap(frame, Relaxed);
    FIRST.call_once(|| {
        tracing::info!(
            frame,
            ?size,
            ?render,
            format,
            age_us,
            ?turn,
            "Reflex 2: first native Late Warp evaluation, UI composed separately"
        );
    });
    if previous != frame && super::proof(frame) {
        tracing::info!(
            frame,
            ?size,
            ?render,
            age_us,
            ?turn,
            "Reflex 2: matched pair requested"
        );
    }
    count(APPLIED);
}

pub(super) fn reset() {
    LAST.store(0, Relaxed);
}

pub(super) fn status() -> &'static str {
    let last = LAST.load(Relaxed);
    if !super::enabled() {
        "Frame Warp is off."
    } else if FAILED.load(Relaxed) {
        "Late Warp unavailable. See log."
    } else if super::super::asked() > 0 && !super::native_generator() {
        "Frame Warp needs the native DLSS presenter while generating frames."
    } else if super::super::asked() > 0 && super::super::generated_each() == 0 {
        "Frame Warp waiting for native DLSS frame generation."
    } else if !crate::reflex::low_latency_active() {
        "Frame Warp requires Reflex On or Boost."
    } else if last > 0 && crate::queue::presented().saturating_sub(last) <= 180 {
        if super::super::generated_each() > 0 {
            "Frame Warp active with native DLSS frame generation."
        } else {
            "Frame Warp applied during a recent turn."
        }
    } else {
        "Frame Warp waiting for gameplay and fresh camera input."
    }
}

pub(super) fn report(frame: u64) {
    if !*PROBE || !frame.is_multiple_of(180) {
        return;
    }
    let [
        recorded,
        reset,
        bad_camera,
        bad_depth,
        blocked,
        rejected,
        mismatch,
        idle,
        applied,
        failed,
    ] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let (corrected_generated, corrected_kept) = super::combined::counts();
    tracing::info!(
        frame,
        corrected_generated,
        corrected_kept,
        recorded,
        reset,
        bad_camera,
        bad_depth,
        blocked,
        rejected,
        mismatch,
        idle,
        applied,
        failed,
        "Reflex 2: frame summary"
    );
}
