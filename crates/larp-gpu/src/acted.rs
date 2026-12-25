//! What a switch under test did: one line each (target `acted`, which the minimal log keeps once
//! the world runs, `larp_core::logging::KEPT_IN_WORLD`), every 30 s, only with its switch on, so
//! a run proves its switch acted (or shows it did not) without `LARP_LOG=full`. Counts since the
//! start of the process: a precompiled cache translates nothing in the run (the precompile's own
//! line, [`precompile_lines`], counts there; the cache's key carries the switch).
//!
//! - `LARP_SPREAD_SERIAL`: stretches of one thread's work spread over the group, and stretches
//!   with a one-thread store left as they were.
//! - `LARP_LIST_WORDS_EARLY`: programs whose table list reads moved to the entry block, the
//!   reads moved, the arithmetic of their places moved with them.
//! - `LARP_F16_ALU_NATIVE`: programs with native 16-bit float operations, the operations made
//!   native, the candidates left in f32.
//! - `LARP_CONST_ROOT_HOST_BOUNDS`: programs whose root constant buffers are read unbounded, the
//!   rows and dwords read so; at the binds, the views checked, those short of what the program
//!   reads (run through its bounded form), the dispatches refused (no bounded form made).
//! - `LARP_WAVE64_LEAN`: lane-pair programs it changed, the fences it left out, the first-lane
//!   reads of a lone lane.
//! - `LARP_LAMP_BYTE_DECODE`: programs whose lamp shadow atlas byte reads were decoded, the
//!   reads decoded.
//! - `LARP_COMPOSITE_LEAN`: composite programs translated with root constant buffers, their
//!   views; at the draws, the views bound at their bytes and at zeros.
//! - `LARP_GFX_ROOTS_TARGETED`: (a) composites whose root constant buffers read with no bound and
//!   their rows; (b) lighting programs with root constant buffers, their views, those read with
//!   no bound; at the draws: checked, short (drawn bounded), refused.
//! - `LARP_RQ_DEAD_LDS`: ray-query programs that lost the LDS nothing reads, the bytes a group
//!   (summed over them), the writes removed.
//! - `LARP_0A5E_FIX`: hair shadow mask programs translated without early list reads.
//! - `LARP_LMB_BUDGET_AT_CLOSE`: list recordings that found their indirect budget zeroed by
//!   the last run's close (no zeroing recorded), budgets zeroed at a close, and recordings that
//!   zeroed it before their first clamp as before.
//! - `LARP_FINITE_GUARDS2`: programs it let the legacy multiply analysis into, the products the
//!   lowering made plain there, the guards the pass left out or narrowed there.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Lines every this many calls of [`line`] (the meter's 5 s windows).
const EVERY: u64 = 6;

static CALLS: AtomicU64 = AtomicU64::new(0);

/// The lines' text, `None` for a switch that is off.
fn texts() -> [Option<String>; 12] {
    [
        larp_shader::emit::f16_alu_native_counts().map(|[programs, ops, left]| {
            format!(
                "LARP_F16_ALU_NATIVE=1: this process's translations made {ops} 16-bit float sums, differences and \
                 products native in {programs} programs, left {left} in f32 (toward-zero rounding, an output multiplier{})",
                if larp_shader::emit::host_native16() { "" } else { "; this card has no native 16-bit operations" }
            )
        }),
        larp_shader::emit::const_root_host_bounds_counts().map(|[programs, rows, dwords]| {
            let [checked, short, dropped] = crate::constroots::bounds_counts();
            format!(
                "LARP_CONST_ROOT_HOST_BOUNDS=1: this process's translations read {rows} root constant rows unclamped \
                 ({dwords} dwords with no select) in {programs} programs; binds checked {checked}, short views run \
                 bounded {short}, dispatches refused {dropped}"
            )
        }),
        larp_shader::emit::spread_serial_counts().map(|[spread, left]| {
            format!(
                "LARP_SPREAD_SERIAL=1: this process's translations spread {spread} stretches of one thread's work over \
                 the group, left {left} with a one-thread store as they were"
            )
        }),
        larp_shader::emit::list_words_counts().map(|[programs, reads, arithmetic]| {
            format!(
                "LARP_LIST_WORDS_EARLY=1: this process's translations moved {reads} table list reads (and {arithmetic} \
                 instructions of their places) to the entry block in {programs} programs"
            )
        }),
        larp_shader::emit::wave64_lean_counts().map(|[programs, fences, reads]| {
            format!(
                "LARP_WAVE64_LEAN=1: this process's lane-pair translations changed {programs} programs: {fences} group \
                 memory fences left out, {reads} first-lane reads of a lone lane"
            )
        }),
        larp_shader::emit::lamp_byte_counts().map(|[programs, reads]| {
            format!(
                "LARP_LAMP_BYTE_DECODE=1: this process's translations decoded {reads} lamp shadow atlas byte reads \
                 in {programs} lighting programs"
            )
        }),
        larp_shader::emit::composite_lean_counts().map(|[programs, views]| {
            let [bytes, zeros] = crate::constroots::draw_counts();
            format!(
                "LARP_COMPOSITE_LEAN=1: this process's translations read {views} constant views through root constant \
                 buffers in {programs} composite programs; draws bound such views at their bytes {bytes}, at zeros {zeros}"
            )
        }),
        larp_shader::emit::gfx_roots_targeted_counts().map(|[composites, rows, lighting, views, unbounded]| {
            let [checked, short, refused] = crate::constroots::draw_bounds_counts();
            let [bytes, zeros] = crate::constroots::draw_counts();
            format!(
                "LARP_GFX_ROOTS_TARGETED=1: this process's translations: (a) {composites} composites read {rows} root \
                 constant rows unclamped; (b) {lighting} lighting programs read {views} constant views through root \
                 constant buffers ({unbounded} unclamped); draws checked {checked}, short views drawn bounded {short}, \
                 refused {refused}; draws' views bound at their bytes {bytes}, at zeros {zeros}"
            )
        }),
        larp_shader::emit::rq_dead_lds_counts().map(|[programs, bytes, writes]| {
            format!(
                "LARP_RQ_DEAD_LDS=1: this process's translations left out the LDS of {programs} ray-query programs \
                 ({bytes} bytes a group in all, {writes} writes nothing read)"
            )
        }),
        larp_shader::emit::hair_only_fix_counts().map(|n| {
            format!("LARP_0A5E_FIX=1: this process's translations made {n} hair shadow mask programs without early list reads")
        }),
        larp_shader::emit::finite_guards2_counts().map(|[programs, plain, guards]| {
            format!(
                "LARP_FINITE_GUARDS2=1: this process's translations let the legacy multiply analysis into {programs} \
                 programs a speed rule lifts the clean-up hold of: {plain} products made plain by the lowering, {guards} \
                 guards left out or narrowed by the pass"
            )
        }),
        crate::budgetclose::counts().map(|[primed, closed, begun]| {
            format!(
                "LARP_LMB_BUDGET_AT_CLOSE=1: {primed} list recordings found their indirect budget zeroed by the \
                 last run's close (no zeroing recorded), {closed} budgets zeroed at a close, {begun} zeroed before \
                 the first clamp as before"
            )
        }),
    ]
}

/// From the meter's 5 s window: the lines, every [`EVERY`]th call.
pub(crate) fn line() {
    if !CALLS.fetch_add(1, Relaxed).is_multiple_of(EVERY) {
        return;
    }
    for text in texts().into_iter().flatten() {
        tracing::info!(target: "acted", "acted: {text} (a precompiled cache's pipelines carry it by its key; the precompile's line counts them)");
    }
}

/// At a precompile's end: the same counts, of its translations.
pub(crate) fn precompile_lines() {
    for text in texts().into_iter().flatten() {
        eprintln!("precompile: {text}");
    }
}
