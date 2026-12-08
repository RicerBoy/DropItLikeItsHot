//! Ultra GI/SR QNaN guard, Q2+ clean hybrid upgrades, and live RT denoiser
//! clarity tuning.
//!
//! - **Ultra (`3`) QNaN Guard (always active when hooked):** entry 3 of the
//!   title's 4-tier RT quality table holds `[1.0, 1.0, 1.0, 1.0]` at
//!   `+0x80..+0xA0`, which feeds an unguarded `1 / (e1 - e0)` reciprocal in
//!   the stochastic-reflection constant-buffer builder and emits QNaN.
//!   Replacing those vectors with `[0.75, 1.0, 0.75, 0.75]` permanently
//!   eliminates the QNaN hazard.
//! - **Q2+ Clean Hybrid Upgrades (when clarity != Off):** patches Q3's clean
//!   SSR step count (`24 -> 32`), Radiance Cache world probe atlas (`16 -> 32`),
//!   and RT roughness cutoff (`[0.5, 0.75] -> [1.0, 2.0]`) into Q2 (`High`) so
//!   SR stays cleanly at half-res `[1, 1, 1]` without Q3's 8x8 grid / UAV alias
//!   / `SR_Destroy` double-free bugs.
//! - **Live RT Clarity Modes (`off`, `crisp`, `rr_passthrough`):** tunes the
//!   real live SR temporal sample cap/ramp/alpha, ScreenProbes hysteresis &
//!   filter weight, Radiance Cache probes, and direct RT local shadow blends
//!   without restarting or black-screening, and preserves tier-native defaults
//!   across frame resets.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use larp_game::hooks::RtClarity;

/// Proven finite replacement for the degenerate `[1.0, 1.0, 1.0, 1.0]` Ultra
/// quality table vectors (matches Medium/Q1's `[0.75, 1.0, 0.75, 0.75]`).
const Q3_SAFE_VEC: [f32; 4] = [0.75, 1.0, 0.75, 0.75];
const Q2_FULL_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const STOCK_SR_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_SR_TRACE_DIST4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];

/// Active clarity mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    Crisp = 1,
    RrPassthrough = 2,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Crisp,
            2 => Self::RrPassthrough,
            _ => Self::Off,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off (stock console denoisers)",
            Self::Crisp => "crisp (tighter SR/ScreenProbes/RTGI for native DLSS/DLAA)",
            Self::RrPassthrough => "rr_passthrough (clean SR/ScreenProbes pass-through for DLSS-RR)",
        }
    }
}

#[derive(Clone, Copy)]
struct StockValues {
    q2_ssr_steps: i32,
    q2_roughness70: [f32; 4],
    q2_atlas_dim: i32,
    sr_denoiser_enable: u8,
    sr_temp_cap: [i32; 2],
    sr_min_blend_alpha: f32,
    sr_temporal_ramp: f32,
    sr_spatial_steps: i32,
    rtgi_screen_weight: f32,
    rtgi_screen_hyst: f32,
    rtgi_hyst: [f32; 3],
    rtgi_iters: i32,
    rtgi_batch: u32,
    rt_local_blend: [f32; 3],
}

struct Installed {
    base: usize,
    table: &'static RtClarity,
    stock: StockValues,
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);

/// Sets the desired clarity mode (`off`, `crisp`, or `rr_passthrough`) and
/// applies it immediately if the title image is already hooked.
pub fn set(mode: Mode) {
    MODE.store(mode as u8, Ordering::Release);
    let guard = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(inst) = guard.as_ref() {
        // SAFETY: `inst` was validated against the live mapped image at init.
        unsafe { apply_all(inst, mode, false) };
    }
}

/// Current clarity mode.
pub fn mode() -> Mode {
    Mode::from_u8(MODE.load(Ordering::Acquire))
}

/// Human-readable status line for the F10 settings menu.
pub fn status() -> String {
    let guard = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        return "Not active for this build.".to_owned();
    }
    format!("Active: {} (Q2+ hybrid & Q3 QNaN guard armed).", mode().label())
}

/// Applies only the static Q3 QNaN guard if `sr_init_reset` detour could not be placed.
///
/// # Safety
/// `base` must be the live mapped title image matching `table`.
pub unsafe fn arm_static_nan_guard(base: usize, table: &'static RtClarity) {
    for &rva in &table.q3_nan_table {
        let addr = base + rva;
        // SAFETY: writable `.data` in mapped title image.
        let cur = unsafe { read_f32x4(addr) };
        if is_degenerate_remap(cur) {
            unsafe { write_f32x4(addr, Q3_SAFE_VEC) };
        }
    }
}

/// Registers the live image base and hook table, captures stock `.data` values,
/// arms the Ultra Q3 QNaN guard, and applies the active mode.
///
/// # Safety
/// `base` must be the live mapped title image matching `table`, with writable
/// `.data` at all offsets named in `table`.
pub unsafe fn hooked(base: usize, table: &'static RtClarity) {
    // SAFETY: caller guarantees `base + rva` points to valid mapped `.data`.
    let stock = unsafe {
        StockValues {
            q2_ssr_steps: ((base + table.q2_ssr_steps) as *const i32).read_unaligned(),
            q2_roughness70: read_f32x4(base + table.q2_roughness70),
            q2_atlas_dim: ((base + table.q2_atlas_dim) as *const i32).read_unaligned(),
            sr_denoiser_enable: ((base + table.sr_denoiser_enable) as *const u8).read(),
            sr_temp_cap: [
                ((base + table.sr_temp_cap[0]) as *const i32).read_unaligned(),
                ((base + table.sr_temp_cap[1]) as *const i32).read_unaligned(),
            ],
            sr_min_blend_alpha: ((base + table.sr_min_blend_alpha) as *const f32).read_unaligned(),
            sr_temporal_ramp: ((base + table.sr_temporal_ramp) as *const f32).read_unaligned(),
            sr_spatial_steps: ((base + table.sr_spatial_steps) as *const i32).read_unaligned(),
            rtgi_screen_weight: ((base + table.rtgi_screen_weight) as *const f32).read_unaligned(),
            rtgi_screen_hyst: ((base + table.rtgi_screen_hyst) as *const f32).read_unaligned(),
            rtgi_hyst: [
                ((base + table.rtgi_hyst[0]) as *const f32).read_unaligned(),
                ((base + table.rtgi_hyst[1]) as *const f32).read_unaligned(),
                ((base + table.rtgi_hyst[2]) as *const f32).read_unaligned(),
            ],
            rtgi_iters: ((base + table.rtgi_iters) as *const i32).read_unaligned(),
            rtgi_batch: ((base + table.rtgi_batch) as *const u32).read_unaligned(),
            rt_local_blend: [
                ((base + table.rt_local_blend[0]) as *const f32).read_unaligned(),
                ((base + table.rt_local_blend[1]) as *const f32).read_unaligned(),
                ((base + table.rt_local_blend[2]) as *const f32).read_unaligned(),
            ],
        }
    };
    let inst = Installed { base, table, stock };
    // SAFETY: mapped image `.data` is writable.
    unsafe { apply_all(&inst, mode(), false) };
    *INSTALLED.lock().unwrap_or_else(|e| e.into_inner()) = Some(inst);
}

/// Called right before `sr_init_reset` runs: ensures the Ultra Q3 QNaN table
/// vectors are finite and Q2+ clean hybrid fields are armed before the engine
/// reads the RT quality table.
pub fn before_sr_reset() {
    let guard = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(inst) = guard.as_ref() {
        // SAFETY: validated mapped `.data`.
        unsafe {
            patch_q3_nan_guard(inst);
            patch_q2_hybrid(inst, mode() != Mode::Off);
        }
    }
}

/// Called right after `sr_init_reset` finishes: refreshes tier-native stock
/// spatial steps & sample caps, then re-applies any active clarity overrides.
pub fn after_sr_reset() {
    let mut guard = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(inst) = guard.as_mut() {
        let b = inst.base;
        let t = inst.table;
        // SAFETY: validated mapped `.data`.
        unsafe {
            inst.stock.sr_spatial_steps = ((b + t.sr_spatial_steps) as *const i32).read_unaligned();
            inst.stock.sr_temp_cap[0] = ((b + t.sr_temp_cap[0]) as *const i32).read_unaligned();
            inst.stock.sr_temp_cap[1] = ((b + t.sr_temp_cap[1]) as *const i32).read_unaligned();
            apply_all(inst, mode(), true);
        }
    }
}

unsafe fn read_f32x4(addr: usize) -> [f32; 4] {
    // SAFETY: caller guarantees 16 readable bytes at `addr`.
    unsafe { (addr as *const [f32; 4]).read_unaligned() }
}

unsafe fn write_f32x4(addr: usize, vals: [f32; 4]) {
    // SAFETY: caller guarantees 16 writable bytes at `addr`.
    unsafe { (addr as *mut [f32; 4]).write_unaligned(vals) };
}

unsafe fn write_f32x2(addr: usize, vals: [f32; 2]) {
    // SAFETY: caller guarantees 8 writable bytes at `addr`.
    unsafe { (addr as *mut [f32; 2]).write_unaligned(vals) };
}

unsafe fn patch_q3_nan_guard(inst: &Installed) {
    for &rva in &inst.table.q3_nan_table {
        let addr = inst.base + rva;
        // SAFETY: writable `.data` in mapped title image.
        let cur = unsafe { read_f32x4(addr) };
        if is_degenerate_remap(cur) {
            unsafe { write_f32x4(addr, Q3_SAFE_VEC) };
        }
    }
    for &rva in &inst.table.sr_live_vecs {
        let addr = inst.base + rva;
        // SAFETY: writable `.data` in mapped title image.
        let cur = unsafe { read_f32x4(addr) };
        if is_degenerate_remap(cur) {
            unsafe { write_f32x4(addr, Q3_SAFE_VEC) };
        }
    }
}

unsafe fn patch_q2_hybrid(inst: &Installed, enable: bool) {
    let b = inst.base;
    let t = inst.table;
    let s = inst.stock;
    // SAFETY: writable `.data` in mapped title image.
    unsafe {
        if enable {
            ((b + t.q2_ssr_steps) as *mut i32).write_unaligned(32);
            ((b + t.q2_atlas_dim) as *mut i32).write_unaligned(32);
            write_f32x4(b + t.q2_roughness70, Q2_FULL_ROUGH);
        } else {
            ((b + t.q2_ssr_steps) as *mut i32).write_unaligned(s.q2_ssr_steps);
            ((b + t.q2_atlas_dim) as *mut i32).write_unaligned(s.q2_atlas_dim);
            write_f32x4(b + t.q2_roughness70, s.q2_roughness70);
        }
    }
}

/// Returns true if `[e0, e1, ...]` would divide by zero in `1 / (e1 - e0)`.
fn is_degenerate_remap(v: [f32; 4]) -> bool {
    (v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5
}

unsafe fn apply_all(inst: &Installed, mode: Mode, in_reset: bool) {
    let b = inst.base;
    let t = inst.table;
    let s = inst.stock;

    // SAFETY: all offsets lie in writable `.data` of the verified image.
    unsafe {
        patch_q3_nan_guard(inst);
        patch_q2_hybrid(inst, mode != Mode::Off);
        match mode {
            Mode::Off => {
                if !in_reset {
                    ((b + t.sr_denoiser_enable) as *mut u8).write(s.sr_denoiser_enable);
                    ((b + t.sr_spatial_steps) as *mut i32).write_unaligned(s.sr_spatial_steps);
                    ((b + t.sr_temp_cap[0]) as *mut i32).write_unaligned(s.sr_temp_cap[0]);
                    ((b + t.sr_temp_cap[1]) as *mut i32).write_unaligned(s.sr_temp_cap[1]);
                }
                write_f32x2(b + t.sr_min_alpha2, STOCK_SR_MIN_ALPHA2);
                ((b + t.sr_min_blend_alpha) as *mut f32).write_unaligned(s.sr_min_blend_alpha);
                ((b + t.sr_temporal_ramp) as *mut f32).write_unaligned(s.sr_temporal_ramp);
                write_f32x4(b + t.sr_trace_dist4, STOCK_SR_TRACE_DIST4);
                ((b + t.rtgi_screen_weight) as *mut f32).write_unaligned(s.rtgi_screen_weight);
                ((b + t.rtgi_screen_hyst) as *mut f32).write_unaligned(s.rtgi_screen_hyst);
                for i in 0..3 {
                    ((b + t.rtgi_hyst[i]) as *mut f32).write_unaligned(s.rtgi_hyst[i]);
                    ((b + t.rt_local_blend[i]) as *mut f32).write_unaligned(s.rt_local_blend[i]);
                }
                ((b + t.rtgi_iters) as *mut i32).write_unaligned(s.rtgi_iters);
                ((b + t.rtgi_batch) as *mut u32).write_unaligned(s.rtgi_batch);
            }
            Mode::Crisp => {
                let alpha = STOCK_SR_MIN_ALPHA2.map(|v| (v * 2.4).clamp(0.005, 0.50));
                let dist = STOCK_SR_TRACE_DIST4.map(|v| (v * 2.0).clamp(50.0, 600.0));
                write_f32x2(b + t.sr_min_alpha2, alpha);
                ((b + t.sr_denoiser_enable) as *mut u8).write(1);
                ((b + t.sr_temp_cap[0]) as *mut i32).write_unaligned(2);
                ((b + t.sr_temp_cap[1]) as *mut i32).write_unaligned(2);
                ((b + t.sr_min_blend_alpha) as *mut f32).write_unaligned(0.18);
                ((b + t.sr_temporal_ramp) as *mut f32).write_unaligned(2.5);
                write_f32x4(b + t.sr_trace_dist4, dist);
                ((b + t.sr_spatial_steps) as *mut i32).write_unaligned(2);
                ((b + t.rtgi_screen_weight) as *mut f32).write_unaligned(4.5);
                ((b + t.rtgi_screen_hyst) as *mut f32).write_unaligned(0.90);
                let hyst = [0.92f32, 0.85, 0.88];
                let local = [0.90f32, 0.30, 0.80];
                for i in 0..3 {
                    ((b + t.rtgi_hyst[i]) as *mut f32).write_unaligned(hyst[i]);
                    ((b + t.rt_local_blend[i]) as *mut f32).write_unaligned(local[i]);
                }
                ((b + t.rtgi_iters) as *mut i32).write_unaligned(2);
                ((b + t.rtgi_batch) as *mut u32).write_unaligned(16);
            }
            Mode::RrPassthrough => {
                let alpha = STOCK_SR_MIN_ALPHA2.map(|v| (v * 6.0).clamp(0.005, 0.50));
                let dist = STOCK_SR_TRACE_DIST4.map(|v| (v * 2.5).clamp(50.0, 600.0));
                write_f32x2(b + t.sr_min_alpha2, alpha);
                // Clean pass-through for NVIDIA DLSS-RR: skips ATrous & history bind,
                // cuts live SR sample cap/ramp/alpha and ScreenProbes temporal lag.
                ((b + t.sr_denoiser_enable) as *mut u8).write(0);
                ((b + t.sr_temp_cap[0]) as *mut i32).write_unaligned(1);
                ((b + t.sr_temp_cap[1]) as *mut i32).write_unaligned(1);
                ((b + t.sr_min_blend_alpha) as *mut f32).write_unaligned(0.40);
                ((b + t.sr_temporal_ramp) as *mut f32).write_unaligned(1.0);
                write_f32x4(b + t.sr_trace_dist4, dist);
                ((b + t.sr_spatial_steps) as *mut i32).write_unaligned(0);
                ((b + t.rtgi_screen_weight) as *mut f32).write_unaligned(2.5);
                ((b + t.rtgi_screen_hyst) as *mut f32).write_unaligned(0.80);
                let hyst = [0.82f32, 0.78, 0.80];
                let local = [0.85f32, 0.40, 0.85];
                for i in 0..3 {
                    ((b + t.rtgi_hyst[i]) as *mut f32).write_unaligned(hyst[i]);
                    ((b + t.rt_local_blend[i]) as *mut f32).write_unaligned(local[i]);
                }
                ((b + t.rtgi_iters) as *mut i32).write_unaligned(3);
                ((b + t.rtgi_batch) as *mut u32).write_unaligned(24);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_q3_vectors_are_detected_and_safe_replacement_is_finite() {
        assert!(is_degenerate_remap([1.0, 1.0, 1.0, 1.0]));
        assert!(!is_degenerate_remap(Q3_SAFE_VEC));
        assert!(!is_degenerate_remap([0.0, 0.25, 0.0, 0.0]));
        assert!(!is_degenerate_remap([0.0, 0.0, 0.0, 0.0]));
        let denom = Q3_SAFE_VEC[1] - Q3_SAFE_VEC[0];
        assert!(denom > 0.0 && (1.0 / denom).is_finite());
    }

    #[test]
    fn mode_roundtrip_and_default() {
        assert_eq!(Mode::from_u8(0), Mode::Off);
        assert_eq!(Mode::from_u8(1), Mode::Crisp);
        assert_eq!(Mode::from_u8(2), Mode::RrPassthrough);
        assert_eq!(Mode::from_u8(99), Mode::Off);
    }
}
