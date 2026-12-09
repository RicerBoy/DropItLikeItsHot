//! Ray-tracing tuning of PR #248 (sov87, after github.com/sov87/larp-rt-ultra): every part off
//! until verified here (owner, 2026-12-08: "we need to verify any PR").
//!
//! - **Ultra (Q3) QNaN guard** (`LARP_RT_Q3_NAN_GUARD=1`): entry 3 of the title's 4-tier RT quality
//!   table holds `[1, 1, 1, 1]` at +0x80..+0xA0, which feeds an unguarded `1 / (e1 - e0)` in the
//!   stochastic reflections' constant buffer builder (QNaN). They are made `[0.75, 1, 0.75, 0.75]`
//!   (Medium's) before the title's SR reset reads them, and the live copies too. Players cannot pick
//!   GI Ultra (the settings guard holds it at High), so this matters to a developer's run.
//! - **GI High+** (`gi_high_plus`, `LARP_GI_HIGH_PLUS`): three of Ultra's clean upgrades written into
//!   High's row (SSR steps 24 -> 32, radiance cache atlas 16 -> 32, RT roughness cutoff
//!   `[0.5, 0.75]` -> `[1, 2]`), keeping High's half-resolution reflections.
//! - **RT denoiser clarity** (`rt_clarity`, `LARP_RT_CLARITY`): off, crisp (shorter reflection and
//!   GI history for DLSS/DLAA), rr_passthrough (the title's reflection denoiser off for DLSS Ray
//!   Reconstruction). Live.
//!
//! Every address is checked before anything is written there: the static table values must be the
//! build's own (the values PR #248 and its reference name as stock) at the title's first SR reset,
//! and the three values that reset writes must be ones it writes. A group whose values differ is
//! left alone, with a warning naming the address.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use larp_game::hooks::RtClarity;

/// Medium's finite vector, in place of Ultra's degenerate `[1, 1, 1, 1]`.
const Q3_SAFE_VEC: [f32; 4] = [0.75, 1.0, 0.75, 0.75];
const Q3_STOCK_VEC: [f32; 4] = [1.0; 4];
const Q2_FULL_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];

/// The build's own values (1.0.2.1), as PR #248 and larp-rt-ultra's guide give them.
const STOCK_Q2_SSR_STEPS: i32 = 24;
const STOCK_Q2_ATLAS_DIM: i32 = 16;
const STOCK_Q2_ROUGH: [f32; 4] = [0.5, 0.75, 0.5, 0.5];
const STOCK_SR_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_SR_MIN_BLEND_ALPHA: f32 = 0.05;
const STOCK_SR_TEMPORAL_RAMP: f32 = 8.0;
const STOCK_SR_TRACE_DIST4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];
const STOCK_RTGI_SCREEN_WEIGHT: f32 = 8.0;
const STOCK_RTGI_SCREEN_HYST: f32 = 0.995;
const STOCK_RTGI_HYST: [f32; 3] = [0.995, 0.95, 0.95];
const STOCK_RTGI_ITERS: i32 = 1;
const STOCK_RTGI_BATCH: u32 = 8;
const STOCK_RT_LOCAL_BLEND: [f32; 3] = [1.0, 0.25, 0.75];

/// The clarity mode.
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
            Self::Off => "off",
            Self::Crisp => "crisp",
            Self::RrPassthrough => "rr_passthrough",
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static HIGH_PLUS: AtomicBool = AtomicBool::new(false);
static NAN_GUARD: AtomicBool = AtomicBool::new(false);

/// What the title's three reset-written values were after its last SR reset.
#[derive(Clone, Copy)]
struct ResetStock {
    denoiser: u8,
    temp_cap: [i32; 2],
    spatial_steps: i32,
}

/// Which groups of addresses held what was expected (checked at the first SR reset).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Checked {
    q3: bool,
    q2: bool,
    clarity: bool,
}

struct Installed {
    base: usize,
    table: &'static RtClarity,
    checked: Option<Checked>,
    /// After the last SR reset, if its values were ones it writes.
    reset: Option<ResetStock>,
    /// What is applied now (so Off and High+ off restore only what was changed).
    clarity_applied: Mode,
    high_plus_applied: bool,
    said_reset_odd: bool,
}

static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);

fn installed() -> std::sync::MutexGuard<'static, Option<Installed>> {
    INSTALLED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The clarity mode asked (settings, F10, `LARP_RT_CLARITY`); applied at once where verified.
pub fn set(mode: Mode) {
    MODE.store(mode as u8, Ordering::Release);
    if let Some(inst) = installed().as_mut() {
        // SAFETY: the image `inst` was installed for.
        unsafe { inst.apply_clarity() };
    }
}

/// GI High+ asked (settings, `LARP_GI_HIGH_PLUS`): written into High's row now, read by the title
/// at its next SR reset.
pub fn set_high_plus(on: bool) {
    HIGH_PLUS.store(on, Ordering::Release);
    if let Some(inst) = installed().as_mut() {
        // SAFETY: as above.
        unsafe { inst.apply_high_plus() };
    }
}

pub fn mode() -> Mode {
    Mode::from_u8(MODE.load(Ordering::Acquire))
}

/// Whether anything of this module is asked for: the hook is placed only then.
pub fn asked() -> bool {
    mode() != Mode::Off || HIGH_PLUS.load(Ordering::Acquire) || NAN_GUARD.load(Ordering::Acquire)
}

/// `LARP_RT_Q3_NAN_GUARD=1`, read once at the start.
pub fn read_env() {
    NAN_GUARD.store(larp_core::switch::on("LARP_RT_Q3_NAN_GUARD"), Ordering::Release);
}

/// A line for the F10 menu.
pub fn status() -> String {
    let guard = installed();
    let Some(inst) = guard.as_ref() else {
        return if asked() {
            "Not active: no hook for this build, or its bytes were not the expected ones (see the log).".to_owned()
        } else {
            "Off. The hook is placed at the start only when something here is asked: restart after choosing.".to_owned()
        };
    };
    match inst.checked {
        None => "Hooked; checked at the title's first reflection reset.".to_owned(),
        Some(c) => format!(
            "Clarity {} ({}), GI High+ {} ({}), Ultra QNaN guard {} ({}).",
            inst.clarity_applied.label(),
            if c.clarity { "verified" } else { "refused: values not the build's" },
            if inst.high_plus_applied { "on" } else { "off" },
            if c.q2 { "verified" } else { "refused" },
            if NAN_GUARD.load(Ordering::Acquire) { "on" } else { "off" },
            if c.q3 { "verified" } else { "refused" },
        ),
    }
}

/// Registers the image and its table once `sr_init_reset` is hooked. Nothing is read or written
/// until the title's first SR reset (its statics are set by then).
///
/// # Safety
/// `base` is the mapped title image `table` is for.
pub unsafe fn hooked(base: usize, table: &'static RtClarity) {
    *installed() = Some(Installed {
        base,
        table,
        checked: None,
        reset: None,
        clarity_applied: Mode::Off,
        high_plus_applied: false,
        said_reset_odd: false,
    });
}

/// Before the title's `sr_init_reset`: the first time, the addresses are checked; then the Ultra
/// row's guard and High+ are written before the title reads the table.
pub fn before_sr_reset() {
    if let Some(inst) = installed().as_mut() {
        // SAFETY: the image `inst` was installed for, on the title's reset.
        unsafe {
            if inst.checked.is_none() {
                inst.check();
            }
            inst.guard_q3();
            inst.apply_high_plus();
        }
    }
}

/// After the title's `sr_init_reset`: its reset-written values are taken as the stock ones (if
/// they are values it writes), the live copies guarded, and the clarity mode applied again.
pub fn after_sr_reset() {
    if let Some(inst) = installed().as_mut() {
        // SAFETY: as above.
        unsafe {
            let t = inst.table;
            let r = ResetStock {
                denoiser: inst.get::<u8>(t.sr_denoiser_enable),
                temp_cap: [inst.get::<i32>(t.sr_temp_cap[0]), inst.get::<i32>(t.sr_temp_cap[1])],
                spatial_steps: inst.get::<i32>(t.sr_spatial_steps),
            };
            if reset_values_known(r.denoiser, r.temp_cap, r.spatial_steps) {
                inst.reset = Some(r);
            } else {
                inst.reset = None;
                if !inst.said_reset_odd {
                    inst.said_reset_odd = true;
                    tracing::warn!(
                        denoiser = r.denoiser,
                        temp_cap = ?r.temp_cap,
                        spatial_steps = r.spatial_steps,
                        "rt tuning: the reflection reset's values at title+{:#x}/{:#x}/{:#x}/{:#x} are not ones it writes; \
                         they are left alone",
                        t.sr_denoiser_enable,
                        t.sr_temp_cap[0],
                        t.sr_temp_cap[1],
                        t.sr_spatial_steps
                    );
                }
            }
            inst.guard_live();
            // The reset wrote its own values: what was applied of them is gone.
            let applied = inst.clarity_applied;
            inst.apply_clarity_from(applied, true);
        }
    }
}

/// Whether the reflection reset's three values are ones the title writes (denoiser on; sample
/// caps 2 at Low to High, 16 at Ultra; spatial steps 4 at Low to High, 16 at Ultra).
fn reset_values_known(denoiser: u8, temp_cap: [i32; 2], spatial_steps: i32) -> bool {
    denoiser == 1 && temp_cap[0] == temp_cap[1] && matches!(temp_cap[0], 2 | 16) && matches!(spatial_steps, 4 | 16)
}

/// `[e0, e1, ..]` would divide by zero in `1 / (e1 - e0)`.
fn is_degenerate_remap(v: [f32; 4]) -> bool {
    (v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5
}

/// The clarity mode's values: SR min alpha pair, denoiser, sample caps, min blend alpha, temporal
/// ramp, trace distances, spatial steps, ScreenProbes weight and hysteresis, radiance cache
/// hysteresis, local shadow blends, RTGI iterations and batch (PR #248's `apply_all`).
struct Values {
    min_alpha2: [f32; 2],
    denoiser: u8,
    temp_cap: i32,
    min_blend_alpha: f32,
    temporal_ramp: f32,
    trace_dist4: [f32; 4],
    spatial_steps: i32,
    screen_weight: f32,
    screen_hyst: f32,
    hyst: [f32; 3],
    local: [f32; 3],
    iters: i32,
    batch: u32,
}

fn values(mode: Mode) -> Option<Values> {
    match mode {
        Mode::Off => None,
        Mode::Crisp => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 2.4).clamp(0.005, 0.50)),
            denoiser: 1,
            temp_cap: 2,
            min_blend_alpha: 0.18,
            temporal_ramp: 2.5,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 2.0).clamp(50.0, 600.0)),
            spatial_steps: 2,
            screen_weight: 4.5,
            screen_hyst: 0.90,
            hyst: [0.92, 0.85, 0.88],
            local: [0.90, 0.30, 0.80],
            iters: 2,
            batch: 16,
        }),
        Mode::RrPassthrough => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 6.0).clamp(0.005, 0.50)),
            denoiser: 0,
            temp_cap: 1,
            min_blend_alpha: 0.40,
            temporal_ramp: 1.0,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 2.5).clamp(50.0, 600.0)),
            spatial_steps: 0,
            screen_weight: 2.5,
            screen_hyst: 0.80,
            hyst: [0.82, 0.78, 0.80],
            local: [0.85, 0.40, 0.85],
            iters: 3,
            batch: 24,
        }),
    }
}

impl Installed {
    /// # Safety
    /// `rva` names a value of `T` in the image's data.
    unsafe fn get<T: Copy>(&self, rva: usize) -> T {
        unsafe { ((self.base + rva) as *const T).read_unaligned() }
    }

    /// # Safety
    /// As [`Installed::get`], writable.
    unsafe fn put<T>(&self, rva: usize, v: T) {
        unsafe { ((self.base + rva) as *mut T).write_unaligned(v) }
    }

    /// Checks each group's addresses against the build's own values; logs what differs.
    unsafe fn check(&mut self) {
        let t = self.table;
        let mut odd: Vec<String> = Vec::new();
        let mut same = |what: &str, rva: usize, ok: bool| {
            if !ok {
                odd.push(format!("{what} at title+{rva:#x}"));
            }
            ok
        };
        // SAFETY: the table's addresses in the image's data.
        let c = unsafe {
            // (every address checked, so the log names each that differs)
            let q3 = t.q3_nan_table.map(|rva| same("Ultra row vector", rva, self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC)).iter().all(|&b| b);
            let q2 = [
                same("High row SSR steps", t.q2_ssr_steps, self.get::<i32>(t.q2_ssr_steps) == STOCK_Q2_SSR_STEPS),
                same("High row atlas", t.q2_atlas_dim, self.get::<i32>(t.q2_atlas_dim) == STOCK_Q2_ATLAS_DIM),
                same("High row roughness", t.q2_roughness70, self.get::<[f32; 4]>(t.q2_roughness70) == STOCK_Q2_ROUGH),
            ]
            .iter()
            .all(|&b| b);
            let clarity = [
                same("SR min alpha pair", t.sr_min_alpha2, self.get::<[f32; 2]>(t.sr_min_alpha2) == STOCK_SR_MIN_ALPHA2),
                same("SR min blend alpha", t.sr_min_blend_alpha, self.get::<f32>(t.sr_min_blend_alpha) == STOCK_SR_MIN_BLEND_ALPHA),
                same("SR temporal ramp", t.sr_temporal_ramp, self.get::<f32>(t.sr_temporal_ramp) == STOCK_SR_TEMPORAL_RAMP),
                same("SR trace distances", t.sr_trace_dist4, self.get::<[f32; 4]>(t.sr_trace_dist4) == STOCK_SR_TRACE_DIST4),
                same("ScreenProbes weight", t.rtgi_screen_weight, self.get::<f32>(t.rtgi_screen_weight) == STOCK_RTGI_SCREEN_WEIGHT),
                same("ScreenProbes hysteresis", t.rtgi_screen_hyst, self.get::<f32>(t.rtgi_screen_hyst) == STOCK_RTGI_SCREEN_HYST),
                same("radiance cache hysteresis", t.rtgi_hyst[0], t.rtgi_hyst.map(|r| self.get::<f32>(r)) == STOCK_RTGI_HYST),
                same("RTGI iterations", t.rtgi_iters, self.get::<i32>(t.rtgi_iters) == STOCK_RTGI_ITERS),
                same("RTGI batch", t.rtgi_batch, self.get::<u32>(t.rtgi_batch) == STOCK_RTGI_BATCH),
                same("local shadow blends", t.rt_local_blend[0], t.rt_local_blend.map(|r| self.get::<f32>(r)) == STOCK_RT_LOCAL_BLEND),
            ]
            .iter()
            .all(|&b| b);
            Checked { q3, q2, clarity }
        };
        if odd.is_empty() {
            tracing::info!("rt tuning: every address holds the build's own value (checked at the first reflection reset)");
        } else {
            tracing::warn!(
                "rt tuning: not the build's values: {}; those groups are left alone (q3 guard {}, GI High+ {}, clarity {})",
                odd.join(", "),
                if c.q3 { "ok" } else { "refused" },
                if c.q2 { "ok" } else { "refused" },
                if c.clarity { "ok" } else { "refused" }
            );
        }
        self.checked = Some(c);
    }

    fn ok(&self) -> Checked {
        self.checked.unwrap_or_default()
    }

    unsafe fn guard_q3(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        let mut n = 0;
        for &rva in &self.table.q3_nan_table {
            // SAFETY: checked address of the image's data.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_VEC);
                    n += 1;
                }
            }
        }
        if n > 0 {
            tracing::info!("rt tuning: Ultra row's {n} degenerate vectors made finite (LARP_RT_Q3_NAN_GUARD)");
        }
    }

    /// The live copies the reset made of the Ultra row (only where they would divide by zero).
    unsafe fn guard_live(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        for &rva in &self.table.sr_live_vecs {
            // SAFETY: an address of the image's data, written only where it holds the degenerate vector.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_VEC);
                    tracing::info!("rt tuning: a live reflection vector at title+{rva:#x} made finite (LARP_RT_Q3_NAN_GUARD)");
                }
            }
        }
    }

    unsafe fn apply_high_plus(&mut self) {
        let want = HIGH_PLUS.load(Ordering::Acquire);
        if !self.ok().q2 || want == self.high_plus_applied {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data.
        unsafe {
            if want {
                self.put(t.q2_ssr_steps, 32i32);
                self.put(t.q2_atlas_dim, 32i32);
                self.put(t.q2_roughness70, Q2_FULL_ROUGH);
            } else {
                self.put(t.q2_ssr_steps, STOCK_Q2_SSR_STEPS);
                self.put(t.q2_atlas_dim, STOCK_Q2_ATLAS_DIM);
                self.put(t.q2_roughness70, STOCK_Q2_ROUGH);
            }
        }
        self.high_plus_applied = want;
        tracing::info!("rt tuning: GI High+ {} (High's row; taken at the title's next reflection reset)", if want { "on" } else { "off" });
    }

    unsafe fn apply_clarity(&mut self) {
        let was = self.clarity_applied;
        // SAFETY: as the caller's.
        unsafe { self.apply_clarity_from(was, false) };
    }

    /// Applies the mode asked, from `was` (the mode whose values stand; after a reset its
    /// reset-written ones are the title's again).
    unsafe fn apply_clarity_from(&mut self, was: Mode, after_reset: bool) {
        let want = mode();
        let ok = self.ok();
        if !ok.clarity || (want == was && !after_reset) || (want == Mode::Off && was == Mode::Off) {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data (the reset-written three only when the
        // reset's values were ones it writes).
        unsafe {
            match values(want) {
                Some(v) => {
                    self.put(t.sr_min_alpha2, v.min_alpha2);
                    self.put(t.sr_min_blend_alpha, v.min_blend_alpha);
                    self.put(t.sr_temporal_ramp, v.temporal_ramp);
                    self.put(t.sr_trace_dist4, v.trace_dist4);
                    self.put(t.rtgi_screen_weight, v.screen_weight);
                    self.put(t.rtgi_screen_hyst, v.screen_hyst);
                    for i in 0..3 {
                        self.put(t.rtgi_hyst[i], v.hyst[i]);
                        self.put(t.rt_local_blend[i], v.local[i]);
                    }
                    self.put(t.rtgi_iters, v.iters);
                    self.put(t.rtgi_batch, v.batch);
                    if self.reset.is_some() {
                        self.put(t.sr_denoiser_enable, v.denoiser);
                        self.put(t.sr_temp_cap[0], v.temp_cap);
                        self.put(t.sr_temp_cap[1], v.temp_cap);
                        self.put(t.sr_spatial_steps, v.spatial_steps);
                    }
                }
                None => {
                    self.put(t.sr_min_alpha2, STOCK_SR_MIN_ALPHA2);
                    self.put(t.sr_min_blend_alpha, STOCK_SR_MIN_BLEND_ALPHA);
                    self.put(t.sr_temporal_ramp, STOCK_SR_TEMPORAL_RAMP);
                    self.put(t.sr_trace_dist4, STOCK_SR_TRACE_DIST4);
                    self.put(t.rtgi_screen_weight, STOCK_RTGI_SCREEN_WEIGHT);
                    self.put(t.rtgi_screen_hyst, STOCK_RTGI_SCREEN_HYST);
                    for i in 0..3 {
                        self.put(t.rtgi_hyst[i], STOCK_RTGI_HYST[i]);
                        self.put(t.rt_local_blend[i], STOCK_RT_LOCAL_BLEND[i]);
                    }
                    self.put(t.rtgi_iters, STOCK_RTGI_ITERS);
                    self.put(t.rtgi_batch, STOCK_RTGI_BATCH);
                    // After a reset the title's own stand already.
                    if let (Some(r), false) = (self.reset, after_reset) {
                        self.put(t.sr_denoiser_enable, r.denoiser);
                        self.put(t.sr_temp_cap[0], r.temp_cap[0]);
                        self.put(t.sr_temp_cap[1], r.temp_cap[1]);
                        self.put(t.sr_spatial_steps, r.spatial_steps);
                    }
                }
            }
        }
        self.clarity_applied = want;
        if want != was {
            tracing::info!("rt tuning: denoiser clarity {} (was {})", want.label(), was.label());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_q3_vectors_are_detected_and_safe_replacement_is_finite() {
        assert!(is_degenerate_remap(Q3_STOCK_VEC));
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

    #[test]
    fn only_values_the_reset_writes_are_known() {
        assert!(reset_values_known(1, [2, 2], 4)); // Low to High
        assert!(reset_values_known(1, [16, 16], 16)); // Ultra
        assert!(!reset_values_known(0, [2, 2], 4)); // the denoiser off: not the title's
        assert!(!reset_values_known(1, [2, 16], 4));
        assert!(!reset_values_known(1, [0, 0], 4));
        assert!(!reset_values_known(1, [2, 2], 0));
    }

    #[test]
    fn the_modes_values_are_pr_248s() {
        assert!(values(Mode::Off).is_none());
        let c = values(Mode::Crisp).unwrap();
        assert_eq!(c.trace_dist4, [150.0, 300.0, 150.0, 150.0]);
        assert!((c.min_alpha2[0] - 0.06).abs() < 1e-6 && (c.min_alpha2[1] - 0.12).abs() < 1e-6);
        assert_eq!((c.denoiser, c.temp_cap, c.spatial_steps), (1, 2, 2));
        let r = values(Mode::RrPassthrough).unwrap();
        assert_eq!(r.trace_dist4, [187.5, 375.0, 187.5, 187.5]);
        assert!((r.min_alpha2[0] - 0.15).abs() < 1e-6 && (r.min_alpha2[1] - 0.30).abs() < 1e-6);
        assert_eq!((r.denoiser, r.temp_cap, r.spatial_steps), (0, 1, 0));
    }

    /// The whole cycle on a fake image: refused groups are never written, verified ones are
    /// restored to the build's values.
    #[test]
    fn checked_groups_only_and_restored() {
        static TABLE: RtClarity = RtClarity {
            sr_init_reset: larp_game::hooks::Function { rva: 0, entry: &[], rip_relative: &[] },
            q2_ssr_steps: 0x00,
            q2_roughness70: 0x10,
            q2_atlas_dim: 0x20,
            q3_nan_table: [0x30, 0x40, 0x50],
            sr_live_vecs: [0x60, 0x70, 0x80],
            sr_min_alpha2: 0x90,
            sr_temp_cap: [0x98, 0x9C],
            sr_denoiser_enable: 0xA0,
            sr_min_blend_alpha: 0xA4,
            sr_temporal_ramp: 0xA8,
            sr_trace_dist4: 0xB0,
            sr_spatial_steps: 0xC0,
            rtgi_screen_weight: 0xC4,
            rtgi_screen_hyst: 0xC8,
            rtgi_hyst: [0xCC, 0xD0, 0xD4],
            rtgi_iters: 0xD8,
            rtgi_batch: 0xDC,
            rt_local_blend: [0xE0, 0xE4, 0xE8],
        };
        let mut mem = vec![0u8; 0x100];
        let base = mem.as_mut_ptr() as usize;
        let put = |rva: usize, bytes: &[u8]| unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + rva) as *mut u8, bytes.len()) };
        let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        put(0x00, &STOCK_Q2_SSR_STEPS.to_le_bytes());
        put(0x10, &f(&STOCK_Q2_ROUGH));
        // The atlas is not the build's: GI High+ is refused.
        put(0x20, &99i32.to_le_bytes());
        for r in [0x30, 0x40, 0x50] {
            put(r, &f(&Q3_STOCK_VEC));
        }
        put(0x90, &f(&STOCK_SR_MIN_ALPHA2));
        put(0x98, &f(&[0.0])); // reset-written: set by the "reset" below
        put(0xA4, &f(&[STOCK_SR_MIN_BLEND_ALPHA, STOCK_SR_TEMPORAL_RAMP]));
        put(0xB0, &f(&STOCK_SR_TRACE_DIST4));
        put(0xC4, &f(&[STOCK_RTGI_SCREEN_WEIGHT, STOCK_RTGI_SCREEN_HYST]));
        put(0xCC, &f(&STOCK_RTGI_HYST));
        put(0xD8, &STOCK_RTGI_ITERS.to_le_bytes());
        put(0xDC, &STOCK_RTGI_BATCH.to_le_bytes());
        put(0xE0, &f(&STOCK_RT_LOCAL_BLEND));
        let mut inst = Installed {
            base,
            table: &TABLE,
            checked: None,
            reset: None,
            clarity_applied: Mode::Off,
            high_plus_applied: false,
            said_reset_odd: false,
        };
        unsafe {
            inst.check();
            assert_eq!(inst.checked, Some(Checked { q3: true, q2: false, clarity: true }));
            // The title's reset writes its own three.
            inst.put(0xA0, 1u8);
            inst.put(0x98, 2i32);
            inst.put(0x9C, 2i32);
            inst.put(0xC0, 4i32);
            inst.reset = Some(ResetStock { denoiser: 1, temp_cap: [2, 2], spatial_steps: 4 });
            HIGH_PLUS.store(true, Ordering::Relaxed);
            inst.apply_high_plus();
            assert_eq!(inst.get::<i32>(0x20), 99, "a refused group is not written");
            assert_eq!(inst.get::<i32>(0x00), STOCK_Q2_SSR_STEPS);
            HIGH_PLUS.store(false, Ordering::Relaxed);
            MODE.store(Mode::RrPassthrough as u8, Ordering::Relaxed);
            inst.apply_clarity();
            assert_eq!(inst.get::<u8>(0xA0), 0);
            assert_eq!(inst.get::<i32>(0xC0), 0);
            assert_eq!(inst.get::<f32>(0xA8), 1.0);
            MODE.store(Mode::Off as u8, Ordering::Relaxed);
            inst.apply_clarity();
            assert_eq!(inst.get::<u8>(0xA0), 1);
            assert_eq!(inst.get::<[i32; 2]>(0x98), [2, 2]);
            assert_eq!(inst.get::<i32>(0xC0), 4);
            assert_eq!(inst.get::<f32>(0xA8), STOCK_SR_TEMPORAL_RAMP);
            assert_eq!(inst.get::<[f32; 4]>(0xB0), STOCK_SR_TRACE_DIST4);
            assert_eq!(inst.get::<[f32; 3]>(0xE0), STOCK_RT_LOCAL_BLEND);
        }
        drop(mem);
    }
}
