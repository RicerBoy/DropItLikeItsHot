//! Ray-tracing tuning — Ultra RT 2.0 (sov87, after github.com/sov87/larp-rt-ultra; succeeds
//! PR #248): every part off by default until verified here.
//!
//! - **Ultra (Q3) full-res safety & clean reflections** (`LARP_RT_Q3_NAN_GUARD=1`, or implied by
//!   `LARP_GI_ULTRA_PROBES`):
//!   - Guards all five degenerate `[1, 1, 1, 1]` vectors in entry 3 of the title's 4-tier RT
//!     quality table (`+0x60/+0x70` -> `[1, 2, 1, 1]`; `+0x80..+0xA0` -> High's `[0, 0.25, 0, 0]`)
//!     and their live copies so `1 / (e1 - e0)` never divides by zero.
//!   - Syncs `sr_upscale_mode` (`byte_146B4DF58`: `0` when active GI == 3, `1` when <= 2) so Q3
//!     runs the engine's native full-res direct SR path instead of feeding full-res buffers into
//!     the half-res 2x upscaler (root cause of Q3's 8x8 neon blue/purple dot grid).
//!   - Arms Q3-gated indirect dispatch splitting (`larp_gpu::set_q3_indirect_split`) only while
//!     active GI == 3 so Q0-Q2 pays zero extra indirect clamps or GPU barriers.
//!   - Clears aliased Q3 tile buffer/view pointers (`E640 == E680`, `E660 == E6A0`) before
//!     `sr_destroy` frees them, preventing double-free crashes on reset/exit without breaking
//!     `CS_Tiling_Generate_Opaque`.
//! - **Decoupled Q3 ScreenProbes density** (`LARP_GI_ULTRA_PROBES=32|16|8`, off by default):
//!   decouples Q3's 8 px ScreenProbes (`16x` probe tiles vs High's 32 px; ~21 base fps on RTX 5090
//!   at 4K DLSS Balanced) from Q3's Full-Res reflections, resetting the sticky `rtgi_probe_clamp`
//!   (`0x6B4_DC88`) before re-init.
//! - **GI High+** (`gi_high_plus`, `LARP_GI_HIGH_PLUS`): two of Ultra's clean upgrades written into
//!   High's row (SSR steps 24 -> 32, radiance cache atlas 16 -> 32), preserving High's half-res
//!   reflections and stock roughness cutoff `[0.5, 0.75, 0.5, 0.5]` (v1.0's roughness override
//!   triggered bright 16x16 squares on glossy surfaces in High's half-res SR upscaler).
//! - **RT denoiser clarity** (`rt_clarity`, `LARP_RT_CLARITY`): `off`, `crisp` (recommended for
//!   both DLSS-SR and DLSS-RR: 2-pass spatial pre-filter, shorter reflection/GI history, 1.5x
//!   trace distance, balanced `1x12` RTGI probe budget, stock local shadow blends), `rr_passthrough`
//!   (experimental raw 1-spp SR denoiser bypass, without v1.0's 9x `3x24` RTGI ray spike). Live,
//!   and re-enforced lock-free in `sr_frame_update` so timecycle ticks cannot silently revert it.
//!
//! Every address is checked before anything is written there: the static table values must be the
//! build's own at the title's first SR reset, and the three values that reset writes must be ones
//! it writes. A group whose values differ is left alone, with a warning naming the address.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicUsize, Ordering};

use larp_game::hooks::RtClarity;

/// Proven finite replacements for Ultra's degenerate `[1, 1, 1, 1]` table vectors.
const Q3_SAFE_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const Q3_SAFE_REMAP_Q2: [f32; 4] = [0.0, 0.25, 0.0, 0.0];
const Q3_STOCK_VEC: [f32; 4] = [1.0; 4];

/// The build's own values (1.0.2.1), verified from the title image's `.data`.
const STOCK_Q2_SSR_STEPS: i32 = 24;
const STOCK_Q2_ATLAS_DIM: i32 = 16;
const STOCK_Q3_PROBE_SPACING: i32 = 8;
const STOCK_Q3_PROBE_MULT: i32 = 1;
const STOCK_Q3_PROBE_SCALE: f32 = 4.0;
const STOCK_RTGI_PROBE_CLAMP: i32 = 32;
const STOCK_SR_UPSCALE_MODE: u8 = 1;
const STOCK_SR_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_SR_MIN_BLEND_ALPHA: f32 = 0.05;
const STOCK_SR_TEMPORAL_RAMP: f32 = 8.0;
const STOCK_SR_TRACE_DIST4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];
const STOCK_RTGI_SCREEN_WEIGHT: f32 = 8.0;
const STOCK_RTGI_SCREEN_HYST: f32 = 0.995;
const STOCK_RTGI_HYST: [f32; 3] = [0.995, 0.95, 0.95];
const STOCK_RTGI_ITERS: i32 = 1;
const STOCK_RTGI_BATCH: u32 = 8;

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

/// Optional decoupled RTGI ScreenProbes spacing for GI Ultra (Q3), independent of Full-Res SR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Q3Probes {
    /// Leave Q3's stock `(8, 1, 4.0)` untouched.
    Stock = 0,
    /// `32px` `(32, 4, 2.0)`: Full-Res Q3 reflections at High's RTGI ScreenProbes cost.
    Fast32px = 1,
    /// `16px` `(16, 2, 2.0)`: 4x denser RTGI than High, 4x fewer probe tiles than native 8 px Q3.
    Ultra16px = 2,
    /// `8px` `(8, 1, 4.0)`: Native Q3 ScreenProbes (16x probe tiles vs High; very heavy GPU load).
    Native8px = 3,
}

impl Q3Probes {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Fast32px,
            2 => Self::Ultra16px,
            3 => Self::Native8px,
            _ => Self::Stock,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "stock" => Some(Self::Stock),
            "32" | "32px" | "fast" => Some(Self::Fast32px),
            "16" | "16px" | "ultra" => Some(Self::Ultra16px),
            "8" | "8px" | "native" => Some(Self::Native8px),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Fast32px => "32px",
            Self::Ultra16px => "16px",
            Self::Native8px => "8px",
        }
    }

    pub const fn params(self) -> Option<(i32, i32, f32)> {
        match self {
            Self::Stock => None,
            Self::Fast32px => Some((32, 4, 2.0)),
            Self::Ultra16px => Some((16, 2, 2.0)),
            Self::Native8px => Some((8, 1, 4.0)),
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static HIGH_PLUS: AtomicBool = AtomicBool::new(false);
static NAN_GUARD: AtomicBool = AtomicBool::new(false);
static Q3_PROBES: AtomicU8 = AtomicU8::new(Q3Probes::Stock as u8);

/// Lock-free state published once hooked & checked, read on the render thread in
/// [`on_sr_frame_update`] and [`before_sr_destroy`].
static FRAME_BASE: AtomicUsize = AtomicUsize::new(0);
static FRAME_TABLE: AtomicPtr<RtClarity> = AtomicPtr::new(std::ptr::null_mut());
static CHECKED_BITS: AtomicU8 = AtomicU8::new(0);

const BIT_Q3: u8 = 1 << 0;
const BIT_Q2: u8 = 1 << 1;
const BIT_CLARITY: u8 = 1 << 2;
const BIT_Q3_PROBES: u8 = 1 << 3;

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
    q3_probes: bool,
    q2: bool,
    clarity: bool,
}

impl Checked {
    fn bits(self) -> u8 {
        (if self.q3 { BIT_Q3 } else { 0 })
            | (if self.q2 { BIT_Q2 } else { 0 })
            | (if self.clarity { BIT_CLARITY } else { 0 })
            | (if self.q3_probes { BIT_Q3_PROBES } else { 0 })
    }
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

pub fn q3_probes() -> Q3Probes {
    Q3Probes::from_u8(Q3_PROBES.load(Ordering::Acquire))
}

/// Whether Q3 full-res safety guards (`LARP_RT_Q3_NAN_GUARD=1` or `LARP_GI_ULTRA_PROBES`) are asked.
pub fn q3_guard_asked() -> bool {
    NAN_GUARD.load(Ordering::Acquire)
}

/// Disables the Q3 guard (e.g. if `sr_destroy` could not be hooked, so Q3 never runs without its
/// double-free guard).
pub fn disable_q3_guard() {
    NAN_GUARD.store(false, Ordering::Release);
    Q3_PROBES.store(Q3Probes::Stock as u8, Ordering::Release);
    larp_gpu::set_q3_indirect_split(false);
}

/// Whether anything of this module is asked for: the hooks are placed only then.
pub fn asked() -> bool {
    mode() != Mode::Off || HIGH_PLUS.load(Ordering::Acquire) || NAN_GUARD.load(Ordering::Acquire)
}

/// `LARP_RT_Q3_NAN_GUARD=1` and `LARP_GI_ULTRA_PROBES=32|16|8`, read once at the start.
pub fn read_env() {
    let mut nan_guard = larp_core::switch::on("LARP_RT_Q3_NAN_GUARD");
    let probes = match std::env::var("LARP_GI_ULTRA_PROBES") {
        Ok(raw) => match Q3Probes::parse(&raw) {
            Some(p) => p,
            None => {
                tracing::warn!(
                    value = raw.trim(),
                    "rt tuning: unknown LARP_GI_ULTRA_PROBES (expected 32, 16, 8, or off); leaving Q3 probes stock"
                );
                Q3Probes::Stock
            }
        },
        Err(_) => Q3Probes::Stock,
    };
    if probes != Q3Probes::Stock {
        // Decoupled Q3 probes imply the full Q3 guard suite (QNaN, DF58=0, SR_Destroy, OVER_Q3).
        nan_guard = true;
    }
    Q3_PROBES.store(probes as u8, Ordering::Release);
    NAN_GUARD.store(nan_guard, Ordering::Release);
}

/// A line for the F10 menu.
pub fn status() -> String {
    let guard = installed();
    let Some(inst) = guard.as_ref() else {
        return if asked() {
            "Not active: no hook for this build, or its bytes were not the expected ones (see the log).".to_owned()
        } else {
            "Off. The hooks are placed at the start only when something here is asked: restart after choosing.".to_owned()
        };
    };
    match inst.checked {
        None => "Hooked; checked at the title's first reflection reset.".to_owned(),
        Some(c) => format!(
            "Clarity {} ({}), GI High+ {} ({}), Q3 guard {} ({}, probes {}).",
            inst.clarity_applied.label(),
            if c.clarity { "verified" } else { "refused: values not the build's" },
            if inst.high_plus_applied { "on" } else { "off" },
            if c.q2 { "verified" } else { "refused" },
            if NAN_GUARD.load(Ordering::Acquire) { "on" } else { "off" },
            if c.q3 { "verified" } else { "refused" },
            if q3_probes() == Q3Probes::Stock {
                "stock"
            } else if c.q3_probes {
                q3_probes().label()
            } else {
                "refused"
            },
        ),
    }
}

/// Registers the image and its table once `sr_init_reset` is hooked. Nothing is read or written
/// until the title's first SR reset (its statics are set by then).
///
/// # Safety
/// `base` is the mapped title image `table` is for.
pub unsafe fn hooked(base: usize, table: &'static RtClarity) {
    CHECKED_BITS.store(0, Ordering::Release);
    FRAME_TABLE.store(std::ptr::from_ref(table).cast_mut(), Ordering::Release);
    FRAME_BASE.store(base, Ordering::Release);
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
/// row's guard, decoupled Q3 probes, and High+ are written before the title reads the table.
pub fn before_sr_reset() {
    if let Some(inst) = installed().as_mut() {
        // SAFETY: the image `inst` was installed for, on the title's reset.
        unsafe {
            if inst.checked.is_none() {
                inst.check();
            }
            inst.guard_q3();
            inst.apply_q3_probes();
            inst.apply_high_plus();
        }
    }
}

/// After the title's `sr_init_reset`: its reset-written values are taken as the stock ones (if
/// they are values it writes), the live copies and full-res direct SR switch are updated, and the
/// clarity mode is applied again.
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
            inst.sync_q3_direct_mode();
            // The reset wrote its own values: what was applied of them is gone.
            let applied = inst.clarity_applied;
            inst.apply_clarity_from(applied, true);
        }
    }
}

/// Lock-free pre-hook on `sr_frame_update` (`0x0022AEE0`, once per frame on the render thread):
/// re-enforces `sr_upscale_mode` (`byte_146B4DF58`), Q3 indirect splitting, and live SR clarity
/// globals so timecycle updates (`sub_1415EB440`) cannot silently revert them.
pub fn on_sr_frame_update() {
    let bits = CHECKED_BITS.load(Ordering::Acquire);
    if bits == 0 {
        return;
    }
    let base = FRAME_BASE.load(Ordering::Acquire);
    let table = FRAME_TABLE.load(Ordering::Acquire);
    if base == 0 || table.is_null() {
        return;
    }
    // SAFETY: `base` and `table` were published by `hooked` for the live title image, and `bits`
    // only sets a group's bit after `check` verified every address in that group.
    unsafe {
        let t = &*table;
        if NAN_GUARD.load(Ordering::Acquire) && (bits & BIT_Q3) != 0 {
            let active_gi = ((base + t.sr_active_gi_tier) as *const i32).read_unaligned();
            let is_q3 = active_gi == 3;
            let want_upscale: u8 = if is_q3 { 0 } else { 1 };
            let upscale_ptr = (base + t.sr_upscale_mode) as *mut u8;
            if upscale_ptr.read() != want_upscale {
                upscale_ptr.write(want_upscale);
            }
            larp_gpu::set_q3_indirect_split(is_q3);
        }
        if (bits & BIT_CLARITY) != 0
            && let Some(v) = values(mode())
        {
            put_if_changed::<[f32; 2]>(base + t.sr_min_alpha2, v.min_alpha2);
            put_if_changed::<f32>(base + t.sr_min_blend_alpha, v.min_blend_alpha);
            put_if_changed::<f32>(base + t.sr_temporal_ramp, v.temporal_ramp);
            put_if_changed::<[f32; 4]>(base + t.sr_trace_dist4, v.trace_dist4);
        }
    }
}

/// Lock-free pre-hook on `sr_destroy` (`0x0358D170`): clears aliased Q3 tile buffer and view
/// pointers (`E640[i] == E680[i]`, `E660[i] == E6A0[i]`) before the engine frees both arrays so
/// Q3 does not double-free on frame reset or shutdown.
pub fn before_sr_destroy() {
    if !NAN_GUARD.load(Ordering::Acquire) {
        return;
    }
    let base = FRAME_BASE.load(Ordering::Acquire);
    let table = FRAME_TABLE.load(Ordering::Acquire);
    if base == 0 || table.is_null() {
        return;
    }
    // SAFETY: `base` and `table` belong to the live title image; called on the title's own
    // `sr_destroy` thread right before it releases the two pointer arrays.
    unsafe {
        clear_aliased_tile_ptrs(base, &*table);
    }
}

/// Clears `A[i]` wherever `A[i] != 0 && A[i] == B[i]` for both tile buffers and tile views.
unsafe fn clear_aliased_tile_ptrs(base: usize, t: &RtClarity) {
    // SAFETY: caller guarantees `base` is the image `t` describes.
    unsafe {
        let buf_a = (base + t.sr_tile_buf_a) as *mut u64;
        let view_a = (base + t.sr_tile_view_a) as *mut u64;
        let buf_b = (base + t.sr_tile_buf_b) as *const u64;
        let view_b = (base + t.sr_tile_view_b) as *const u64;
        for i in 0..3 {
            let a = buf_a.add(i).read_unaligned();
            if a != 0 && a == buf_b.add(i).read_unaligned() {
                buf_a.add(i).write_unaligned(0);
            }
            let va = view_a.add(i).read_unaligned();
            if va != 0 && va == view_b.add(i).read_unaligned() {
                view_a.add(i).write_unaligned(0);
            }
        }
    }
}

unsafe fn put_if_changed<T: Copy + PartialEq>(addr: usize, v: T) {
    // SAFETY: caller guarantees `addr` is a writable verified global in the title image.
    unsafe {
        if (addr as *const T).read_unaligned() != v {
            (addr as *mut T).write_unaligned(v);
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

/// The clarity mode's v2.0 values: SR min alpha pair, denoiser, sample caps, min blend alpha,
/// temporal ramp, trace distances, spatial steps, ScreenProbes weight and hysteresis, radiance
/// cache hysteresis, RTGI iterations and batch. Local shadow blends are left stock.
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
    iters: i32,
    batch: u32,
}

fn values(mode: Mode) -> Option<Values> {
    match mode {
        Mode::Off => None,
        // Recommended for both DLSS-SR and DLSS-RR: keeps a light 2-pass spatial pre-filter so
        // the pre-RR HDR composite does not feed raw 1-spp noise into RR/FG, and keeps RTGI at
        // 1x12 (1.5x stock 1x8) rather than v1.0's 4x (2x16) ray spike.
        Mode::Crisp => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 2.0).clamp(0.005, 0.50)),
            denoiser: 1,
            temp_cap: 2,
            min_blend_alpha: 0.15,
            temporal_ramp: 3.0,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 1.5).clamp(50.0, 600.0)),
            spatial_steps: 2,
            screen_weight: 5.0,
            screen_hyst: 0.94,
            hyst: [0.94, 0.90, 0.90],
            iters: 1,
            batch: 12,
        }),
        // Experimental raw 1-spp SR denoiser bypass: removes v1.0's 9x (3x24) RTGI ray spike and
        // 2.5x trace-distance blowup while still letting testers A/B denoiser=0.
        Mode::RrPassthrough => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 4.0).clamp(0.005, 0.50)),
            denoiser: 0,
            temp_cap: 1,
            min_blend_alpha: 0.30,
            temporal_ramp: 1.5,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 1.5).clamp(50.0, 600.0)),
            spatial_steps: 0,
            screen_weight: 5.0,
            screen_hyst: 0.94,
            hyst: [0.94, 0.90, 0.90],
            iters: 1,
            batch: 12,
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
            let q3_rough_ok = t
                .q3_rough_table
                .map(|rva| same("Ultra row roughness vector", rva, self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC))
                .iter()
                .all(|&b| b);
            let q3_nan_ok = t
                .q3_nan_table
                .map(|rva| same("Ultra row remap vector", rva, self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC))
                .iter()
                .all(|&b| b);
            let q3_tier_ok = same(
                "SR active GI tier",
                t.sr_active_gi_tier,
                (0..=3).contains(&self.get::<i32>(t.sr_active_gi_tier)),
            );
            let q3_upscale_ok = same(
                "SR upscale mode",
                t.sr_upscale_mode,
                self.get::<u8>(t.sr_upscale_mode) == STOCK_SR_UPSCALE_MODE,
            );
            let q3 = q3_rough_ok && q3_nan_ok && q3_tier_ok && q3_upscale_ok;

            let q3_probes = [
                same("Ultra row probe spacing", t.q3_probe_spacing, self.get::<i32>(t.q3_probe_spacing) == STOCK_Q3_PROBE_SPACING),
                same("Ultra row probe mult", t.q3_probe_mult, self.get::<i32>(t.q3_probe_mult) == STOCK_Q3_PROBE_MULT),
                same("Ultra row probe scale", t.q3_probe_scale, self.get::<f32>(t.q3_probe_scale) == STOCK_Q3_PROBE_SCALE),
                same("RTGI probe clamp", t.rtgi_probe_clamp, self.get::<i32>(t.rtgi_probe_clamp) == STOCK_RTGI_PROBE_CLAMP),
            ]
            .iter()
            .all(|&b| b);

            let q2 = [
                same("High row SSR steps", t.q2_ssr_steps, self.get::<i32>(t.q2_ssr_steps) == STOCK_Q2_SSR_STEPS),
                same("High row atlas", t.q2_atlas_dim, self.get::<i32>(t.q2_atlas_dim) == STOCK_Q2_ATLAS_DIM),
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
            ]
            .iter()
            .all(|&b| b);
            Checked { q3, q3_probes, q2, clarity }
        };
        if odd.is_empty() {
            tracing::info!("rt tuning: every address holds the build's own value (checked at the first reflection reset)");
        } else {
            tracing::warn!(
                "rt tuning: not the build's values: {}; those groups are left alone (q3 guard {}, q3 probes {}, GI High+ {}, clarity {})",
                odd.join(", "),
                if c.q3 { "ok" } else { "refused" },
                if c.q3_probes { "ok" } else { "refused" },
                if c.q2 { "ok" } else { "refused" },
                if c.clarity { "ok" } else { "refused" }
            );
        }
        self.checked = Some(c);
        CHECKED_BITS.store(c.bits(), Ordering::Release);
    }

    fn ok(&self) -> Checked {
        self.checked.unwrap_or_default()
    }

    /// Guards all 5 degenerate Q3 table vectors (`+0x60/+0x70` -> `[1, 2, 1, 1]`,
    /// `+0x80..+0xA0` -> `[0, 0.25, 0, 0]`) before `sr_init_reset` copies them.
    unsafe fn guard_q3(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        let mut n = 0;
        for &rva in &self.table.q3_rough_table {
            // SAFETY: checked address of the image's data.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_ROUGH);
                    n += 1;
                }
            }
        }
        for &rva in &self.table.q3_nan_table {
            // SAFETY: checked address of the image's data.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_REMAP_Q2);
                    n += 1;
                }
            }
        }
        if n > 0 {
            tracing::info!("rt tuning: Ultra row's {n} degenerate vectors made finite (LARP_RT_Q3_NAN_GUARD)");
        }
    }

    /// Writes decoupled Q3 ScreenProbes density (`LARP_GI_ULTRA_PROBES=32|16|8`) and resets the
    /// sticky `rtgi_probe_clamp` (`0x6B4_DC88`) before `sr_init_reset` computes `min(clamp, spacing)`.
    unsafe fn apply_q3_probes(&self) {
        let Some((spacing, mult, scale)) = q3_probes().params() else {
            return;
        };
        if !self.ok().q3_probes || !self.ok().q3 {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data.
        unsafe {
            self.put(t.q3_probe_spacing, spacing);
            self.put(t.q3_probe_mult, mult);
            self.put(t.q3_probe_scale, scale);
            // Reset the sticky min(clamp, spacing) accumulator to stock 32 so sub_141EE7BC0
            // derives the exact chosen spacing (32, 16, or 8) cleanly on every reset.
            self.put(t.rtgi_probe_clamp, STOCK_RTGI_PROBE_CLAMP);
        }
    }

    /// The live copies the reset made of the Ultra row (only where they would divide by zero).
    unsafe fn guard_live(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        for &rva in &self.table.sr_live_rough {
            // SAFETY: an address of the image's data, written only where it holds a degenerate vector.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_ROUGH);
                    tracing::info!("rt tuning: a live roughness vector at title+{rva:#x} made finite (LARP_RT_Q3_NAN_GUARD)");
                }
            }
        }
        for &rva in &self.table.sr_live_vecs {
            // SAFETY: an address of the image's data, written only where it holds a degenerate vector.
            unsafe {
                if is_degenerate_remap(self.get::<[f32; 4]>(rva)) {
                    self.put(rva, Q3_SAFE_REMAP_Q2);
                    tracing::info!("rt tuning: a live reflection vector at title+{rva:#x} made finite (LARP_RT_Q3_NAN_GUARD)");
                }
            }
        }
    }

    /// Syncs `sr_upscale_mode` (`byte_146B4DF58`) and Q3-gated indirect dispatch splitting to the
    /// active GI tier: `0` (full-res direct SR) at GI Ultra (3), `1` (half-res 2x upscaler) below.
    unsafe fn sync_q3_direct_mode(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data.
        unsafe {
            let active_gi = self.get::<i32>(t.sr_active_gi_tier);
            let is_q3 = active_gi == 3;
            let want_upscale: u8 = if is_q3 { 0 } else { 1 };
            let cur_upscale = self.get::<u8>(t.sr_upscale_mode);
            if cur_upscale != want_upscale {
                self.put(t.sr_upscale_mode, want_upscale);
                tracing::info!(
                    active_gi,
                    upscale_mode = want_upscale,
                    "rt tuning: SR upscale mode synced (0 = Q3 full-res direct, 1 = half-res upscaler)"
                );
            }
            larp_gpu::set_q3_indirect_split(is_q3);
        }
    }

    /// Clean GI High+: upgrades SSR steps (`24 -> 32`) and Radiance Cache atlas (`16 -> 32`)
    /// without touching High's roughness cutoff `[0.5, 0.75, 0.5, 0.5]` (avoiding 16x16 glossy
    /// squares in the half-res SR upscaler).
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
            } else {
                self.put(t.q2_ssr_steps, STOCK_Q2_SSR_STEPS);
                self.put(t.q2_atlas_dim, STOCK_Q2_ATLAS_DIM);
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
    fn degenerate_q3_vectors_are_detected_and_safe_replacements_are_finite() {
        assert!(is_degenerate_remap(Q3_STOCK_VEC));
        assert!(!is_degenerate_remap(Q3_SAFE_ROUGH));
        assert!(!is_degenerate_remap(Q3_SAFE_REMAP_Q2));
        assert!(!is_degenerate_remap([0.0, 0.0, 0.0, 0.0]));
        let d_rough = Q3_SAFE_ROUGH[1] - Q3_SAFE_ROUGH[0];
        let d_remap = Q3_SAFE_REMAP_Q2[1] - Q3_SAFE_REMAP_Q2[0];
        assert!(d_rough > 0.0 && (1.0 / d_rough).is_finite());
        assert!(d_remap > 0.0 && (1.0 / d_remap).is_finite());
    }

    #[test]
    fn mode_and_probe_roundtrip_and_defaults() {
        assert_eq!(Mode::from_u8(0), Mode::Off);
        assert_eq!(Mode::from_u8(1), Mode::Crisp);
        assert_eq!(Mode::from_u8(2), Mode::RrPassthrough);
        assert_eq!(Mode::from_u8(99), Mode::Off);

        assert_eq!(Q3Probes::parse("off"), Some(Q3Probes::Stock));
        assert_eq!(Q3Probes::parse("32"), Some(Q3Probes::Fast32px));
        assert_eq!(Q3Probes::parse("16px"), Some(Q3Probes::Ultra16px));
        assert_eq!(Q3Probes::parse("8"), Some(Q3Probes::Native8px));
        assert_eq!(Q3Probes::parse("bogus"), None);
        assert_eq!(Q3Probes::Fast32px.params(), Some((32, 4, 2.0)));
        assert_eq!(Q3Probes::Ultra16px.params(), Some((16, 2, 2.0)));
        assert_eq!(Q3Probes::Native8px.params(), Some((8, 1, 4.0)));
        assert_eq!(Q3Probes::Stock.params(), None);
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
    fn the_modes_values_are_v2() {
        assert!(values(Mode::Off).is_none());
        let c = values(Mode::Crisp).unwrap();
        assert_eq!(c.trace_dist4, [112.5, 225.0, 112.5, 112.5]);
        assert!((c.min_alpha2[0] - 0.05).abs() < 1e-6 && (c.min_alpha2[1] - 0.10).abs() < 1e-6);
        assert_eq!((c.denoiser, c.temp_cap, c.spatial_steps), (1, 2, 2));
        assert_eq!((c.iters, c.batch), (1, 12));
        let r = values(Mode::RrPassthrough).unwrap();
        assert_eq!(r.trace_dist4, [112.5, 225.0, 112.5, 112.5]);
        assert!((r.min_alpha2[0] - 0.10).abs() < 1e-6 && (r.min_alpha2[1] - 0.20).abs() < 1e-6);
        assert_eq!((r.denoiser, r.temp_cap, r.spatial_steps), (0, 1, 0));
        assert_eq!((r.iters, r.batch), (1, 12));
    }

    /// The whole v2.0 cycle on a fake image: refused groups are never written, verified ones are
    /// guarded/applied/restored, timecycle clobbers are re-enforced lock-free, and aliased Q3 tile
    /// pointers are cleared before `sr_destroy`.
    #[test]
    fn checked_groups_only_restored_and_q3_guards_work() {
        const EMPTY_FN: larp_game::hooks::Function = larp_game::hooks::Function { rva: 0, entry: &[], rip_relative: &[] };
        static TABLE: RtClarity = RtClarity {
            sr_init_reset: EMPTY_FN,
            sr_frame_update: EMPTY_FN,
            sr_destroy: EMPTY_FN,
            q2_ssr_steps: 0x00,
            q2_atlas_dim: 0x04,
            q3_probe_spacing: 0x08,
            q3_probe_mult: 0x0C,
            q3_probe_scale: 0x10,
            q3_rough_table: [0x20, 0x30],
            q3_nan_table: [0x40, 0x50, 0x60],
            sr_live_rough: [0x70, 0x80, 0x90],
            sr_live_vecs: [0xA0, 0xB0, 0xC0],
            sr_active_gi_tier: 0xD0,
            sr_upscale_mode: 0xD4,
            rtgi_probe_clamp: 0xD8,
            sr_tile_buf_a: 0xE0,
            sr_tile_view_a: 0x100,
            sr_tile_buf_b: 0x120,
            sr_tile_view_b: 0x140,
            sr_min_alpha2: 0x160,
            sr_temp_cap: [0x168, 0x16C],
            sr_denoiser_enable: 0x170,
            sr_min_blend_alpha: 0x174,
            sr_temporal_ramp: 0x178,
            sr_trace_dist4: 0x180,
            sr_spatial_steps: 0x190,
            rtgi_screen_weight: 0x194,
            rtgi_screen_hyst: 0x198,
            rtgi_hyst: [0x19C, 0x1A0, 0x1A4],
            rtgi_iters: 0x1A8,
            rtgi_batch: 0x1AC,
        };
        let mut mem = vec![0u8; 0x200];
        let base = mem.as_mut_ptr() as usize;
        let put = |rva: usize, bytes: &[u8]| unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + rva) as *mut u8, bytes.len()) };
        let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();

        // Q2: atlas is wrong -> q2 group must be refused.
        put(0x00, &STOCK_Q2_SSR_STEPS.to_le_bytes());
        put(0x04, &99i32.to_le_bytes());
        // Q3 probes + clamp: stock.
        put(0x08, &STOCK_Q3_PROBE_SPACING.to_le_bytes());
        put(0x0C, &STOCK_Q3_PROBE_MULT.to_le_bytes());
        put(0x10, &STOCK_Q3_PROBE_SCALE.to_le_bytes());
        put(0xD8, &STOCK_RTGI_PROBE_CLAMP.to_le_bytes());
        // Q3 vectors + active GI tier (3) + upscale mode (1).
        for r in [0x20, 0x30, 0x40, 0x50, 0x60] {
            put(r, &f(&Q3_STOCK_VEC));
        }
        put(0xD0, &3i32.to_le_bytes());
        put(0xD4, &[STOCK_SR_UPSCALE_MODE]);
        // Aliased Q3 tile pointers (slots 0 and 2 aliased, slot 1 distinct).
        put(0xE0, &[0x1111u64, 0x2222, 0x3333].map(u64::to_le_bytes).concat());
        put(0x120, &[0x1111u64, 0x9999, 0x3333].map(u64::to_le_bytes).concat());
        put(0x100, &[0x4444u64, 0x5555, 0x0].map(u64::to_le_bytes).concat());
        put(0x140, &[0x4444u64, 0x8888, 0x0].map(u64::to_le_bytes).concat());
        // Clarity stock globals.
        put(0x160, &f(&STOCK_SR_MIN_ALPHA2));
        put(0x174, &f(&[STOCK_SR_MIN_BLEND_ALPHA, STOCK_SR_TEMPORAL_RAMP]));
        put(0x180, &f(&STOCK_SR_TRACE_DIST4));
        put(0x194, &f(&[STOCK_RTGI_SCREEN_WEIGHT, STOCK_RTGI_SCREEN_HYST]));
        put(0x19C, &f(&STOCK_RTGI_HYST));
        put(0x1A8, &STOCK_RTGI_ITERS.to_le_bytes());
        put(0x1AC, &STOCK_RTGI_BATCH.to_le_bytes());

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
            assert_eq!(inst.checked, Some(Checked { q3: true, q3_probes: true, q2: false, clarity: true }));

            // Refused Q2 group must not be written.
            HIGH_PLUS.store(true, Ordering::Relaxed);
            inst.apply_high_plus();
            assert_eq!(inst.get::<i32>(0x04), 99);
            assert_eq!(inst.get::<i32>(0x00), STOCK_Q2_SSR_STEPS);
            HIGH_PLUS.store(false, Ordering::Relaxed);

            // Q3 guard + 32px decoupled probes + full-res direct SR.
            NAN_GUARD.store(true, Ordering::Relaxed);
            Q3_PROBES.store(Q3Probes::Fast32px as u8, Ordering::Relaxed);
            inst.guard_q3();
            inst.apply_q3_probes();
            assert_eq!(inst.get::<[f32; 4]>(0x20), Q3_SAFE_ROUGH);
            assert_eq!(inst.get::<[f32; 4]>(0x40), Q3_SAFE_REMAP_Q2);
            assert_eq!(inst.get::<i32>(0x08), 32);
            assert_eq!(inst.get::<i32>(0x0C), 4);
            assert_eq!(inst.get::<f32>(0x10), 2.0);
            assert_eq!(inst.get::<i32>(0xD8), 32);
            inst.sync_q3_direct_mode();
            assert_eq!(inst.get::<u8>(0xD4), 0, "GI Ultra switches to full-res direct SR");

            // Clarity Crisp apply + timecycle clobber recovery via on_sr_frame_update.
            inst.put(0x170, 1u8);
            inst.put(0x168, 16i32);
            inst.put(0x16C, 16i32);
            inst.put(0x190, 16i32);
            inst.reset = Some(ResetStock { denoiser: 1, temp_cap: [16, 16], spatial_steps: 16 });
            MODE.store(Mode::Crisp as u8, Ordering::Relaxed);
            inst.apply_clarity();
            assert_eq!(inst.get::<u8>(0x170), 1);
            assert_eq!(inst.get::<i32>(0x190), 2);
            assert_eq!(inst.get::<f32>(0x178), 3.0);

            // Simulate timecycle reverting DF58 and temporal ramp, then run lock-free frame hook.
            FRAME_TABLE.store(std::ptr::from_ref(&TABLE).cast_mut(), Ordering::Release);
            FRAME_BASE.store(base, Ordering::Release);
            inst.put(0xD4, 1u8);
            inst.put(0x178, 8.0f32);
            on_sr_frame_update();
            assert_eq!(inst.get::<u8>(0xD4), 0, "frame update re-enforces DF58=0 at Q3");
            assert_eq!(inst.get::<f32>(0x178), 3.0, "frame update re-enforces temporal ramp");

            // Clear aliased tile pointers before sr_destroy; distinct pointers stay intact.
            before_sr_destroy();
            assert_eq!(inst.get::<[u64; 3]>(0xE0), [0, 0x2222, 0]);
            assert_eq!(inst.get::<[u64; 3]>(0x100), [0, 0x5555, 0]);

            // Restore to stock on Mode::Off.
            MODE.store(Mode::Off as u8, Ordering::Relaxed);
            inst.apply_clarity();
            assert_eq!(inst.get::<u8>(0x170), 1);
            assert_eq!(inst.get::<[i32; 2]>(0x168), [16, 16]);
            assert_eq!(inst.get::<i32>(0x190), 16);
            assert_eq!(inst.get::<f32>(0x178), STOCK_SR_TEMPORAL_RAMP);
            assert_eq!(inst.get::<[f32; 4]>(0x180), STOCK_SR_TRACE_DIST4);

            // Clean up shared statics after test.
            FRAME_BASE.store(0, Ordering::Release);
            FRAME_TABLE.store(std::ptr::null_mut(), Ordering::Release);
            CHECKED_BITS.store(0, Ordering::Release);
            NAN_GUARD.store(false, Ordering::Release);
            Q3_PROBES.store(Q3Probes::Stock as u8, Ordering::Release);
            larp_gpu::set_q3_indirect_split(false);
        }
        drop(mem);
    }
}
