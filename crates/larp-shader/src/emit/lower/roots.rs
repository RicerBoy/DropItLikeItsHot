//! `LARP_CS_CONST_ROOTS` (on by default since 1.5 RC5; `=0` turns it off): a compute program reads the constants of up to
//! [`CONST_ROOTS_MAX`] constant views at fixed places of its descriptor tables through root
//! constant buffers (`b<n>` in [`CONST_ROOT_SPACE`], `cbufferLoadLegacy`) in place of raw loads
//! through the heap view or a view made for them at each bind. A part of `Lower` kept in its
//! own file to keep `lower.rs` under the repository's file size limit.
//!
//! The idea and the selection follow larp-more-better v0.4.1's promoted constant buffers
//! (`W11-PROMO-CBV-ULDC`, `crates/larp-shader/src/emit/lower.rs` `select_promo_cbvs`, commit
//! 97d0b6f, GPL-3.0-or-later): a constant view loaded from a fixed table entry, read only by
//! scalar loads (never by an image instruction, a buffer store or atomic), ranked by its load
//! sites. The bounds below are this translator's own.
//!
//! What the host does at each bind (`larp-gpu` `draw.rs`, `const_roots`): it finds where the
//! view's constants lie from the table's list (the heap view's offset, or the raw view it made
//! of them), binds the root constant buffer at that address taken down to 256 bytes, and puts a
//! dword in the user data ([`USER_CONST_ROOT`], one per view, `slot` its register): bits 0..4
//! the rows (16 bytes) from the bound address to the view's first byte, bits 4..17 the rows the
//! view may be read at from there, at least 1. Where it cannot it binds 64 KiB of zeros and
//! says 0 rows to skip and 4096 to read. A row at or past the readable rows reads 0, as the raw
//! view the program reads otherwise reads 0 past its bytes, and the row the card loads is held
//! to the last readable one, so no load reaches past memory the host said is there.
//!
//! `LARP_CONST_ROOT_HOST_BOUNDS` ([`crate::emit::const_root_host_bounds`]) moves that bound to
//! the host: the row is read at the rows to skip plus its own, with no clamp, compare or select.
//! The host binds this form only where the view's readable rows cover every row the program
//! reads (`ConstRoot::max_bytes`), so each row it reads is one the bounded form reads unclamped
//! and keeps; elsewhere it runs the bounded form (`larp-gpu` `constroots.rs`).
//!
//! `LARP_COMPOSITE_LEAN` (on by default since 1.5 RC11) does the same for the title's final composite pixel
//! programs (`by_hash::composite_lean`, the full-screen pass that tone maps and grades the
//! picture), up to [`COMPOSITE_ROOTS_MAX`] views, within a graphics stage's 32 root dwords:
//! their constant view's loads become constant buffer loads in place of raw loads through the
//! heap view with an address clamp each. Always in the bounded form above (a draw has no bounded
//! twin to fall back to), so each dword is the one the raw view gives, 0 past the view's rows.
//!
//! `LARP_GFX_ROOTS_TARGETED` (off) gives draws that twin: with `LARP_CONST_ROOT_HOST_BOUNDS` a
//! pixel program's root constant buffers read with no bound as a compute program's do, and the
//! host draws with the program's bounded form (`larp-gpu` `pipeline/host.rs`, made on first use)
//! where a view is short of what it reads. It also takes the tiled lighting's full-screen pixel
//! programs as composites ([`Targeted::Lighting`]).

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::emit::ConstRoot;
use crate::emit::shader::{CONST_ROOT_REACH, CONST_ROOTS_MAX, USER_CONST_ROOT};

thread_local! {
    /// How many views [`select`] may take, set by [`lower_with_roots`] (whose retry under the
    /// root signature's budget lowers it); `None`: none (a lowering outside it).
    pub(super) static CONST_ROOTS_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// `LARP_COMPOSITE_LEAN`: whether the program lowered is one of the title's final composite
    /// pixel programs the switch takes (`by_hash::composite_lean`, set by [`with_composite`]).
    static COMPOSITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `LARP_GFX_ROOTS_TARGETED`: what the switch does to the program lowered
    /// (`by_hash::gfx_roots_targeted`, set by [`with_targeted`]).
    static TARGETED: std::cell::Cell<Targeted> = const { std::cell::Cell::new(Targeted::None) };
}

/// What `LARP_GFX_ROOTS_TARGETED` does to a program besides the composites' bounds
/// ([`unbounded`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Targeted {
    /// Nothing.
    #[default]
    None,
    /// A tiled lighting pixel program: its constant views through root constant buffers, as a
    /// composite's ([`stage_cap`]).
    Lighting,
}

/// Runs `f` with the program lowered taken as `t` for `LARP_GFX_ROOTS_TARGETED`.
pub(crate) fn with_targeted<R>(t: Targeted, f: impl FnOnce() -> R) -> R {
    let was = TARGETED.replace(t);
    let r = f();
    TARGETED.set(was);
    r
}

/// How many counts [`targeted_counts`] gives.
pub(crate) const TARGETED_COUNTS: usize = 5;

/// `LARP_GFX_ROOTS_TARGETED`'s counts of this process's translations ([`count_targeted`]):
/// composites whose root constant buffers read with no bound, and their rows read so; lighting
/// programs with root constant buffers, their views, and those read with no bound.
static TARGETED_MADE: [std::sync::atomic::AtomicU64; TARGETED_COUNTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; TARGETED_COUNTS];

/// [`TARGETED_MADE`]: `[composites unbounded, their rows, lighting programs, their views,
/// lighting programs unbounded]`.
pub(crate) fn targeted_counts() -> [u64; TARGETED_COUNTS] {
    TARGETED_MADE.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

/// Counts a translation of `LARP_GFX_ROOTS_TARGETED` (`composite`: a composite
/// `LARP_COMPOSITE_LEAN` took; `targeted`: what the switch did) from its lowering `l`.
pub(crate) fn count_targeted(composite: bool, targeted: Targeted, l: &Lowered) {
    use std::sync::atomic::Ordering::Relaxed;
    let add = |k: usize, n: u64| {
        TARGETED_MADE[k].fetch_add(n, Relaxed);
    };
    let rows = u64::from(l.changed[2]);
    if composite && rows > 0 {
        add(0, 1);
        add(1, rows);
    }
    if targeted == Targeted::Lighting && !l.const_roots.is_empty() {
        add(2, 1);
        add(3, l.const_roots.len() as u64);
        add(4, u64::from(rows > 0));
    }
}

/// The most constant views a composite pixel program reads through root constant buffers
/// (`LARP_COMPOSITE_LEAN`; the composites read one).
pub(super) const COMPOSITE_ROOTS_MAX: usize = 4;

/// Runs `f` with the program lowered taken as a final composite (`on`) for `LARP_COMPOSITE_LEAN`
/// ([`stage_cap`]): a pixel program then reads its constant views through root constant buffers
/// as a compute program does, in the bounded form ([`unbounded`]).
pub(crate) fn with_composite<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = COMPOSITE.replace(on);
    let r = f();
    COMPOSITE.set(was);
    r
}

/// `LARP_COMPOSITE_LEAN`: this process's composite translations that read constant views through
/// root constant buffers, and those views.
static COMPOSITE_MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`COMPOSITE_MADE`], as `[programs, views]`.
pub(crate) fn composite_counts() -> [u64; 2] {
    COMPOSITE_MADE.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

/// Counts one composite translation that reads `views` constant views through root constant
/// buffers (none: not counted).
pub(crate) fn count_composite(views: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if views > 0 {
        COMPOSITE_MADE[0].fetch_add(1, Relaxed);
        COMPOSITE_MADE[1].fetch_add(views as u64, Relaxed);
    }
}

/// The most views a program of `stage` may read through root constant buffers: compute
/// [`CONST_ROOTS_MAX`] with `LARP_CS_CONST_ROOTS` on; a pixel program [`COMPOSITE_ROOTS_MAX`]
/// where it is a composite `LARP_COMPOSITE_LEAN` takes ([`with_composite`]); else none.
pub(super) fn stage_cap(stage: HwStage) -> usize {
    match stage {
        HwStage::Cs if crate::emit::cs_const_roots() => CONST_ROOTS_MAX,
        HwStage::Ps if COMPOSITE.get() || TARGETED.get() == Targeted::Lighting => COMPOSITE_ROOTS_MAX,
        _ => 0,
    }
}

/// Whether a program of `stage` reads its root constant buffers with no bound of its own
/// (`LARP_CONST_ROOT_HOST_BOUNDS`): compute, and with `LARP_GFX_ROOTS_TARGETED` every stage. The
/// host checks the views at each dispatch or draw and runs the program's bounded twin for a short
/// one (`larp-gpu` `draw.rs`, `pipeline/host.rs`); a quad mask variant keeps its bound
/// (`translate_quad_masked`). Without the switch a draw has no such twin, so a pixel program
/// keeps its bound (a row past the view reads 0, as its raw view does).
fn unbounded(stage: HwStage) -> bool {
    crate::emit::const_root_host_bounds() && (stage == HwStage::Cs || crate::emit::gfx_roots_targeted())
}

/// The table entry (root parameter of the table, entry) a descriptor `src` is loaded from, when
/// the place is fixed in the code: a load at a constant offset from a table's user-data dword,
/// on an entry's first dword, not a waterfall loop's.
pub(super) fn fixed_entry(x: &Parts, scalar: &HashMap<Site, Address>, src: &Source) -> Option<(u8, u32)> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    if x.res.waterfall.loads.contains(load) {
        return None;
    }
    let a = scalar.get(load)?;
    if a.dynamic.is_some() {
        return None;
    }
    let rp = x.native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let total = a.offset.checked_add(4 * u32::from(*first))?;
    if !total.is_multiple_of(32) {
        return None;
    }
    // A constant view the layout names there, and nothing else at that entry.
    let at = |u: &&UsedResource| u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords == total / 4;
    let mut named = x.native.used.iter().filter(at);
    let first_named = named.next()?;
    if first_named.kind != ResourceType::Cbv || named.any(|u| u.kind != ResourceType::Cbv) {
        return None;
    }
    Some((rp.slot, total / 32))
}

/// The constant views of a compute program (or a composite pixel program, `LARP_COMPOSITE_LEAN`)
/// read through root constant buffers: at most `cap` and the stage's own cap ([`stage_cap`]),
/// those with the most scalar loads first (then the most dwords, then by place), each with the
/// end of the bytes its loads at fixed offsets reach. None in other programs, and none with the
/// stage's switch off.
pub(super) fn select(x: &Parts, cap: usize) -> Vec<ConstRoot> {
    let cap = cap.min(stage_cap(x.native.stage));
    if cap == 0 {
        return Vec::new();
    }
    let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
    #[derive(Default)]
    struct Seen {
        sites: u32,
        dwords: u32,
        end: u32,
        out: bool,
    }
    let mut seen: BTreeMap<(u8, u32), Seen> = BTreeMap::new();
    for d in &x.res.descriptors {
        if d.role == Role::Sampler {
            continue;
        }
        let Some(key) = fixed_entry(x, &scalar, &d.source) else {
            continue;
        };
        let inst = &x.p.blocks[d.site.0].insts[d.site.1];
        let s = seen.entry(key).or_default();
        #[cfg(test)]
        if matches!(&inst.fields, Fields::Image { .. } | Fields::Buffer { .. }) {
            trace(|| format!("  {key:?} {}", inst.name()));
        }
        match &inst.fields {
            Fields::Image { .. } => s.out = true,
            Fields::Buffer { .. } if inst.name().contains("store") || inst.name().contains("atomic") => s.out = true,
            Fields::Smem { data: Some(Operand::Scalar { .. }), offset, soffset, .. } => {
                let Some(rest) = inst.name().strip_prefix("s_buffer_load_dword") else {
                    continue;
                };
                let count = match rest {
                    "" => 1u32,
                    "x2" => 2,
                    "x4" => 4,
                    "x8" => 8,
                    "x16" => 16,
                    _ => continue,
                };
                // (loads at a computed offset keep their raw form and do not count)
                if !matches!(soffset, Operand::Scalar { code: NULL, .. }) || *offset < 0 {
                    #[cfg(test)]
                    trace(|| format!("  {key:?} {} at a computed offset", inst.name()));
                    continue;
                }
                let base = *offset as u32;
                let Some(end) = base.checked_add(4 * count) else {
                    continue;
                };
                #[cfg(test)]
                trace(|| format!("  {key:?} {} at {base}", inst.name()));
                if !base.is_multiple_of(4) || end > CONST_ROOT_REACH {
                    continue;
                }
                s.sites += 1;
                s.dwords += count;
                s.end = s.end.max(end);
            }
            _ => {}
        }
    }
    #[cfg(test)]
    for (key, s) in &seen {
        trace(|| format!("view {key:?}: sites {} dwords {} end {} out {}", s.sites, s.dwords, s.end, s.out));
    }
    let mut ranked: Vec<((u8, u32), Seen)> = seen.into_iter().filter(|(_, s)| !s.out && s.sites > 0).collect();
    ranked.sort_by(|a, b| b.1.sites.cmp(&a.1.sites).then(b.1.dwords.cmp(&a.1.dwords)).then(a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(cap)
        .enumerate()
        .map(|(reg, ((table, entry), s))| ConstRoot { table, entry, reg: reg as u8, max_bytes: s.end })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`select`] prints what it sees.
    pub(crate) static TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn trace(line: impl FnOnce() -> String) {
    if TRACE.get() {
        eprintln!("{}", line());
    }
}

impl Lower<'_> {
    /// The root constant buffer of view `reg` ([`select`]), made in the entry block with what
    /// the host's dword says of it: the handle, the rows to skip, the last row it may be read
    /// at, and the rows it may be read at.
    fn const_root(&mut self, reg: u8) -> (V, V, V, V) {
        if let Some(&found) = self.const_root_vals.get(&reg) {
            return found;
        }
        let h = self.s.const_root_handle(reg);
        // (the host finds the view's constants from the table's list: the stage declares its
        // lists whether or not anything else reads them)
        self.s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let word = self.host_word(RootType::Other(USER_CONST_ROOT), reg, 0);
        let e = self.s.entry;
        let (k15, k4, k_rows, k1) = (self.s.m.i32(15), self.s.m.i32(4), self.s.m.i32(0x1fff), self.s.m.i32(1));
        let skip = self.s.m.bin(e, Bin::And, word, k15);
        if unbounded(self.x.native.stage) {
            // (no bound in the program: the rows to skip are all it reads of the dword)
            let found = (h, skip, skip, skip);
            self.const_root_vals.insert(reg, found);
            return found;
        }
        let rows = self.s.m.bin(e, Bin::LShr, word, k4);
        let rows = self.s.m.bin(e, Bin::And, rows, k_rows);
        let end = self.s.m.bin(e, Bin::Add, skip, rows);
        let last = self.s.m.bin(e, Bin::Sub, end, k1);
        let found = (h, skip, last, rows);
        self.const_root_vals.insert(reg, found);
        found
    }

    /// `s_buffer_load_dword*` of `count` dwords at fixed byte `base` of a constant view that
    /// reads through a root constant buffer ([`select`]): the dwords written to `code..`. False
    /// (nothing lowered) where the view is not one of them or the bytes reach past what was
    /// selected for it.
    pub(super) fn const_root_load(&mut self, inst: &Inst, src: &Source, base: u32, count: u32, code: u8) -> bool {
        if self.const_roots.is_empty() || !base.is_multiple_of(4) {
            return false;
        }
        let Some(key) = fixed_entry(self.x, &self.scalar, src) else {
            return false;
        };
        let Some(&root) = self.const_roots.get(&key) else {
            return false;
        };
        if base.checked_add(4 * count).is_none_or(|end| end > root.max_bytes) {
            return false;
        }
        self.note_constants(src, Some(base + 4 * count));
        let (h, skip, last, rows) = self.const_root(root.reg);
        let unbounded = unbounded(self.x.native.stage);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        let mut loaded: HashMap<u32, (V, V)> = HashMap::new();
        for k in 0..count {
            let byte = base + 4 * k;
            let row = byte >> 4;
            let (r, ok) = match loaded.get(&row) {
                Some(&found) => found,
                None => {
                    let n = self.s.m.i32(row);
                    let at = self.s.m.bin(c, Bin::Add, skip, n);
                    let (at, ok) = if unbounded {
                        // `LARP_CONST_ROOT_HOST_BOUNDS`: the host binds this form only where
                        // the view's readable rows cover `max_bytes`, so `row < rows` and
                        // `skip + row <= last` hold: the clamp and the compare give `at` and true.
                        self.changed[2] += 1;
                        (at, zero)
                    } else {
                        let at = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[at, last]);
                        (at, self.s.m.cmp(c, pred::IULT, n, rows))
                    };
                    let r = self.s.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.s.t.cbuf_ret, 59, &[h, at]);
                    loaded.insert(row, (r, ok));
                    (r, ok)
                }
            };
            let x = self.s.m.extract(c, r, (byte >> 2) & 3);
            let x = if unbounded {
                self.changed[3] += 1;
                x
            } else {
                self.s.m.select(c, ok, x, zero)
            };
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        true
    }

    /// The views lowered through root constant buffers, by register (for [`Lowered`]).
    pub(super) fn const_roots_made(&self) -> Vec<ConstRoot> {
        let mut made: Vec<ConstRoot> = self.const_roots.values().filter(|r| self.const_root_vals.contains_key(&r.reg)).copied().collect();
        made.sort_unstable_by_key(|r| r.reg);
        made
    }
}

/// `LARP_F16_ALU_NATIVE`'s and `LARP_CONST_ROOT_HOST_BOUNDS`' counts of the lowering that stands
/// ([`Lowered::changed`], [`super::lower`]) added to the process's ([`crate::emit::F16_ALU_MADE`],
/// [`crate::emit::CONST_ROOT_BOUNDS_MADE`]).
pub(super) fn count_changed(changed: &[u32; 4]) {
    use std::sync::atomic::Ordering::Relaxed;
    let [native, left, rows, dwords] = changed.map(u64::from);
    if native > 0 {
        crate::emit::F16_ALU_MADE[0].fetch_add(1, Relaxed);
    }
    crate::emit::F16_ALU_MADE[1].fetch_add(native, Relaxed);
    crate::emit::F16_ALU_MADE[2].fetch_add(left, Relaxed);
    if rows > 0 {
        crate::emit::CONST_ROOT_BOUNDS_MADE[0].fetch_add(1, Relaxed);
    }
    crate::emit::CONST_ROOT_BOUNDS_MADE[1].fetch_add(rows, Relaxed);
    crate::emit::CONST_ROOT_BOUNDS_MADE[2].fetch_add(dwords, Relaxed);
}

/// [`lower_planned`] with the views [`select`] takes and the tables
/// [`super::tableroots::select`] takes, as many as the root signature has room for beside what
/// the program asks of it otherwise (two dwords each; the user-data dwords counted already):
/// within 56 dwords for a compute program, which has the root signature to itself, 32 for a
/// stage of a graphics pipeline, whose other stage takes 31 at most without them (all of the
/// bench route's 27k translations). With `LARP_STATIC_VIEWS` the program's own descriptor table
/// takes one dword more. Tables give way first, then views, then the program's own table.
pub(super) fn lower_with_roots(parts: &Parts, plan: &dilih_abi::binding::BindingPlan) -> Result<Lowered, ShaderError> {
    use super::staticviews::STATIC_VIEWS_ALLOWED;
    use super::tableroots::TABLE_ROOTS_CAP;
    use dilih_abi::binding::RootLayout;
    let budget = if parts.native.stage == HwStage::Cs { RootLayout::MAX_DWORDS - RootLayout::RESERVE_DWORDS } else { 32 };
    let (mut views, mut tables, mut statics) = (CONST_ROOTS_MAX, super::super::shader::TABLE_ROOTS_MAX, true);
    loop {
        CONST_ROOTS_CAP.set(Some(views));
        TABLE_ROOTS_CAP.set(Some(tables));
        STATIC_VIEWS_ALLOWED.set(statics);
        let lowered = lower_planned(parts, plan);
        CONST_ROOTS_CAP.set(None);
        TABLE_ROOTS_CAP.set(None);
        STATIC_VIEWS_ALLOWED.set(false);
        let l = lowered?;
        let (v, t, s) = (l.const_roots.len(), l.table_roots.len(), u32::from(!l.static_views.is_empty()));
        if (v + t == 0 && s == 0) || words::root_layout(&l).cost() + 2 * (v + t) as u32 + s <= budget {
            if s != 0 {
                use std::sync::atomic::Ordering::Relaxed;
                crate::emit::STATIC_VIEWS_MADE[0].fetch_add(1, Relaxed);
                crate::emit::STATIC_VIEWS_MADE[1].fetch_add(l.static_views.len() as u64, Relaxed);
            }
            return Ok(l);
        }
        if t > 0 {
            tables = t - 1;
        } else if v > 0 {
            views = v - 1;
        } else {
            statics = false;
        }
    }
}
