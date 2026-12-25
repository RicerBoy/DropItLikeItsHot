//! `LARP_STATIC_VIEWS` (on by default since 1.5 RC11, `=0` turns it off): a heavy compute or
//! full-screen pixel program reads the
//! texture and typed buffer views it loads from fixed entries of its view tables through a
//! descriptor table of its own (`t<reg>` and `u<reg>` in `STATIC_VIEW_SPACE`,
//! `createHandleFromBinding`) in place of a raw load of the entry's word from the stage's lists
//! (`t<SLOT_TABLES>`) and a view heap handle made from it. The driver then knows each such view
//! at the bind, not from a load of the program's. A part of `Lower` kept in its own file to keep
//! `lower.rs` under the repository's file size limit.
//!
//! The idea and the gates follow larp-more-better's static view promotion (its `space4` table,
//! `select_static_views` of its `crates/larp-shader/src/emit/lower.rs`, v0.8.1,
//! GPL-3.0-or-later): compute programs of at least 700 instructions with at least 12 such views,
//! pixel programs of at most 3 interpolated inputs, at least 250 instructions and 8 views.
//! The rest is this translator's own: which accesses qualify, the registers, and the host's
//! side (`larp-gpu` `staticviews.rs`).
//!
//! Exact: at each bind the host copies into the stage's table the descriptor of the view heap
//! slot the table's list names for the entry, which is the slot the program's own read of the
//! list would find (clamped as `Shader::heap_handle` clamps it). Only an entry every access
//! of which is an image access or a typed buffer access of 32-bit channels qualifies: no raw
//! access (whose shift is the slot's), no constant view, no 16-bit typed access (whose integer
//! form is the slot's), no sampler. An access the qualifying entry gets in any other form (a
//! flag on its handle, a shape a table of its own does not take) keeps the list's form, as does
//! a descriptor chosen at a join.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::emit::StaticView;
use crate::emit::shader::{STATIC_SRVS_MAX, STATIC_UAVS_MAX};

/// larp-more-better's gates (see the module's text): compute programs.
const CS_MIN_INSTS: usize = 700;
const CS_MIN_VIEWS: usize = 12;
/// Pixel programs: interpolated inputs at most, instructions and views at least.
const PS_MAX_INPUTS: usize = 3;
const PS_MIN_INSTS: usize = 250;
const PS_MIN_VIEWS: usize = 8;

thread_local! {
    /// Whether [`select`] may take views, set by `roots::lower_with_roots` (whose retry under
    /// the root signature's budget clears it); false outside it.
    pub(super) static STATIC_VIEWS_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Tests: the instructions and views a program needs at least, in place of the gates.
    pub(crate) static TEST_GATES: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// The view table (root parameter) and entry the descriptor load at `load`, dword `first`, reads
/// when the code fixes both and adds no offset it computes (`soffset` null).
fn fixed(x: &Parts, a: &Address, load: Site, first: u8) -> Option<(u8, u32)> {
    let li = x.p.blocks.get(load.0)?.insts.get(load.1)?;
    match &li.fields {
        Fields::Smem { soffset: Operand::Scalar { code: NULL, .. }, .. } => super::tableroots::fixed(x, a, load, first),
        _ => None,
    }
}

/// Whether `inst`, an instruction that takes a view descriptor, reads or writes it in a form a
/// table of the program's own can show: an image access of the view, or a typed buffer access
/// (`buffer_load_format_*`, `buffer_store_format_*`) of 32-bit channels.
fn typed_use(inst: &Inst) -> bool {
    let name = inst.name();
    if name.contains("_d16") {
        return false;
    }
    match &inst.fields {
        Fields::Image { .. } => !name.starts_with("image_bvh"),
        Fields::Buffer { .. } => name.starts_with("buffer_") && name.contains("_format_"),
        _ => false,
    }
}

/// The table entries whose views the program reads through its own table: none with the switch
/// off, outside `roots::lower_with_roots`, or where the program is not one the gates take.
pub(super) fn select(x: &Parts) -> std::collections::BTreeSet<(u8, u32)> {
    let none = std::collections::BTreeSet::new;
    if !STATIC_VIEWS_ALLOWED.get() || !crate::emit::static_views() {
        return none();
    }
    let (min_insts, min_views) = match (&x.native.stage, &x.native.io) {
        (HwStage::Cs, _) => (CS_MIN_INSTS, CS_MIN_VIEWS),
        (HwStage::Ps, StageIo::Ps { inputs, .. }) if inputs.len() <= PS_MAX_INPUTS => (PS_MIN_INSTS, PS_MIN_VIEWS),
        _ => return none(),
    };
    #[cfg(test)]
    let (min_insts, min_views) = TEST_GATES.get().unwrap_or((min_insts, min_views));
    let insts: usize = x.p.blocks.iter().map(|b| b.insts.len()).sum();
    if insts < min_insts {
        return none();
    }
    let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
    let (mut good, mut bad) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    for d in &x.res.descriptors {
        if d.role == Role::Sampler {
            continue;
        }
        let Source::Loaded { load, first } = d.source else {
            continue;
        };
        let Some(key) = scalar.get(&load).and_then(|a| fixed(x, a, load, first)) else {
            continue;
        };
        let Some(inst) = x.p.blocks.get(d.site.0).and_then(|b| b.insts.get(d.site.1)) else {
            bad.insert(key);
            continue;
        };
        if typed_use(inst) {
            good.insert(key);
        } else {
            bad.insert(key);
        }
    }
    let keys: std::collections::BTreeSet<(u8, u32)> = good.difference(&bad).copied().collect();
    if keys.len() < min_views || keys.len() > STATIC_SRVS_MAX + STATIC_UAVS_MAX {
        return none();
    }
    keys
}

/// What a handle's `props` say of a view a table of the program's own can show: its shape, its
/// UAV bit, its component type and count. None for any other (a raw or structured view, a
/// constant buffer, a ray-tracing structure, a flag beside the UAV bit, 64-bit or 16-bit
/// elements, a cube UAV).
fn shown(props: (u32, u32)) -> Option<(u8, bool, u8, u8)> {
    if props.0 & !0x10FF != 0 || props.1 >> 16 != 0 {
        return None;
    }
    let (shape, uav) = ((props.0 & 0xFF) as u8, props.0 & 0x1000 != 0);
    let (component, count) = ((props.1 & 0xFF) as u8, (props.1 >> 8 & 0xFF) as u8);
    let shape_ok = match shape {
        1 | 2 | 4 | 6 | 7 | 10 => true,
        5 => !uav,
        _ => false,
    };
    (shape_ok && matches!(component, 4 | 5 | 9) && (1..=4).contains(&count)).then_some((shape, uav, component, count))
}

impl Lower<'_> {
    /// The handle of the view `src` (a descriptor load at `load`, dword `first`) names with
    /// `props`, from the program's own table, where its entry is one [`select`] took and the
    /// table can show it ([`shown`]); none otherwise (the list's form then).
    pub(super) fn static_view(&mut self, src: &Source, load: Site, first: u8, props: (u32, u32)) -> Option<V> {
        if self.static_keys.is_empty() {
            return None;
        }
        let a = *self.scalar.get(&load)?;
        let key = fixed(self.x, &a, load, first)?;
        if !self.static_keys.contains(&key) {
            return None;
        }
        let (shape, uav, component, count) = shown(props)?;
        // (a rasterizer-ordered program's UAVs keep the heap's handles, which carry that flag)
        if uav && self.s.ordered_views {
            return None;
        }
        let view = StaticView { reg: 0, table: key.0, entry: key.1, uav, shape, component, count };
        let reg = match self.static_regs.get(&view) {
            Some(&reg) => reg,
            None => {
                let taken = self.static_regs.keys().filter(|v| v.uav == uav).count();
                if taken >= if uav { STATIC_UAVS_MAX } else { STATIC_SRVS_MAX } {
                    return None;
                }
                self.static_regs.insert(view, taken as u8);
                taken as u8
            }
        };
        // The entry's word is the slot the host copies from: it names a view there, never bytes.
        self.note_slot(src);
        // (the host makes the stage's lists, and finds the entry's slot there, when the stage
        // declares them: whether or not anything else reads them)
        self.s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        Some(self.s.static_view_handle(StaticView { reg, ..view }, props))
    }

    /// The views read through the program's own table, by register, SRVs first (for
    /// [`Lowered`]).
    pub(super) fn static_views_made(&self) -> Vec<StaticView> {
        let mut made: Vec<StaticView> = self.s.static_views.iter().map(|&(v, _)| v).collect();
        made.sort_unstable_by_key(|v| (v.uav, v.reg));
        made
    }
}
