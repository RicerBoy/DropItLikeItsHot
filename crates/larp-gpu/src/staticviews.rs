//! `LARP_STATIC_VIEWS` (on by default since 1.5 RC11, `=0` turns it off; after
//! larp-more-better's static view promotion): a
//! heavy compute or full-screen pixel program reads the texture and typed buffer views at fixed
//! entries of its view tables through a descriptor table of its own (`larp_shader`'s
//! `lower/staticviews.rs`). Here: the switch, the root signature's ranges for such a table, the
//! slot a list's word names as the program's own read would take it, and what the binds did.
//!
//! At each bind of such a stage (`crate::draw`'s `staticbind.rs`) the host takes, for each of
//! the table's views, the word the stage's list holds for its entry (the list the bind has just
//! made), the slot that word names as the program clamps it, and copies that slot's descriptor
//! into a run of dynamic slots the host list holds until it has run. The slot's descriptor is
//! copied from the CPU copy of the heap's own slots (`crate::descriptor::host::Shadow`), which
//! holds what the slot holds. A slot a live list names shows the same view until the list ends
//! (`crate::descriptor::stage`; a single slot is the list's own), so the copy is what the
//! program's own read through the heap would find when it runs. A bind whose views cannot be
//! copied so (a word that names a title slot, which no list does; no free run of slots) is
//! refused, counted, and its draw dropped, as a bind without its lists is.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::StaticView;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
    D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_DESCRIPTOR_RANGE1,
};

/// `LARP_STATIC_VIEWS` (`larp_shader::emit::static_views`).
pub(crate) fn on() -> bool {
    larp_shader::emit::static_views()
}

/// What the binds did, since the start: host pipeline stages made with a table of their own;
/// binds that bound one (made, or the same one again in the list); views copied; binds
/// refused, by why (no view heap or no CPU copy of it, a word naming a slot with no copy, no
/// free run of slots); entries whose word lay past the list (the null slot then).
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const STAGES: usize = 0;
pub(crate) const BOUND: usize = 1;
pub(crate) const AGAIN: usize = 2;
pub(crate) const COPIED: usize = 3;
pub(crate) const REFUSED_HEAP: usize = 4;
pub(crate) const REFUSED_SLOT: usize = 5;
pub(crate) const REFUSED_ROOM: usize = 6;
pub(crate) const PAST: usize = 7;

pub(crate) fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The slot a list's `word` names as a program takes it for a view handle: the word without a
/// packed shift (`packed`, `LARP_PACKED_SHIFT`: `Lower::unpacked_word`), held to the view heap's
/// null slot `limit` (0: none) as `Shader::heap_handle` holds every view index.
pub(crate) fn slot_of(word: u32, packed: bool, limit: u32) -> u32 {
    let slot = if packed { word & !larp_shader::emit::PACKED_SHIFT_BITS } else { word };
    if limit != 0 { slot.min(limit) } else { slot }
}

/// The descriptor ranges of a stage's own table of `views`: its SRVs `t0..` from the table's
/// first slot, then its UAVs `u0..`, in `larp_shader::emit::STATIC_VIEW_SPACE`. The host writes
/// the descriptors at each bind before the table is set and never after, but the views' data
/// changes between draws: both volatile, as the heap's handles are.
pub(crate) fn ranges(views: &[StaticView]) -> Vec<D3D12_DESCRIPTOR_RANGE1> {
    let srvs = larp_shader::emit::static_srvs(views);
    let uavs = views.iter().filter(|v| v.uav).map(|v| u32::from(v.reg) + 1).max().unwrap_or(0);
    let range = |uav: bool, n: u32, at: u32| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: if uav { D3D12_DESCRIPTOR_RANGE_TYPE_UAV } else { D3D12_DESCRIPTOR_RANGE_TYPE_SRV },
        NumDescriptors: n,
        BaseShaderRegister: 0,
        RegisterSpace: larp_shader::emit::STATIC_VIEW_SPACE,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: at,
    };
    let mut out = Vec::new();
    if srvs > 0 {
        out.push(range(false, srvs, 0));
    }
    if uavs > 0 {
        out.push(range(true, uavs, srvs));
    }
    out
}

/// The slots of a stage's own table of `views`: its SRVs, then its UAVs.
pub(crate) fn table_len(views: &[StaticView]) -> u32 {
    let srvs = larp_shader::emit::static_srvs(views);
    srvs + views.iter().filter(|v| v.uav).map(|v| u32::from(v.reg) + 1).max().unwrap_or(0)
}

/// Lines every this many calls of [`line`] (the meter's 5 s windows): 30 s.
const EVERY: u64 = 6;

/// From the meter's 5 s window: with the switch on, every 30 s, what the binds did (target
/// `acted`, which the minimal log keeps once the world runs).
pub(crate) fn line() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if !on() || !CALLS.fetch_add(1, Relaxed).is_multiple_of(EVERY) {
        return;
    }
    let c = COUNTS.each_ref().map(|a| a.load(Relaxed));
    let [programs, views] = larp_shader::emit::static_views_made();
    tracing::info!(
        target: "acted",
        "acted: LARP_STATIC_VIEWS=1 since the start: translations made with a table of their own {programs} ({views} \
         views; a cached translation is not counted), pipeline stages made with one {}; binds that \
         bound one {} (the list's same table again {}), views copied {}; binds refused {} (no view heap or no CPU \
         copy {}, a word naming a slot with no copy {}, no free run of slots {}); entries past their list read as \
         null {}",
        c[STAGES],
        c[BOUND],
        c[AGAIN],
        c[COPIED],
        c[REFUSED_HEAP] + c[REFUSED_SLOT] + c[REFUSED_ROOM],
        c[REFUSED_HEAP],
        c[REFUSED_SLOT],
        c[REFUSED_ROOM],
        c[PAST],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(reg: u8, uav: bool) -> StaticView {
        StaticView { reg, table: 1, entry: u32::from(reg), uav, shape: 2, component: 9, count: 4 }
    }

    #[test]
    fn a_word_names_the_slot_the_program_takes() {
        let packed = larp_shader::emit::PACKED_SHIFT_BITS;
        // a plain word: the slot, held to the null slot at the heap's end
        assert_eq!(slot_of(7, false, 1000), 7);
        assert_eq!(slot_of(5000, false, 1000), 1000);
        // a word with its top bit (bytes in the heap view): past the end, the null slot
        assert_eq!(slot_of(larp_shader::emit::CONSTANTS_IN_HEAP | 3, false, 1000), 1000);
        // a packed word loses its shift bits first; unpacked, those bits are the slot's
        assert_eq!(slot_of(packed | 7, true, 1 << 30), 7);
        assert_eq!(slot_of(packed | 7, false, 1 << 30), 1 << 30);
        // no limit: as read
        assert_eq!(slot_of(5000, false, 0), 5000);
    }

    #[test]
    fn a_table_has_its_srvs_then_its_uavs() {
        let views = [view(0, false), view(1, false), view(2, false), view(0, true), view(1, true)];
        let r = ranges(&views);
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].RangeType, r[0].NumDescriptors, r[0].OffsetInDescriptorsFromTableStart), (D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0));
        assert_eq!((r[1].RangeType, r[1].NumDescriptors, r[1].OffsetInDescriptorsFromTableStart), (D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 3));
        assert!(r.iter().all(|r| r.RegisterSpace == larp_shader::emit::STATIC_VIEW_SPACE && r.BaseShaderRegister == 0));
        assert_eq!(table_len(&views), 5);
        assert_eq!(views.iter().map(|v| v.place(3)).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
        // SRVs only, UAVs only
        assert_eq!(ranges(&views[..3]).len(), 1);
        let uavs = ranges(&views[3..]);
        assert_eq!((uavs.len(), uavs[0].OffsetInDescriptorsFromTableStart, uavs[0].NumDescriptors), (1, 0, 2));
        assert_eq!(table_len(&views[3..]), 2);
    }
}
