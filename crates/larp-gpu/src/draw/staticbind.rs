//! `LARP_STATIC_VIEWS` (`crate::staticviews`) at a bind: the table of a stage's own views, made
//! from the words of the lists the bind has just made for the stage (`State::table_lists`), and
//! the same table again where a later bind of the host list names the same slots.

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV};

use super::State;
use crate::object::This;
use crate::pipeline::host::Stage;
use crate::staticviews::{AGAIN, BOUND, COPIED, PAST, REFUSED_HEAP, REFUSED_ROOM, REFUSED_SLOT, add};

/// The tables the host list's binds made: by the view heap, the table's SRVs and the slots its
/// views were copied from, the table's first dynamic slot. The slots a live list's lists name
/// show the same views until the list has run (`crate::descriptor::stage`), so a table made
/// from them stands as long as the dynamic slots it lies in, which the list holds as long:
/// emptied with them ([`State::tables_done`], [`State::clear`]).
#[derive(Default)]
pub(super) struct StaticTables {
    made: crate::host::FastMap<Vec<u32>, u32>,
    /// The key of the bind at hand, and its slots' CPU handles to copy from.
    key: Vec<u32>,
    from: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
}

impl StaticTables {
    pub(super) fn forget(&mut self) {
        use crate::host::Reuse;
        self.made.reuse();
    }
}

impl State {
    /// The GPU handle of a table of `stage`'s own views (`Stage::static_views`), for its root
    /// parameter: of each view, the descriptor of the view heap slot the stage's list names for
    /// its entry, as the program's own read of the list would take it. None (the draw is
    /// dropped, counted) where it cannot be made so.
    pub(super) fn static_table(&mut self, stage: &Stage, compute: bool) -> Option<u64> {
        let views = &stage.static_views;
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some(host) = heap.and_then(|h| h.host()).filter(|h| h.has_copy()) else {
            add(REFUSED_HEAP, 1);
            once!("static views (LARP_STATIC_VIEWS): a bind with no view heap or no CPU copy of its slots, its draw dropped");
            return None;
        };
        let heap_key = heap.map_or(0, |h| std::ptr::from_ref(h) as usize);
        let packed = larp_shader::emit::packed_shift();
        let limit = larp_shader::emit::view_heap_limit();
        let srvs = larp_shader::emit::static_srvs(views);
        let mut tables = std::mem::take(&mut self.static_tables);
        tables.key.clear();
        tables.key.extend([heap_key as u32, (heap_key as u64 >> 32) as u32, srvs]);
        for v in views {
            let word = match self.list_word(compute, v.table, v.entry) {
                Some(word) => word,
                None => {
                    // (past the list: the program reads what lies after it; the null slot here)
                    add(PAST, 1);
                    host.title_null()
                }
            };
            tables.key.push(crate::staticviews::slot_of(word, packed, limit));
        }
        let made = tables.made.get(tables.key.as_slice()).copied();
        let first = match made {
            Some(first) => {
                add(AGAIN, 1);
                Some(first)
            }
            None => self.static_table_made(host, heap_key, srvs, stage, &mut tables),
        };
        self.static_tables = tables;
        let first = first?;
        add(BOUND, 1);
        Some(host.gpu_handle(first).ptr)
    }

    /// [`State::static_table`] where the list has no such table yet: a run of dynamic slots
    /// held with the list's others, each view's slot copied into its place there from the CPU
    /// copy of the heap's own slots.
    fn static_table_made(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        srvs: u32,
        stage: &Stage,
        tables: &mut StaticTables,
    ) -> Option<u32> {
        let views = &stage.static_views;
        let n = crate::staticviews::table_len(views);
        tables.from.clear();
        tables.from.resize(n as usize, D3D12_CPU_DESCRIPTOR_HANDLE::default());
        for (v, &slot) in views.iter().zip(&tables.key[3..]) {
            let Some(from) = host.kept_cpu(slot) else {
                add(REFUSED_SLOT, 1);
                once!(slot, "static views (LARP_STATIC_VIEWS): a list's word names a slot with no CPU copy, its draw dropped");
                return None;
            };
            tables.from[v.place(srvs) as usize] = from;
        }
        let Some(first) = host.dynamic(n) else {
            add(REFUSED_ROOM, 1);
            once!("static views (LARP_STATIC_VIEWS): no free run of dynamic slots for a table, its draw dropped");
            return None;
        };
        self.dynamic.push((heap_key, first, n));
        let host_device = crate::host::host()?;
        let to = [host.cpu(first)];
        let sizes = [n];
        // SAFETY: `n` CPU-only source slots, each one descriptor, and the `n` dynamic slots the
        // list holds from `first` on, of the view heap.
        unsafe {
            host_device.device.CopyDescriptors(
                1,
                to.as_ptr(),
                Some(sizes.as_ptr()),
                n,
                tables.from.as_ptr(),
                None,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        add(COPIED, u64::from(n));
        tables.made.insert(tables.key.clone(), first);
        Some(first)
    }
}
