//! Where the raw views [`super::HostHeap::raw_at`] made at dynamic slots lie on the card
//! (`LARP_CS_CONST_ROOTS`, `LARP_COMPOSITE_LEAN`, `LARP_CS_TABLE_ROOTS`, `LARP_GFX_TABLE_ROOTS`
//! bind root constant buffers at those addresses: [`super::HostHeap::raw_place`]).
//!
//! A record stands only while its slot shows that raw view: the slot holds the view's buffer
//! (`HostHeap::kept`) only that long. A slot given back ([`super::HostHeap::release`]) lets its
//! buffer go once the submissions running now are done, and a slot made anew as anything else
//! shows something else; either way the record is forgotten, or a later list whose word names
//! the slot (a table entry of constants whose record is another kind of view, made at a single
//! slot by `make_held` or `make_null_for`) binds its root constant buffer at memory that may
//! be gone: a page fault (AMD cards remove the device) or another buffer's bytes.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The records of a view heap's dynamic slots from `base` on; none with the switches off.
pub(super) struct RawPlaces {
    base: u32,
    /// Per slot: the GPU address of the view's first byte (0: no record), and its bytes (high
    /// half) with the bytes of its buffer from there (low half, at most `u32::MAX`).
    slots: Box<[[AtomicU64; 2]]>,
}

impl RawPlaces {
    /// Records for `n` dynamic slots from `base` on (`n` 0: none kept).
    pub(super) fn new(base: u32, n: usize) -> Self {
        Self {
            base,
            slots: (0..n).map(|_| Default::default()).collect(),
        }
    }

    fn slot(&self, index: u32) -> Option<&[AtomicU64; 2]> {
        self.slots.get(index.checked_sub(self.base)? as usize)
    }

    /// Whether a record is kept for slot `index` (a dynamic slot, with the switches on).
    pub(super) fn keeps(&self, index: u32) -> bool {
        self.slot(index).is_some()
    }

    /// Slot `index` now shows a raw view whose first byte is at `gpu`, of `len` bytes, with
    /// `room` bytes of its buffer from there.
    pub(super) fn set(&self, index: u32, gpu: u64, len: u64, room: u64) {
        if let Some(raw) = self.slot(index) {
            raw[0].store(gpu, Relaxed);
            raw[1].store(
                len.min(u64::from(u32::MAX)) << 32 | room.min(u64::from(u32::MAX)),
                Relaxed,
            );
        }
    }

    /// Slot `index` no longer shows the raw view recorded for it.
    pub(super) fn forget(&self, index: u32) {
        if let Some(raw) = self.slot(index) {
            raw[0].store(0, Relaxed);
        }
    }

    /// Slots `first..first + n` no longer show the raw views recorded for them (given back).
    pub(super) fn forget_run(&self, first: u32, n: u32) {
        if self.slots.is_empty() {
            return;
        }
        for index in first..first.saturating_add(n) {
            self.forget(index);
        }
    }

    /// The raw view recorded for slot `index`: its first byte's GPU address, its bytes, and the
    /// bytes of its buffer from there.
    pub(super) fn place(&self, index: u32) -> Option<(u64, u64, u64)> {
        let raw = self.slot(index)?;
        let gpu = raw[0].load(Relaxed);
        let sizes = raw[1].load(Relaxed);
        (gpu != 0).then_some((gpu, sizes >> 32, sizes & u64::from(u32::MAX)))
    }
}

#[cfg(test)]
mod tests {
    use super::RawPlaces;

    #[test]
    fn a_record_stands_until_its_slot_is_given_back_or_made_anew() {
        let raws = RawPlaces::new(100, 8);
        raws.set(101, 0x5bb2_0000, 256, 0x1_0000);
        raws.set(102, 0x5bb3_0000, 512, 0x800);
        assert_eq!(raws.place(101), Some((0x5bb2_0000, 256, 0x1_0000)));
        // given back (its buffer let go once the running submissions are done): forgotten, so
        // the list that takes the slot next and makes it another kind of view binds no root
        // constant buffer at the old buffer's memory
        raws.forget_run(101, 1);
        assert_eq!(raws.place(101), None);
        assert_eq!(raws.place(102), Some((0x5bb3_0000, 512, 0x800)));
        // made anew as another kind of view
        raws.forget(102);
        assert_eq!(raws.place(102), None);
    }

    #[test]
    fn slots_outside_the_dynamic_ones_have_no_record() {
        let raws = RawPlaces::new(100, 4);
        raws.set(99, 0x1000, 16, 16);
        raws.set(104, 0x1000, 16, 16);
        assert_eq!(raws.place(99), None);
        assert_eq!(raws.place(104), None);
        // a run past the end is clipped, no panic
        raws.set(103, 0x2000, 16, 16);
        raws.forget_run(102, u32::MAX);
        assert_eq!(raws.place(103), None);
        // with the switches off nothing is kept
        let off = RawPlaces::new(100, 0);
        off.set(100, 0x1000, 16, 16);
        assert_eq!(off.place(100), None);
        off.forget_run(100, 4);
    }
}
