//! `LARP_LMB_BUDGET_AT_CLOSE` (on unless `=0`, since 1.5 RC11; from larp-more-better 0.8.1, its
//! `LARP_BUDGET_ZERO_AT_CLOSE`): a host list's indirect budget in card memory is zeroed at the
//! list's close (`HostList::card_budget_out`, `crate::host`) for its next run, and a recording
//! whose last submitted recording did so records no zeroing before its first clamp
//! (`HostList::budget`): two barriers and a write fewer in the middle of the list. Every run of
//! the list starts with the budget zeroed either way.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::D3D12_WRITEBUFFERIMMEDIATE_PARAMETER;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the switch over the environment.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| dilih_core::switch::on("LARP_LMB_BUDGET_AT_CLOSE"))
}

/// Whether a recording zeroes the card's budget before its first clamp: always with the switch
/// off (`at_close`), and with it unless the list's last submitted recording left it zeroed
/// (`primed`).
pub(crate) fn zero_at_begin(at_close: bool, primed: bool) -> bool {
    !at_close || !primed
}

/// Recordings that found the budget zeroed (no zeroing recorded), budgets zeroed at a close,
/// recordings that zeroed it before their first clamp.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// One more of [`COUNTS`]' `k`.
pub(crate) fn count(k: usize) {
    COUNTS[k].fetch_add(1, Relaxed);
}

/// [`COUNTS`] since the start, for the `acted:` line; `None` with the switch off.
pub(crate) fn counts() -> Option<[u64; 3]> {
    on().then(|| COUNTS.each_ref().map(|c| c.load(Relaxed)))
}

/// The writes that zero the budget's ten words at `at` (a buffer's card address).
pub(crate) fn zeros(at: u64) -> [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; 10] {
    std::array::from_fn(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + 4 * word as u64, Value: 0 })
}

#[cfg(test)]
#[test]
fn the_budget_is_zeroed_at_the_start_unless_the_last_close_did() {
    assert!(zero_at_begin(false, false));
    assert!(zero_at_begin(false, true));
    assert!(zero_at_begin(true, false));
    assert!(!zero_at_begin(true, true));
    // (the same ten words the start zeroed before)
    let z = zeros(0x1000);
    assert_eq!(z.map(|z| z.Dest), [0u64, 4, 8, 12, 16, 20, 24, 28, 32, 36].map(|o| 0x1000 + o));
    assert!(z.iter().all(|z| z.Value == 0));
    TEST_ON.set(Some(true));
    assert_eq!(counts().map(|c| c.len()), Some(3));
    TEST_ON.set(Some(false));
    assert_eq!(counts(), None);
    TEST_ON.set(None);
}
