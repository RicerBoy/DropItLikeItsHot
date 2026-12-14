//! Time-aligned, read-only input totals. The look path remains the only
//! consumer. Timestamps are monotonic microseconds local to this process.
use super::{held, requested};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

static BANK: LazyLock<Mutex<Bank>> = LazyLock::new(|| Mutex::new(Bank::default()));

pub(super) fn clock() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u64 + 1
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Snapshot {
    pub at: u64,
    pub epoch: u64,
    pub blocked: bool,
    pub mouse: [i64; 2],
    pub mouse_at: u64,
    pub recent_mouse: [i64; 2],
    pub consumed_at: u64,
    pub stick: [f64; 2],
    pub pad: [f64; 2],
    pub pad_since: [u64; 2],
}

#[derive(Default)]
struct Bank {
    state: Snapshot,
    raw: [i64; 2],
    pad_at: u64,
    // Eight non-overlapping 4 ms buckets bound late mouse motion even
    // with high polling rates. Keep no packet history outside this window.
    recent: [(u64, [i64; 2]); 8],
}

const STALE_PAD_US: u64 = 36_000;
const BUCKET_US: u64 = 4_000;
pub(super) const LIVE_US: u64 = 8 * BUCKET_US;

fn curve([x, y]: [f32; 2]) -> [f64; 2] {
    let (x, y) = (f64::from(x), f64::from(y));
    let length = x.hypot(y);
    if !length.is_finite() || length <= 0.18 {
        return [0.; 2];
    }
    let scale = (length.min(1.) - 0.18) / (0.82 * length);
    [x * scale, y * scale]
}

impl Bank {
    fn mouse(&mut self, delta: [i32; 2], now: u64) {
        if self.state.blocked || delta == [0; 2] {
            return;
        }
        let tick = now / BUCKET_US;
        let slot = &mut self.recent[tick as usize % 8];
        if slot.0 != tick {
            *slot = (tick, [0; 2]);
        }
        for ((total, recent), d) in self.raw.iter_mut().zip(&mut slot.1).zip(delta) {
            *total = total.saturating_add(i64::from(d));
            *recent = recent.saturating_add(i64::from(d));
        }
        self.state.mouse_at = now;
    }

    fn consumed(&mut self, now: u64) {
        self.state.mouse = self.raw;
        self.state.consumed_at = now;
    }

    fn forget_mouse(&mut self) {
        self.state.mouse = self.raw;
        self.recent = Default::default();
        self.state.mouse_at = 0;
        self.state.consumed_at = 0;
        self.state.epoch = self.state.epoch.wrapping_add(1);
    }

    fn lock(&mut self, blocked: bool) {
        if self.state.blocked != blocked {
            self.forget_mouse();
            self.state.blocked = blocked;
            self.state.pad = [0.; 2];
            self.pad_at = 0;
        }
    }

    fn pad(&mut self, axes: [f32; 2], now: u64) {
        if self.state.blocked {
            return;
        }
        let prev = self.snapshot(now);
        self.state.stick = prev.stick;
        self.state.pad = curve(axes);
        for (axis, v) in self.state.pad.iter().enumerate() {
            if prev.pad[axis] * v <= 0. {
                self.state.pad_since[axis] = now;
            }
        }
        self.pad_at = now;
    }

    fn snapshot(&self, now: u64) -> Snapshot {
        let mut mark = self.state;
        mark.at = now;
        let us = now.saturating_sub(self.pad_at);
        if self.pad_at == 0 || us > STALE_PAD_US {
            mark.pad = [0.; 2];
        } else {
            for i in 0..2 {
                mark.stick[i] += mark.pad[i] * (us as f64 * 1e-6);
            }
        }
        mark
    }

    fn live(&self, now: u64) -> Snapshot {
        let mut shot = self.snapshot(now);
        shot.mouse = self.raw;
        if now.saturating_sub(shot.mouse_at) < LIVE_US {
            let tick = now / BUCKET_US;
            for (stamp, motion) in self.recent {
                if tick.saturating_sub(stamp) < 8 {
                    for (total, count) in shot.recent_mouse.iter_mut().zip(motion) {
                        *total = total.saturating_add(count);
                    }
                }
            }
        }
        shot
    }
}

/// Source packet and the two game accumulators advance together. The caller
/// does only atomic updates inside the callback. No window or device queries.
#[inline]
pub fn packet(delta: [i32; 2], append: impl FnOnce()) {
    if !requested() {
        return append();
    }
    let mut bank = held(&BANK);
    append();
    bank.mouse(delta, clock());
}

/// Advance only on an actual new handout, never on a repeat in the same tick.
#[inline]
pub fn take(consume: bool, read: impl FnOnce() -> (i32, i32)) -> (i32, i32) {
    if !requested() {
        return read();
    }
    let mut bank = held(&BANK);
    let result = read();
    if consume {
        bank.consumed(clock());
    }
    result
}

pub fn clear(reset: impl FnOnce()) {
    if !requested() {
        return reset();
    }
    let mut bank = held(&BANK);
    reset();
    bank.forget_mouse();
}

/// The stick's reading after menus and loading screens have taken their input.
pub fn controller(axes: [f32; 2], reason: Option<&'static str>) {
    if !requested() {
        return;
    }
    let mut bank = held(&BANK);
    if *super::stats::PROBE && bank.state.blocked != reason.is_some() {
        tracing::info!(
            reason = reason.unwrap_or("gameplay"),
            "Reflex 2: input state changed"
        );
    }
    bank.lock(reason.is_some());
    bank.pad(axes, clock());
}

pub(super) fn dispatch() -> Snapshot {
    held(&BANK).snapshot(clock())
}
pub(super) fn latest() -> Snapshot {
    held(&BANK).live(clock())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumption_observes_pairs_and_does_not_drain_the_game() {
        let mut bank = Bank::default();
        bank.mouse([16, -11], 1200);
        bank.consumed(1300);
        bank.mouse([4, 5], 1700);
        let at = bank.snapshot(1900);
        assert_eq!(at.mouse, [16, -11]);
        let now = bank.live(2000);
        assert_eq!(now.mouse, [20, -6]);
        assert_eq!(bank.live(2001).mouse, now.mouse);
        bank.consumed(2050);
        assert_eq!(bank.snapshot(2070).mouse, now.mouse);
    }

    #[test]
    fn capture_changes_and_ui_invalidate_both_axes() {
        let mut bank = Bank::default();
        bank.mouse([12, -9], 20);
        let ago = bank.snapshot(25);
        bank.lock(true);
        bank.mouse([12, -9], 30);
        assert_ne!(bank.live(31).epoch, ago.epoch);
        assert!(bank.live(31).blocked);
        bank.lock(false);
        assert_eq!(bank.live(32).mouse, bank.snapshot(32).mouse);
        assert!(!bank.live(32).blocked);
        assert_ne!(bank.snapshot(34).epoch, ago.epoch);
        bank.mouse([30, 14], 40);
        bank.forget_mouse();
        assert_eq!(bank.live(44).mouse, bank.snapshot(44).mouse);
    }

    #[test]
    fn pad_integration_uses_the_previous_sample_and_no_idle_gap() {
        let mut bank = Bank::default();
        bank.pad([1., 0.], 100);
        let at = bank.snapshot(5100);
        bank.pad([0., 0.], 10100);
        let live = bank.live(40100);
        assert!((live.stick[0] - at.stick[0] - 0.005).abs() < 1e-7);
        assert_eq!(live.stick[1], 0.);
        assert_eq!(live.pad, [0.; 2]);
        bank.pad([-1., 0.], 42100);
        let before = bank.snapshot(42100);
        let stale = bank.live(162100);
        assert_eq!(before.stick, stale.stick);
        assert_eq!(stale.pad, [0.; 2]);
        assert_eq!(curve([0.03, -0.02]), [0.; 2]);
        assert_eq!(curve([f32::NAN, 1.]), [0.; 2]);
        assert!(curve([1., 1.])[0] < 0.71);
    }

    #[test]
    fn queued_motion_excludes_old_packets_and_detects_a_recenter() {
        let mut b = Bank::default();
        b.mouse([600, 200], 4_000);
        b.consumed(5_000);
        b.pad([0.8, 0.], 6_000);
        b.pad([0., 0.], 14_000);
        b.pad([0.8, 0.], 20_000);
        b.mouse([-2, 1], 36_001);
        b.mouse([4, -2], 37_500);
        b.mouse([-8, 0], 44_000);
        let now = b.live(45_000);
        assert_eq!(now.recent_mouse, [-6, -1]);
        assert_eq!(now.mouse, [594, 199]);
        assert_eq!(now.pad_since[0], 20_000);
        assert_eq!(b.live(80_000).recent_mouse, [0; 2]);
        b.forget_mouse();
        b.mouse([3, 0], 46_000);
        assert_eq!(b.live(46_010).recent_mouse, [3, 0]);
    }

    #[test]
    fn discarded_or_recentered_stick_cannot_extend_motion() {
        let mut bank = Bank::default();
        bank.pad([0.8, 0.2], 100);
        let before = bank.snapshot(200);
        bank.lock(true);
        bank.pad([1., 0.], 700);
        bank.lock(false);
        let now = bank.live(1000);
        assert_eq!(now.pad, [0.; 2]);
        assert_ne!(now.epoch, before.epoch);
    }
}
