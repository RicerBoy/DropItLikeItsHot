// Filter and tests adapted from DualSense PS5 Parity 1.1 (GPL-3.0-or-later).
use std::sync::LazyLock;

/// Filter length: a Kaiser-windowed sinc (beta 5) cut at 1.3 kHz, 385 taps
/// at 48 kHz (4 ms delay). Flat to 1.1 kHz (-1.2 dB at 1.2 kHz), and at
/// least 53 dB down from 1.5 kHz on, where the pad's 3 kHz would fold it.
const TAPS: usize = 385;
const CUTOFF_HZ: f64 = 1300.0;
const BETA: f64 = 5.0;
/// 48 kHz to the pad's 3 kHz.
#[cfg(test)]
const STEP: usize = 16;
const RATE: u32 = 48_000;

static FILTER: LazyLock<[f32; TAPS]> = LazyLock::new(|| {
    // The zeroth-order modified Bessel function of the first kind.
    let i0 = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while term > 1e-12 * sum {
            term *= (x / (2.0 * k)).powi(2);
            sum += term;
            k += 1.0;
        }
        sum
    };
    let middle = (TAPS - 1) as f64 / 2.0;
    let cut = 2.0 * CUTOFF_HZ / f64::from(RATE);
    let taps: Vec<f64> = (0..TAPS)
        .map(|n| {
            let m = n as f64 - middle;
            let sinc = if m == 0.0 { 1.0 } else { (std::f64::consts::PI * cut * m).sin() / (std::f64::consts::PI * cut * m) };
            let r = m / middle;
            sinc * i0(BETA * (1.0 - r * r).sqrt()) / i0(BETA)
        })
        .collect();
    let sum: f64 = taps.iter().sum();
    std::array::from_fn(|n| (taps[n] / sum) as f32)
});

/// One stream's way to the pad: per channel, clamped to -1..1 and
/// low-passed.
pub(crate) struct Band {
    /// Each channel's last [`TAPS`] samples, twice over (a window is then
    /// one slice, oldest first).
    history: Box<[[f32; 2 * TAPS]; 2]>,
    at: usize,
}

impl Band {
    pub(crate) fn new() -> Band {
        Band {
            history: Box::new([[0.0; 2 * TAPS]; 2]),
            at: 0,
        }
    }

    /// The pad's sample for the next stream frame.
    pub(crate) fn push(&mut self, frame: [f32; 2]) -> [f32; 2] {
        for (history, x) in self.history.iter_mut().zip(frame) {
            let x = if x.is_finite() { x.clamp(-1.0, 1.0) } else { 0.0 };
            history[self.at] = x;
            history[self.at + TAPS] = x;
        }
        self.at = (self.at + 1) % TAPS;
        let at = self.at;
        self.history.each_ref().map(|history| dot(&history[at..at + TAPS], &FILTER[..]).clamp(-1.0, 1.0))
    }

    pub(crate) fn reset(&mut self) {
        self.history.fill([0.0; 2 * TAPS]);
        self.at = 0;
    }
}

/// `a . b`, in eight lanes (vectorised).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a8.remainder().iter().zip(b8.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in a8.zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The gain at `hz` of what [`Band`] gives the pad, read the way the
    /// pad reads it (every 16th sample), against the input's.
    fn gain_db(hz: f64) -> f64 {
        let mut band = Band::new();
        let n = 48_000;
        let tone = |i: usize| 0.5 * (2.0 * std::f64::consts::PI * hz * i as f64 / 48_000.0).sin();
        let picked: Vec<f64> = (0..n).map(|i| f64::from(band.push([tone(i) as f32; 2])[0])).step_by(STEP).collect();
        // After the filter's start, the 3 kHz samples' power against the
        // tone's (0.125 for 0.5 amplitude).
        let tail = &picked[picked.len() / 2..];
        let power = tail.iter().map(|x| x * x).sum::<f64>() / tail.len() as f64;
        10.0 * (power / 0.125).log10()
    }

    #[test]
    fn passes_the_band_and_folds_nothing_back() {
        for hz in [30.0, 100.0, 250.0, 500.0, 1000.0] {
            let db = gain_db(hz);
            assert!(db.abs() < 0.3, "{hz} Hz: {db:.2} dB");
        }
        // Above 1.5 kHz the pad would read a tone folded below it.
        for hz in [1600.0, 2000.0, 2700.0, 3100.0, 4500.0, 9000.0] {
            let db = gain_db(hz);
            assert!(db < -38.0, "{hz} Hz folds back at {db:.1} dB");
        }
    }

    #[test]
    fn clamped_and_unity_at_rest() {
        // Clamped input never leaves -1..1.
        let mut band = Band::new();
        assert!((0..2000).map(|_| band.push([50.0, -50.0])).all(|s| s[0] <= 1.0 && s[1] >= -1.0));
        // A constant passes as it is, at full resolution (no 8-bit steps).
        let mut band = Band::new();
        let last = (0..2000).map(|_| band.push([0.003, -0.25])).last().unwrap();
        assert!((last[0] - 0.003).abs() < 1e-5 && (last[1] + 0.25).abs() < 1e-5, "{last:?}");
        // Quiet texture is kept: a -50 dB tone comes out, not rounded to 0.
        let mut band = Band::new();
        let tone = |i: usize| 0.003 * (2.0 * std::f32::consts::PI * 150.0 * i as f32 / 48_000.0).sin();
        let out: Vec<f32> = (0..9600).map(|i| band.push([tone(i); 2])[0]).collect();
        let peak = out[4800..].iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!((peak - 0.003).abs() < 2e-4, "{peak}");
    }

}
