//! Scene-only correction on the native DLSS display path. A generation
//! shares one camera interval. Its individual presents sample input again.
//! Never submit a warped view to the generator, or warp a composited HUD.
use super::{Frame, Surface, View, collecting, frames, held, input, pose, stats};
use crate::dlssfg::{Generator, PICTURE_REST, Pictures, Shown};
use std::sync::{
    Arc, Mutex, Once,
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
};
use windows::Win32::Graphics::Direct3D12::{ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

mod proof;
pub(in crate::dlssfg) use proof::Proof;

type Output = Arc<Mutex<Option<Arc<Surface>>>>;

#[derive(Default)]
pub(in crate::dlssfg) struct History {
    last: Option<u64>,
    tracker: pose::Tracker,
    output: Option<Output>,
}

pub(in crate::dlssfg) struct Batch {
    number: u64,
    frame: Arc<Frame>,
    earlier: View,
    calibration: pose::Tracker,
    each: usize,
    capture: bool,
    claimed: AtomicBool,
    output: Output,
}

pub(in crate::dlssfg) struct Interval<'a> {
    pub number: u64,
    pub frame: Option<&'a Arc<Frame>>,
    pub pictures: &'a Pictures,
    pub render: [u32; 2],
    pub earlier: View,
    pub view: View,
    pub reset: bool,
    pub generator: Generator,
}

impl History {
    pub(in crate::dlssfg) fn prepare(&mut self, interval: Interval<'_>) -> Option<Arc<Batch>> {
        let Interval {
            number,
            frame,
            pictures,
            render,
            earlier,
            view,
            reset,
            generator,
        } = interval;
        if !super::requested() {
            return None;
        }
        stats::report(number);
        if reset || generator != Generator::Dlss || !collecting() {
            *self = Self::default();
            return None;
        }
        let frame = frame?;
        let (w, h, _) = pictures.made_for;
        let age = number.saturating_sub(frame.epoch);
        if !frames::eligible(true, [w, h], frame.size, pictures.over.len(), age)
            || frame.render != render
            || frame.view.to_world != view.to_world
            || frame.view.to_clip != view.to_clip
            || pictures.generated.is_empty()
        {
            stats::count(stats::MISMATCH);
            return None;
        }
        if self.last.replace(number) != number.checked_sub(1) {
            self.tracker = pose::Tracker::default();
        }
        // Advance the history exactly once. Clones use the identical prior
        // frame even when a pacer drops a picture or delays the last one.
        let calibration = self.tracker;
        self.tracker.predict(&view, frame.mark, frame.mark);
        Some(Arc::new(Batch {
            number,
            frame: frame.clone(),
            earlier,
            calibration,
            each: pictures.generated.len(),
            capture: super::proof(number),
            claimed: AtomicBool::new(false),
            output: self.output.get_or_insert_with(Output::default).clone(),
        }))
    }
}

/// Fraction of the render interval between the source picture and its
/// closing real frame. This depends on the generator's index, never on
/// how many pictures the pacer actually managed to show.
fn remaining(shown: Shown, each: usize) -> Option<f64> {
    match shown {
        Shown::Kept => Some(0.),
        Shown::Generated(index) if index < each => Some((each - index) as f64 / (each as f64 + 1.)),
        Shown::Generated(_) => None,
    }
}

/// Keep both the depth and NGX resources alive through the consuming
/// queue's fence, even if the driver returned an error while recording.
pub(in crate::dlssfg) struct Draw {
    batch: Arc<Batch>,
    surface: Arc<Surface>,
    ok: bool,
    turn: [f64; 2],
    age: u64,
    shown: Shown,
}

static INTERPOLATED: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts() -> (u64, u64) {
    (INTERPOLATED.swap(0, Relaxed), KEPT.swap(0, Relaxed))
}

impl Draw {
    pub(in crate::dlssfg) fn corrected(&self) -> Option<&ID3D12Resource> {
        self.ok.then_some(&self.surface.output)
    }

    pub(in crate::dlssfg) fn submitted(&self) {
        if !self.ok {
            return;
        }
        let batch = &self.batch;
        let generated = matches!(self.shown, Shown::Generated(_));
        static FIRST_REAL: Once = Once::new();
        static FIRST_GENERATED: Once = Once::new();
        let (first, counter) = if generated {
            (&FIRST_GENERATED, &INTERPOLATED)
        } else {
            (&FIRST_REAL, &KEPT)
        };
        if *stats::PROBE {
            counter.fetch_add(1, Relaxed);
        }
        first.call_once(|| {
            tracing::info!(
                frame = batch.number,
                generated,
                generated_each = batch.each,
                "Reflex 2: native DLSS display correction submitted before HUD"
            )
        });
        stats::applied(
            batch.frame.size,
            batch.frame.render,
            self.surface.format.0,
            batch.number,
            self.age,
            self.turn,
        );
    }
}

impl Batch {
    pub(in crate::dlssfg) fn record(
        self: &Arc<Self>,
        list: &ID3D12GraphicsCommandList,
        source: &ID3D12Resource,
        format: DXGI_FORMAT,
        shown: Shown,
    ) -> Option<Draw> {
        if !collecting() || crate::dlssfg::generated_each() as usize != self.each {
            return None;
        }
        let left = remaining(shown, self.each)?;
        let inputs = &self.frame;
        let now = input::latest();
        let mut tracker = self.calibration;
        let Some(turn) = tracker.predict_for(&inputs.view, inputs.mark, now, left) else {
            stats::count(stats::IDLE);
            return None;
        };
        // Only the rotational part of the intermediate camera is estimated.
        // Its translation, projection and guides remain the real frame's.
        let view = if left == 0. {
            inputs.view
        } else {
            let (yaw, pitch, _) = pose::observed_camera_delta(&self.earlier, &inputs.view);
            pose::rotate(&inputs.view, [-left * yaw, -left * pitch])
        };
        let target = pose::rotate(&view, turn);
        let surface = {
            let mut active = held(&self.output);
            if active
                .as_ref()
                .is_none_or(|p| p.size != inputs.size || p.format != format)
            {
                match Surface::new(inputs.size, format, false) {
                    Ok(p) => *active = Some(p),
                    Err(why) => {
                        stats::failed(&why);
                        return None;
                    }
                }
            }
            active.as_ref()?.clone()
        };
        let result = surface.evaluate(list, source, PICTURE_REST, inputs, &view, &target);
        if let Err(why) = &result {
            stats::failed(why);
        }
        Some(Draw {
            batch: self.clone(),
            surface,
            ok: result.is_ok(),
            turn,
            age: now.at.saturating_sub(inputs.mark.at),
            shown,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pacer_can_skip_pictures_without_retiming_the_others() {
        for each in 1..=crate::dlssfg::MOST_GENERATED as usize {
            let mut prior = 1.;
            for i in 0..each {
                let left = remaining(Shown::Generated(i), each).unwrap();
                assert!(left < prior && left > 0.);
                assert!(((1. - left) * (each + 1) as f64 - (i + 1) as f64).abs() < 1e-9);
                prior = left;
            }
            assert_eq!(remaining(Shown::Generated(each), each), None);
            assert_eq!(remaining(Shown::Kept, each), Some(0.));
        }
        assert_eq!(remaining(Shown::Generated(0), 0), None);
    }
}
