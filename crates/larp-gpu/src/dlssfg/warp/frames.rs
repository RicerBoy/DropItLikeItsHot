//! One depth image per successful upscaler recording. The reference travels
//! with its host list through deferred submission. A present drains exactly
//! one batch, including presents skipped by the display or frame generation.
use super::{View, held, input, stats};
use crate::dlssfg::{self, Dispatched, INPUT_REST};
use crate::host::{HostList, transition};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

#[derive(Clone, Default)]
enum Batch<T> {
    #[default]
    Empty,
    One(T),
    Reject,
}

impl<T> Batch<T> {
    fn include(&mut self, other: Self) {
        *self = match (std::mem::take(self), other) {
            (Self::Empty, other) | (other, Self::Empty) => other,
            _ => Self::Reject,
        };
    }

    fn take(&mut self) -> Option<T> {
        match std::mem::take(self) {
            Self::One(frame) => Some(frame),
            _ => None,
        }
    }
}

pub(super) fn eligible(
    active: bool,
    picture: [u32; 2],
    expected: [u32; 2],
    layers: usize,
    age: u64,
) -> bool {
    active && picture == expected && !picture.contains(&0) && layers > 0 && (1..=2).contains(&age)
}

/// Only the native presenter owns both the generated pictures and their HUD.
/// Reject mismatched counts during a switch, allowing a hardware-capped rate.
pub(super) fn compatible(
    asked: u32,
    running: u32,
    active: Option<dlssfg::Generator>,
    low_latency: bool,
    proxy: bool,
) -> bool {
    low_latency
        && match active {
            None => asked == 0 && running == 0,
            Some(dlssfg::Generator::Dlss) => !proxy && (1..=asked).contains(&running),
            Some(_) => false,
        }
}

type Depth = Arc<ID3D12Resource>;
type Key = (u64, u32, i32);
static POOL: Mutex<(Key, Vec<Depth>)> = Mutex::new(((0, 0, 0), Vec::new()));

/// A held recording and an in-flight present both prevent reuse. If the
/// producer outruns all slots, skip the correction instead of waiting.
fn copy_depth(list: &HostList, d: &Dispatched) -> Option<Depth> {
    let depth = crate::resource::host_resource(d.depth)?;
    let (mut desc, key) = dlssfg::describe(depth);
    if d.render.contains(&0)
        || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Width < u64::from(d.render[0])
        || desc.Height < d.render[1]
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.MipLevels != 1
    {
        return None;
    }
    let copy = {
        let mut pool = held(&POOL);
        if pool.0 != key {
            *pool = (key, Vec::new());
        }
        if let Some(free) = pool.1.iter().find(|d| Arc::strong_count(d) == 1) {
            free.clone()
        } else if pool.1.len() < 6 {
            desc.Alignment = 0;
            desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            let made = Arc::new(dlssfg::texture(&desc, INPUT_REST)?);
            pool.1.push(made.clone());
            made
        } else {
            return None;
        }
    };
    // Same read and barriers as the upscaler-to-generator depth handoff.
    crate::list::uses(list, d.depth, 0x800);
    list.hold(Box::new(copy.clone()));
    // SAFETY: matching textures. The entire copy is recorded on the same
    // open list as its upscaler dispatch and the list retains the destination.
    unsafe {
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        list.list
            .ResourceBarrier(&[transition(&copy, INPUT_REST, dest)]);
        list.list.CopyResource(copy.as_ref(), depth);
        list.list
            .ResourceBarrier(&[transition(&copy, dest, INPUT_REST)]);
    }
    Some(copy)
}

pub(crate) struct Frame {
    pub(super) epoch: u64,
    pub(super) view: View,
    pub(super) mark: input::Snapshot,
    pub(super) size: [u32; 2],
    pub(super) render: [u32; 2],
    pub(super) inverted: bool,
    pub(super) depth: Depth,
}

type Frames = Batch<Arc<Frame>>;

#[derive(Default)]
pub(crate) struct Recording(OnceLock<Box<Mutex<Frames>>>);

impl Recording {
    pub(crate) fn clear(&self) {
        if let Some(slot) = self.0.get() {
            *held(slot) = Batch::Empty;
        }
    }

    pub(super) fn record(&self, list: &HostList, d: &Dispatched, camera: Option<dlssfg::Camera>) {
        let epoch = crate::queue::presented();
        let mark = input::dispatch();
        let next = if d.reset
            || !d.fov.is_finite()
            || !d.planes.iter().all(|x| x.is_finite())
            || !d.jitter.iter().all(|x| x.is_finite())
            || d.upscale.contains(&0)
        {
            stats::count(stats::RESET);
            Batch::Reject
        } else if mark.blocked {
            stats::count(stats::BLOCKED);
            Batch::Reject
        } else if let Some(view) =
            camera.and_then(|c| View::of(&c, d.planes, d.fov, d.depth_inverted))
        {
            if let Some(depth) = copy_depth(list, d) {
                stats::count(stats::RECORDED);
                Batch::One(Arc::new(Frame {
                    epoch,
                    mark,
                    view,
                    depth,
                    render: d.render,
                    size: d.upscale,
                    inverted: d.depth_inverted,
                }))
            } else {
                stats::count(stats::DEPTH);
                Batch::Reject
            }
        } else {
            stats::count(stats::CAMERA);
            Batch::Reject
        };
        let slot = self.0.get_or_init(|| Box::new(Mutex::new(Batch::Empty)));
        held(slot).include(next);
    }
}

static SUBMITTED: Mutex<Frames> = Mutex::new(Batch::Empty);

#[derive(Default)]
pub(crate) struct Submission(Frames);

impl Submission {
    pub(crate) fn include(&mut self, list: &HostList) {
        if let Some(record) = list.warp.0.get() {
            self.0.include(held(record).clone());
        }
    }

    pub(crate) fn sent(self) {
        if !matches!(self.0, Batch::Empty) {
            held(&SUBMITTED).include(self.0);
        }
    }
}

pub(crate) fn take() -> Option<Arc<Frame>> {
    if !super::requested() {
        return None;
    }
    let mut sent = held(&SUBMITTED);
    if matches!(*sent, Batch::Reject) {
        stats::count(stats::REJECTED);
    }
    sent.take()
}

pub(super) fn clear() {
    *held(&SUBMITTED) = Batch::Empty;
    held(&POOL).1.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_submission_is_consumed_exactly_once() {
        let mut batch = Batch::Empty;
        batch.include(Batch::One(3));
        assert_eq!(batch.take(), Some(3));
        assert_eq!(batch.take(), None);
        batch.include(Batch::One(5));
        batch.include(Batch::One(6));
        assert_eq!(batch.take(), None);
        batch.include(Batch::Reject);
        batch.include(Batch::One(7));
        assert_eq!(batch.take(), None);
    }
    #[test]
    fn a_reset_or_bad_recording_rejects_the_whole_batch_in_either_order() {
        let mut batch = Batch::One(1);
        batch.include(Batch::Reject);
        batch.include(Batch::Empty);
        assert!(batch.take().is_none());
        let mut nested = Batch::One(8);
        nested.include(Batch::One(9));
        batch.include(nested);
        batch.include(Batch::One(10));
        assert!(batch.take().is_none());
    }
    #[test]
    fn matching_planes_and_render_parameters_are_mandatory() {
        let size = [3840, 2160];
        assert!(eligible(true, size, size, 1, 1));
        assert!(!eligible(false, size, size, 1, 1));
        assert!(!eligible(true, size, size, 0, 1));
        assert!(!eligible(true, [1920, 1080], size, 1, 1));
        assert!(!eligible(true, size, size, 1, 3));
        assert!(!eligible(true, [0, 0], [0, 0], 1, 1));
    }
    #[test]
    fn only_a_native_dlss_batch_or_an_ordinary_frame_is_owned() {
        use dlssfg::Generator::*;
        assert!(compatible(0, 0, None, true, false));
        assert!(!compatible(0, 0, None, false, false));
        for each in 1..=dlssfg::MOST_GENERATED {
            assert!(compatible(each, each, Some(Dlss), true, false));
            assert!(compatible(each, 1, Some(Dlss), true, false));
            assert!(!compatible(each, each, Some(Dlss), false, false));
            assert!(!compatible(each, each, Some(Dlss), true, true));
            assert!(!compatible(each, 0, None, true, false));
            assert!(!compatible(0, each, Some(Dlss), true, false));
            assert!(!compatible(each, each + 1, Some(Dlss), true, false));
            for active in [None, Some(Fsr), Some(Mvfg), Some(Ditto), Some(Skodar)] {
                assert!(!compatible(each, each, active, true, false));
            }
        }
    }
}
