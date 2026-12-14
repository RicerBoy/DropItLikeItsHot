//! Opt-in, same-picture readbacks. Normal screenshots still follow the
//! title's ordinary capture route. The pacer never waits for a readback.
use super::{Batch, Shown};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use windows::Win32::Graphics::Direct3D12::*;

type Readback = (ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);
static BUSY: AtomicBool = AtomicBool::new(false);

pub(in crate::dlssfg) struct Proof {
    number: u64,
    shown: Shown,
    before: Option<Readback>,
    after: Option<Readback>,
    corrected: bool,
}

impl Drop for Proof {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

impl Proof {
    pub(in crate::dlssfg) fn begin(batch: &Batch, shown: Shown, corrected: bool) -> Option<Self> {
        if !batch.capture
            || batch.claimed.swap(true, Ordering::Relaxed)
            || BUSY.swap(true, Ordering::AcqRel)
        {
            return None;
        }
        Some(Self {
            number: batch.number,
            shown,
            before: None,
            after: None,
            corrected,
        })
    }

    pub(in crate::dlssfg) fn reference(&mut self, image: Option<Readback>) {
        self.before = image;
    }

    pub(in crate::dlssfg) fn displayed(&mut self, image: Option<Readback>) {
        self.after = image;
    }

    pub(in crate::dlssfg) fn submitted(self: Arc<Self>, fence: &ID3D12Fence, value: u64) {
        let fence = fence.clone();
        let worker = std::thread::Builder::new()
            .name("frame-warp-readback".into())
            .spawn(move || {
                let start = Instant::now();
                loop {
                    // SAFETY: the submitter signalled this queue's fence after
                    // both copies. The worker and submitted list retain the buffers.
                    let done = unsafe { fence.GetCompletedValue() };
                    if done == u64::MAX || start.elapsed() > Duration::from_secs(5) {
                        tracing::warn!(
                            frame = self.number,
                            "Reflex 2: discarded an incomplete capture"
                        );
                        return;
                    }
                    if done >= value {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                let generated_index = match self.shown {
                    Shown::Generated(i) => Some(i),
                    Shown::Kept => None,
                };
                if let Some((buffer, footprint)) = &self.after {
                    let paired = self.corrected && self.before.is_some();
                    tracing::info!(
                        frame = self.number,
                        ?generated_index,
                        paired,
                        "Reflex 2: DLSS display readback completed"
                    );
                    if let Some((b, f)) = &self.before {
                        crate::capture::warp_picture(self.number, "before", b, f);
                    }
                    crate::capture::warp_display(self.number, self.corrected, buffer, footprint);
                }
            });
        if let Err(error) = worker {
            tracing::warn!(%error,"Reflex 2: could not start capture writer");
        }
    }
}
