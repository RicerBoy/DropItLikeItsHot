//! Rotational late reprojection, applied to scene colour before UI composition.
pub(super) mod combined;
use super::{View, held};
mod frames;
pub mod input;
mod ngx;
mod pose;
mod stats;
use super::{Camera, Dispatched, HostList, INPUT_REST, PICTURE_REST};
use crate::host::transition;
use crate::resource::HostTexture;
pub(crate) use frames::{Frame, Recording, Submission, take};
use std::path::Path;
use std::sync::{Arc, Mutex, atomic::Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[cfg(test)]
mod smoke;

fn choose_folder(
    enabled: bool,
    folder: Option<&str>,
    exists: impl Fn(&Path) -> bool,
) -> Option<&str> {
    let name = folder.filter(|name| enabled && Path::new(name).is_absolute())?;
    exists(&Path::new(name).join("nvngx_latewarp.dll")).then_some(name)
}

/// Our models keep priority. Only an explicit opt-in adds this directory to NGX.
pub(crate) fn model_folder() -> Option<&'static str> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let enabled = std::env::var_os("LARP_FRAME_WARP").is_some_and(|v| v == "1");
        let path = std::env::var("LARP_LATEWARP_PATH").ok();
        let selected = choose_folder(enabled, path.as_deref(), Path::is_file);
        if enabled && selected.is_none() {
            tracing::warn!("Reflex 2: no local Late Warp model in LARP_LATEWARP_PATH, leaving the display unchanged");
        }
        selected.map(str::to_owned)
    }).as_deref()
}

/// Enabled only when explicitly requested and the local model is available.
pub fn requested() -> bool {
    model_folder().is_some()
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The menu can pause correction without changing the driver's normal Reflex setting.
pub fn set(on: bool) {
    if requested() && ENABLED.swap(on, Relaxed) != on {
        stats::reset();
        tracing::info!(on, "Reflex 2: Frame Warp setting changed");
    }
}

pub fn enabled() -> bool {
    requested() && ENABLED.load(Relaxed)
}

/// With a separate title UI plane there is no need to infer text from pixels.
pub fn separate_ui() -> bool {
    requested() && crate::dlss::ngx().is_some() && (super::asked() == 0 || native_generator())
}

pub(crate) fn proof(frame: u64) -> bool {
    requested()
        && *stats::PROBE
        && crate::capture::folder().is_some()
        && crate::capture::listed(frame)
}

pub fn status() -> &'static str {
    if requested() { stats::status() } else { "" }
}

fn native_generator() -> bool {
    super::chosen() == super::Generator::Dlss && !crate::streamline::active()
}

fn collecting() -> bool {
    enabled()
        && !stats::FAILED.load(Relaxed)
        && crate::dlss::ngx().is_some()
        && frames::compatible(
            super::asked(),
            super::generated_each(),
            super::running(),
            crate::reflex::low_latency_active(),
            super::asked() > 0 && !native_generator(),
        )
}

pub(super) fn dispatched(list: &HostList, d: &Dispatched, sampled: Option<Camera>) {
    if collecting() {
        list.warp
            .record(list, d, sampled.or_else(super::camera_now));
    }
}

struct Surface {
    size: [u32; 2],
    format: DXGI_FORMAT,
    color: Option<ID3D12Resource>,
    output: ID3D12Resource,
    engine: Mutex<ngx::Backend>,
}

impl Surface {
    fn new(size: [u32; 2], format: DXGI_FORMAT, copy_scene: bool) -> Result<Arc<Self>, String> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let color = if copy_scene {
            Some(super::texture(&desc, D3D12_RESOURCE_STATE_COPY_DEST).ok_or("scene allocation")?)
        } else {
            None
        };
        let uav = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..desc
        };
        let output = super::texture(&uav, PICTURE_REST).ok_or("output allocation")?;
        Ok(Arc::new(Self {
            size,
            format,
            color,
            output,
            engine: Mutex::new(ngx::Backend::new()?),
        }))
    }

    fn warp(
        &self,
        shown: &HostTexture,
        copy: &HostList,
        inputs: &Frame,
        target: &View,
    ) -> Result<(), String> {
        let list = &copy.list;
        let (before, after) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let color = self.color.as_ref().ok_or("scene copy unavailable")?;
        // The shown resource may be typeless. A private typed copy also keeps
        // the title's original frame intact if the driver declines an evaluation.
        crate::barriers::record_textures(list, &before);
        // SAFETY: full-size, compatible single-sample textures. This direct
        // list and the producing list use the same ordered resource lifetimes.
        unsafe {
            list.CopyResource(color, &shown.texture);
        }
        crate::barriers::record_textures(list, &after);
        self.evaluate(list, color, dest, inputs, &inputs.view, target)
    }

    // Keep every unmodified input intact for the generator and the next
    // frame. The output is written, read and reused on one direct queue.
    fn evaluate(
        &self,
        list: &ID3D12GraphicsCommandList,
        source: &ID3D12Resource,
        rest: D3D12_RESOURCE_STATES,
        inputs: &Frame,
        rendered: &View,
        target: &View,
    ) -> Result<(), String> {
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        // SAFETY: the caller owns the source in its indicated rest state
        // and retains both textures and the depth until its submission retires.
        unsafe {
            if rest != INPUT_REST {
                list.ResourceBarrier(&[transition(source, rest, INPUT_REST)]);
            }
            list.ResourceBarrier(&[transition(&self.output, PICTURE_REST, write)]);
        }
        let result = held(&self.engine).evaluate(
            list,
            source,
            &inputs.depth,
            &self.output,
            self.size,
            inputs.render,
            inputs.inverted,
            target,
            rendered,
        );
        // SAFETY: put the input and output back even on a rejected evaluation.
        unsafe {
            list.ResourceBarrier(&[transition(&self.output, write, PICTURE_REST)]);
            if rest != INPUT_REST {
                list.ResourceBarrier(&[transition(source, INPUT_REST, rest)]);
            }
        }
        result
    }
}

#[derive(Default)]
struct State {
    tracker: pose::Tracker,
    surface: Option<Arc<Surface>>,
    last_frame: Option<u64>,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

pub(super) fn before_resize() {
    if requested() {
        stats::reset();
        frames::clear();
        *held(&STATE) = None;
    }
}

/// Called after selecting the final present list. No extra Present, pacing
/// thread or CPU wait. The layer's planes, overlays and screenshots follow.
pub(crate) fn record(
    copy: &HostList,
    shown: &HostTexture,
    layers: usize,
    format: DXGI_FORMAT,
    frame: u64,
    inputs: Option<Arc<Frame>>,
) -> Option<ID3D12Resource> {
    if !requested() {
        return None;
    }
    stats::report(frame);
    let inputs = inputs?;
    let desc = super::describe(&shown.texture).0;
    let size = [desc.Width as u32, desc.Height];
    let age = frame.saturating_sub(inputs.epoch);
    if !frames::eligible(
        super::generated_each() == 0 && collecting(),
        size,
        inputs.size,
        layers,
        age,
    ) || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.MipLevels != 1
        || desc.SampleDesc.Count != 1
    {
        stats::count(stats::MISMATCH);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(?size, expected=?inputs.size, layers, age,
            "Reflex 2: skipping unmatched picture, input epoch or UI planes")
        });
        return None;
    }
    let mut state = held(&STATE);
    let s = state.get_or_insert_with(State::default);
    if s.last_frame.replace(frame) != frame.checked_sub(1) {
        s.tracker = pose::Tracker::default();
    }
    let latest = input::latest();
    let Some(turn) = s.tracker.predict(&inputs.view, inputs.mark, latest) else {
        stats::count(stats::IDLE);
        return None;
    };
    let target = pose::rotate(&inputs.view, turn);
    if s.surface
        .as_ref()
        .is_none_or(|p| p.size != size || p.format != format)
    {
        match Surface::new(size, format, true) {
            Ok(p) => s.surface = Some(p),
            Err(why) => {
                stats::failed(&why);
                return None;
            }
        }
    }
    let p = s.surface.as_ref()?;
    // Retain the depth, intermediate image, output and NGX handle up to the
    // host's normal fence, including any failed or only partly recorded call.
    copy.hold(Box::new((inputs.clone(), p.clone())));
    if let Err(why) = p.warp(shown, copy, &inputs, &target) {
        stats::failed(&why);
        return None;
    }
    stats::applied(
        size,
        inputs.render,
        format.0,
        frame,
        latest.at.saturating_sub(inputs.mark.at),
        turn,
    );
    Some(p.output.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_existing_directory_only() {
        let path = r"C:\graphics\latewarp";
        assert_eq!(
            choose_folder(true, Some(path), |p| p
                == Path::new(path).join("nvngx_latewarp.dll")),
            Some(path)
        );
        for bad in ["", ".", r"..\vendor", r"C:bin", r"\bin"] {
            assert!(choose_folder(true, Some(bad), |_| true).is_none());
        }
        assert!(choose_folder(false, Some(path), |_| panic!("off must not search")).is_none());
        assert!(choose_folder(true, None, |_| panic!("no implicit search")).is_none());
        assert!(choose_folder(true, Some(path), |_| false).is_none());
    }
}
