//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
pub mod device;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod diagstream;
#[cfg(windows)]
mod dirty;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod dxc;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg_attr(not(windows), allow(dead_code))]
mod heap_pass;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod over;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(any(test, all(windows, feature = "diagnostics")))]
mod replay;
pub mod resource;
pub mod root;
#[cfg(windows)]
pub mod rt;
#[cfg(windows)]
mod census;
#[cfg(windows)]
mod wccheck;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
pub mod signature;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
#[derive(Debug, Clone, Copy)]
pub struct GpuInfo {
    pub mesh_shaders: bool,
    /// The host's DXR tier (0 none, 10 tier 1.0, 11 tier 1.1).
    pub raytracing_tier: i32,
}

#[cfg(windows)]
pub fn gpu_info() -> Option<GpuInfo> {
    let h = host::host()?;
    Some(GpuInfo {
        mesh_shaders: h.mesh_shaders(),
        raytracing_tier: h.raytracing_tier(),
    })
}

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use census::title_memory_reserved;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use watch::{
    title_memory_reading, title_memory_remapped, title_memory_remapping, writing as kernel_will_write,
};

#[cfg(all(windows, feature = "diagnostics"))]
mod alloc_failure;

/// Total installed physical RAM in bytes, queried once from the OS.
#[cfg(windows)]
pub(crate) fn total_system_ram_bytes() -> Option<u64> {
    static TOTAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(|| {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
        (ok && m.ullTotalPhys > 0).then_some(m.ullTotalPhys)
    })
}
