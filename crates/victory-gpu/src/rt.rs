//! Ray tracing on the host's RT cores (DXR): what the hardware path for the
//! console's ray tracing builds on (docs/rt-hardware-path.md, RT-HW-0).
//!
//! The console's ray tracing is one instruction (`image_bvh_intersect_ray`:
//! one ray against one node of the title's own structure); the walk is the
//! title's shader code and the structure is built by the title's builder
//! programs in title memory. D3D12 has no per-node test, only a whole
//! search of a structure its driver builds: a bottom-level structure
//! (BLAS) over triangles, a top-level one (TLAS) over instances of BLASes,
//! searched with an inline `RayQuery` (tier 1.1). So the hardware path
//! builds host structures from the geometry the title feeds its builder
//! (RT-HW-1), replaces each trace program's walk with a query (RT-HW-2,
//! `victory_shader::emit::nearest_hit_cs` has the shape), and maps the
//! results back.
//!
//! Here: the host's tier ([`raytracing_tier`]), the switch
//! ([`requested`], [`enabled`]: `VICTORY_RT_HW=1` on a tier 1.1 GPU,
//! default off; without it ray tracing is off, never emulated), and the
//! builds ([`build_bottom`], [`build_top`]) recorded on a caller's list.
//! Compaction and updates are not done (structures are built for fast
//! trace, at their prebuild maximum size).
//!
//! [`capture`] (RT-HW-1): the structure builder's dispatches recorded, and
//! host structures built from the title's structures in its memory.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// `D3D12_RAYTRACING_TIER_1_0`.
pub const TIER_1_0: i32 = D3D12_RAYTRACING_TIER_1_0.0;
/// `D3D12_RAYTRACING_TIER_1_1`: inline ray queries.
pub const TIER_1_1: i32 = D3D12_RAYTRACING_TIER_1_1.0;

/// The device's DXR tier (`D3D12_FEATURE_D3D12_OPTIONS5.RaytracingTier`):
/// 0 none, [`TIER_1_0`], [`TIER_1_1`]; 0 if the query fails.
pub fn raytracing_tier(device: &ID3D12Device) -> i32 {
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: writes `o5` of the given size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
    };
    if ok { o5.RaytracingTier.0 } else { 0 }
}

/// Whether the hardware ray-tracing path is asked for: `VICTORY_RT_HW=1`
/// (default off).
pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_HW").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the hardware path runs: [`requested`] and a host GPU of tier 1.1.
/// Asked for on a GPU without it, ray tracing stays off (logged once).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !requested() {
            return false;
        }
        let tier = crate::host::host().map_or(0, |h| h.raytracing_tier());
        let on = tier >= TIER_1_1;
        if !on {
            tracing::warn!(tier, "VICTORY_RT_HW=1 but the host GPU has no DXR tier 1.1: ray tracing stays off");
        }
        on
    })
}

/// One triangle geometry of a bottom-level structure: GPU addresses of
/// buffers in a state the build may read (non-pixel shader resource;
/// upload-heap buffers are).
#[derive(Debug, Clone, Copy)]
pub struct Triangles {
    pub vertices: u64,
    pub vertex_count: u32,
    pub stride: u64,
    /// `R32G32B32_FLOAT`, or another position format D3D12 builds from.
    pub vertex_format: DXGI_FORMAT,
    /// 0: none (vertices in threes).
    pub indices: u64,
    pub index_count: u32,
    /// `R16_UINT` or `R32_UINT` (`UNKNOWN` without indices).
    pub index_format: DXGI_FORMAT,
    /// 0, or the address of a 3x4 row-major float transform.
    pub transform: u64,
    /// Opaque geometry (no any-hit decisions: `Proceed` returns false).
    pub opaque: bool,
}

impl Triangles {
    /// Unindexed, opaque triangles of float3 positions `stride` bytes apart.
    pub fn float3(vertices: u64, vertex_count: u32, stride: u64) -> Self {
        Triangles {
            vertices,
            vertex_count,
            stride,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            indices: 0,
            index_count: 0,
            index_format: DXGI_FORMAT_UNKNOWN,
            transform: 0,
            opaque: true,
        }
    }

    fn desc(&self) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: if self.opaque {
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
            } else {
                D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
            },
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: self.transform,
                    IndexFormat: if self.indices == 0 {
                        DXGI_FORMAT_UNKNOWN
                    } else {
                        self.index_format
                    },
                    VertexFormat: self.vertex_format,
                    IndexCount: if self.indices == 0 { 0 } else { self.index_count },
                    VertexCount: self.vertex_count,
                    IndexBuffer: self.indices,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: self.vertices,
                        StrideInBytes: self.stride,
                    },
                },
            },
        }
    }
}

/// One instance of a top-level structure.
#[derive(Debug, Clone, Copy)]
pub struct Instance {
    /// Object to world, 3x4 row-major.
    pub transform: [f32; 12],
    /// `InstanceID()` (24 bits).
    pub id: u32,
    /// Instance mask (rays with no bit in common skip it).
    pub mask: u8,
    /// `InstanceContributionToHitGroupIndex` (24 bits).
    pub hit_group: u32,
    /// `D3D12_RAYTRACING_INSTANCE_FLAG_*` (8 bits).
    pub flags: u32,
    /// The bottom-level structure's GPU address.
    pub structure: u64,
}

impl Instance {
    pub const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    /// `structure` untransformed, mask 0xff, no flags.
    pub fn new(structure: u64, id: u32) -> Self {
        Instance {
            transform: Self::IDENTITY,
            id,
            mask: 0xff,
            hit_group: 0,
            flags: 0,
            structure,
        }
    }

    /// The instance as D3D12 reads it.
    pub fn desc(&self) -> D3D12_RAYTRACING_INSTANCE_DESC {
        D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: self.transform,
            _bitfield1: (self.id & 0xff_ffff) | u32::from(self.mask) << 24,
            _bitfield2: (self.hit_group & 0xff_ffff) | (self.flags & 0xff) << 24,
            AccelerationStructure: self.structure,
        }
    }
}

/// A built (or recorded) structure and the buffers its build reads, which
/// must live until the GPU has run the build.
pub struct AccelerationStructure {
    /// In `RAYTRACING_ACCELERATION_STRUCTURE` state for good.
    pub result: ID3D12Resource,
    /// The result's size in bytes.
    pub size: u64,
    scratch: Option<ID3D12Resource>,
    instances: Option<ID3D12Resource>,
}

impl AccelerationStructure {
    /// What a trace binds (`SetComputeRootShaderResourceView`) and a TLAS
    /// instance names.
    pub fn address(&self) -> u64 {
        // SAFETY: a plain query on a live buffer.
        unsafe { self.result.GetGPUVirtualAddress() }
    }

    /// Lets go of the scratch and instance buffers; only once the GPU has
    /// run the build.
    pub fn release_build_buffers(&mut self) {
        self.scratch = None;
        self.instances = None;
    }
}

/// A committed buffer of `size` bytes.
fn buffer(
    device: &ID3D12Device5,
    size: u64,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions; the out pointer is ours.
    unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// A UAV barrier on `resource` (a structure written by a build, before a
/// build or trace reads it).
pub fn uav_barrier(list: &ID3D12GraphicsCommandList4, resource: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    };
    // SAFETY: a recording list and a live resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Records the build of `inputs` on `list`: result and scratch buffers at
/// the prebuild sizes, then a UAV barrier on the result.
fn build(
    device: &ID3D12Device5,
    list: &ID3D12GraphicsCommandList4,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    instances: Option<ID3D12Resource>,
) -> windows::core::Result<AccelerationStructure> {
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: the inputs point at descriptions that outlive the call.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        return Err(windows::core::Error::empty());
    }
    let align = u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
    let size = info.ResultDataMaxSizeInBytes.next_multiple_of(align);
    let result = buffer(
        device,
        size,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )?;
    let scratch = buffer(
        device,
        info.ScratchDataSizeInBytes.next_multiple_of(align),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    // SAFETY: live buffers of the prebuild sizes; the inputs outlive the
    // recording (D3D12 reads the descriptions at record time, the buffers
    // they name at run time, which the returned structure keeps).
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: result.GetGPUVirtualAddress(),
            Inputs: *inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        list.BuildRaytracingAccelerationStructure(&desc, None);
    }
    uav_barrier(list, &result);
    Ok(AccelerationStructure {
        result,
        size,
        scratch: Some(scratch),
        instances,
    })
}

/// Records a bottom-level structure over `geometries` on `list` (built for
/// fast trace).
pub fn build_bottom(
    device: &ID3D12Device5,
    list: &ID3D12GraphicsCommandList4,
    geometries: &[Triangles],
) -> windows::core::Result<AccelerationStructure> {
    let descs: Vec<_> = geometries.iter().map(Triangles::desc).collect();
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: descs.as_ptr(),
        },
    };
    build(device, list, &inputs, None)
}

/// Records a top-level structure over `instances` on `list`; their
/// bottom-level structures must be built before it runs (each build ends
/// with a UAV barrier on its result).
pub fn build_top(
    device: &ID3D12Device5,
    list: &ID3D12GraphicsCommandList4,
    instances: &[Instance],
) -> windows::core::Result<AccelerationStructure> {
    let descs: Vec<D3D12_RAYTRACING_INSTANCE_DESC> = instances.iter().map(Instance::desc).collect();
    let bytes = size_of_val(descs.as_slice()) as u64;
    let upload = buffer(
        device,
        bytes,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    // SAFETY: an upload buffer of `bytes`, mapped and written once.
    let address = unsafe {
        let mut at = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut at))?;
        std::ptr::copy_nonoverlapping(descs.as_ptr(), at.cast(), descs.len());
        upload.Unmap(0, None);
        upload.GetGPUVirtualAddress()
    };
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            InstanceDescs: address,
        },
    };
    build(device, list, &inputs, Some(upload))
}

pub(crate) mod capture;
pub(crate) mod decode;
/// What the translated trace programs search (RT-HW-2): the TLAS bound
/// at `victory_shader::emit::SLOT_SCENE` and its node table at
/// `SLOT_SCENE_NODES` (entry instance id + primitive index, 8 bytes, dword
/// 0 the console node pointer of that triangle), GPU addresses.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scene {
    pub tlas: u64,
    pub nodes: u64,
}

/// The scene built from the title's structures (RT-HW-3,
/// [`capture::frame_end`]); `None` until one is.
static LIVE: std::sync::Mutex<Option<Scene>> = std::sync::Mutex::new(None);

/// The capture puts in the scene the walks search from now on (`None`:
/// the empty one). What the one before named is kept by the caller for a
/// few presents: lists recorded with it may not have been sent yet.
pub(crate) fn set_scene(scene: Option<Scene>) {
    *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = scene;
}

/// The scene the trace programs on the RT cores search: the one built
/// from the title's structures ([`set_scene`]), else an empty one made
/// once (every ray misses, as with ray tracing off; the node table is one
/// zero entry). `None` if neither could be made (logged once); a trace
/// program that needs it is then not run.
pub(crate) fn scene() -> Option<Scene> {
    if let Some(scene) = *LIVE.lock().unwrap_or_else(|e| e.into_inner()) {
        return Some(scene);
    }
    static EMPTY: std::sync::OnceLock<Option<Scene>> = std::sync::OnceLock::new();
    *EMPTY.get_or_init(|| {
        let host = crate::host::host()?;
        match empty_scene(&host.device) {
            Ok(scene) => {
                tracing::info!(
                    tlas = format_args!("{:#x}", scene.tlas),
                    "ray tracing on the RT cores: empty host scene until one is built from the title's structures (RT-HW-3); every ray misses"
                );
                Some(scene)
            }
            Err(error) => {
                tracing::warn!(%error, "no host ray-tracing scene: trace programs on the RT cores are not run");
                None
            }
        }
    })
}

/// An empty TLAS and a node table of one zero entry, built on a queue of
/// their own and waited for. They live as long as the process.
fn empty_scene(device: &ID3D12Device) -> windows::core::Result<Scene> {
    use windows::core::Interface;
    let device5: ID3D12Device5 = device.cast()?;
    // SAFETY: plain D3D12 calls on live objects; the list is waited for
    // before its buffers are let go of.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList4 =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        let mut top = build_top(&device5, &list, &[])?;
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.Signal(&fence, 1)?;
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason()?;
            std::thread::yield_now();
        }
        top.release_build_buffers();
        let nodes = buffer(
            &device5,
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut at = std::ptr::null_mut();
        nodes.Map(0, None, Some(&mut at))?;
        std::ptr::write_bytes(at.cast::<u8>(), 0, 256);
        nodes.Unmap(0, None);
        let scene = Scene {
            tlas: top.address(),
            nodes: nodes.GetGPUVirtualAddress(),
        };
        // For the life of the process.
        std::mem::forget(top);
        std::mem::forget(nodes);
        Ok(scene)
    }
}

#[cfg(test)]
mod tests;
