//! The hardware search against the console's walk: the same random
//! triangles through `victory_shader::bvh::reference` (a structure in the
//! console's node format, walked with the node test) and through a host
//! BLAS + TLAS searched by the translator's inline-query compute shader
//! (`victory_shader::emit::nearest_hit_cs`).
//!
//! The tolerance (docs/rt-hardware-path.md, "Agreement"): both triangle
//! tests are watertight, but they do not round alike. Where both hit the
//! same triangle, the distance agrees to 1e-5 relative and the
//! barycentrics to 1e-4, both times `max(1, 0.1 / |cos|)` (`cos` between
//! the ray and the triangle's normal: rounding moves both by about
//! 1/|cos|, measured on an RTX 5080 down to cos 2e-4), and the face and
//! instance are the same. Any other
//! disagreement must be explained by a grazing ray (the hit one side
//! reports lies within 1e-4 of the triangle's edge or 1e-5 of the ray's
//! ends, or the ray runs within 0.06 degrees of the triangle's plane) or a
//! tie (two triangles within 1e-4 relative of each other's distance), and
//! such rays are at most 1% of all.

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use victory_shader::bvh::reference::{self, Hit, Random, Structure, TestRay, Triangle};
use victory_shader::emit::nearest_hit;

use super::*;

/// The triangles of one BLAS, instanced twice.
const TRIANGLES: usize = 512;
const RAYS: usize = 8192;
/// Instance 1's offset in x, and both instances' ids.
const SHIFT: f32 = 2.5;
const IDS: [u32; 2] = [7, 0x12_3456];

struct Gpu {
    device: ID3D12Device5,
    queue: ID3D12CommandQueue,
}

/// A hardware device of tier 1.1, or why there is none.
fn gpu() -> Result<Gpu, String> {
    // SAFETY: plain device creation.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(|e| e.to_string())?;
        let device = device.ok_or("no device")?;
        let tier = raytracing_tier(&device);
        if tier < TIER_1_1 {
            return Err(format!("DXR tier {tier}, not 1.1"));
        }
        let device: ID3D12Device5 = device.cast().map_err(|e| e.to_string())?;
        let queue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;
        Ok(Gpu { device, queue })
    }
}

/// An upload buffer holding `data`.
fn upload<T: Copy>(device: &ID3D12Device5, data: &[T]) -> ID3D12Resource {
    let bytes = size_of_val(data) as u64;
    let b = buffer(
        device,
        bytes,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )
    .expect("an upload buffer");
    // SAFETY: a mapped upload buffer of `bytes`.
    unsafe {
        let mut at = std::ptr::null_mut();
        b.Map(0, None, Some(&mut at)).expect("map");
        std::ptr::copy_nonoverlapping(data.as_ptr(), at.cast(), data.len());
        b.Unmap(0, None);
    }
    b
}

/// The compute pipeline for the inline-query shader and its root
/// signature: root SRVs t0 (the TLAS) and t1 (rays), root UAV u2, all in
/// space 1.
fn pipeline(device: &ID3D12Device5) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let param = |kind, register| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        param(D3D12_ROOT_PARAMETER_TYPE_SRV, u32::from(nearest_hit::SCENE)),
        param(D3D12_ROOT_PARAMETER_TYPE_SRV, u32::from(nearest_hit::RAYS)),
        param(D3D12_ROOT_PARAMETER_TYPE_UAV, u32::from(nearest_hit::RESULTS)),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let shader = victory_shader::emit::nearest_hit_cs();
    // SAFETY: descriptions and bytes that outlive the calls.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut error))
            .expect("a root signature");
        let blob = blob.expect("root signature bytes");
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).expect("root signature");
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.as_ptr().cast(),
                    BytecodeLength: shader.len(),
                },
                ..Default::default()
            })
            .expect("the host takes the inline-query shader");
        (root, pso)
    }
}

/// What the GPU found for each ray: the 8 result dwords.
fn trace_on_gpu(gpu: &Gpu, triangles: &[Triangle], rays: &[TestRay]) -> Vec<[u32; 8]> {
    let device = &gpu.device;
    let vertices: Vec<[f32; 3]> = triangles.iter().flatten().copied().collect();
    let vb = upload(device, &vertices);
    let packed: Vec<[f32; 8]> = rays
        .iter()
        .map(|(o, d, t0, t1)| [o[0], o[1], o[2], *t0, d[0], d[1], d[2], *t1])
        .collect();
    let rb = upload(device, &packed);
    let out_bytes = (rays.len() * 32) as u64;
    let out = buffer(
        device,
        out_bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
    .expect("results");
    let back = buffer(
        device,
        out_bytes,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .expect("read-back");
    let (root, pso) = pipeline(device);
    // SAFETY: recording and running one list on live objects, waited for
    // before anything it uses is dropped.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("allocator");
        let list: ID3D12GraphicsCommandList4 = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("list");
        let geometry = Triangles::float3(vb.GetGPUVirtualAddress(), vertices.len() as u32, 12);
        let blas = build_bottom(device, &list, &[geometry]).expect("a BLAS");
        let mut shifted = Instance::new(blas.address(), IDS[1]);
        shifted.transform[3] = SHIFT;
        let tlas = build_top(device, &list, &[Instance::new(blas.address(), IDS[0]), shifted])
            .expect("a TLAS");
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetComputeRootShaderResourceView(0, tlas.address());
        list.SetComputeRootShaderResourceView(1, rb.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        list.Dispatch((rays.len() as u32).div_ceil(nearest_hit::THREADS), 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&back, &out);
        list.Close().expect("close");
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        gpu.queue.Signal(&fence, 1).expect("signal");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("event on completion");
        WaitForSingleObject(event, INFINITE);
        let _ = CloseHandle(event);
        device.GetDeviceRemovedReason().expect("the device is still there");
        let mut at = std::ptr::null_mut();
        back.Map(0, None, Some(&mut at)).expect("map");
        let words = std::slice::from_raw_parts(at.cast::<[u32; 8]>(), rays.len()).to_vec();
        back.Unmap(0, None);
        drop((blas, tlas));
        words
    }
}

/// A GPU result as a hit, the primitive numbered as in the reference scene
/// (instance 1's triangles after instance 0's), and the instance id.
fn gpu_hit(w: &[u32; 8]) -> Option<(Hit, u32)> {
    if w[7] != victory_shader::emit::committed::TRIANGLE_HIT {
        return None;
    }
    let instance = w[4];
    assert!(instance < 2, "instance index {instance}");
    Some((
        Hit {
            t: f32::from_bits(w[0]),
            primitive: instance * TRIANGLES as u32 + w[1],
            barycentrics: [f32::from_bits(w[2]), f32::from_bits(w[3])],
            front: w[6] != 0,
        },
        w[5],
    ))
}

fn close(a: f32, b: f32, relative: f32) -> bool {
    (a - b).abs() <= relative * a.abs().max(b.abs()).max(1.0)
}

/// Whether hit `h` on triangle `t` is ill-conditioned: within 1e-4 of the
/// triangle's edge or 1e-5 of the ray's ends, or the ray within 0.06
/// degrees of the triangle's plane (|cos| < 1e-3 with its normal), where
/// rounding moves the distance and the weights by far more than at other
/// angles (ray 2594 of the first run: cos 2e-4, both sides 0.004 off the
/// f64 weights, in opposite directions).
fn grazing(h: &Hit, t: &Triangle, ray: &TestRay) -> bool {
    let [u, v] = h.barycentrics;
    let edge = u.min(v).min(1.0 - u - v);
    edge <= 1e-4
        || close(h.t, ray.3, 1e-5)
        || close(h.t, ray.2, 1e-5)
        || exact(t, ray)[3].abs() < 1e-3
}

/// The ray against triangle `t` in f64 (Moller-Trumbore): distance, the
/// weights of the second and third vertex, and the cosine between the ray
/// and the triangle's normal.
fn exact(t: &Triangle, ray: &TestRay) -> [f64; 4] {
    let v = |p: [f32; 3]| p.map(f64::from);
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross =
        |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (p0, d) = (v(ray.0), v(ray.1));
    let (e1, e2) = (sub(v(t[1]), v(t[0])), sub(v(t[2]), v(t[0])));
    let p = cross(d, e2);
    let det = dot(e1, p);
    let s = sub(p0, v(t[0]));
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let w = dot(d, q) / det;
    let n = cross(e1, e2);
    let cos = dot(n, d) / (dot(n, n) * dot(d, d)).sqrt();
    [dot(e2, q) / det, u, w, cos]
}

#[test]
fn the_rt_cores_find_what_the_consoles_walk_finds() {
    let gpu = match gpu() {
        Ok(g) => g,
        Err(why) => {
            eprintln!("skipped: no hardware ray tracing here ({why})");
            return;
        }
    };
    for seed in [0x0dd_ba11, 0x5eed, 0xfee1_600d] {
        agree(&gpu, seed);
    }
}

fn agree(gpu: &Gpu, seed: u64) {
    let mut r = Random::new(seed);
    let triangles = reference::random_triangles(&mut r, TRIANGLES);
    // The scene the TLAS makes: both instances.
    let mut scene = triangles.clone();
    scene.extend(triangles.iter().map(|t| t.map(|v| [v[0] + SHIFT, v[1], v[2]])));
    let rays = reference::random_rays(&mut r, RAYS, &scene);
    let structure = Structure::build(&scene);
    let results = trace_on_gpu(gpu, &triangles, &rays);

    let (mut hits, mut explained) = (0, 0);
    let mut unexplained = Vec::new();
    for (n, (ray, w)) in rays.iter().zip(&results).enumerate() {
        let want = structure.nearest(ray.0, ray.1, ray.2, ray.3);
        let got = gpu_hit(w);
        // A disagreement (different triangles, or a hit on one side only)
        // is fine where a grazing ray or a tie explains it.
        let fine = match (want, got) {
            (None, None) => continue,
            (Some(a), Some((b, id))) if a.primitive == b.primitive => {
                hits += 1;
                // Rounding moves the answer by about 1/|cos| (the angle
                // between the ray and the triangle's normal): the
                // tolerances widen for rays within 6 degrees of the plane.
                let cos = exact(&scene[a.primitive as usize], ray)[3].abs() as f32;
                let widen = (0.1 / cos.max(1e-4)).max(1.0);
                let same = close(a.t, b.t, 1e-5 * widen)
                    && (a.barycentrics[0] - b.barycentrics[0]).abs() <= 1e-4 * widen
                    && (a.barycentrics[1] - b.barycentrics[1]).abs() <= 1e-4 * widen
                    && a.front == b.front
                    && id == IDS[(a.primitive as usize) / TRIANGLES];
                if !same && grazing(&a, &scene[a.primitive as usize], ray) {
                    explained += 1;
                } else if !same {
                    let truth = exact(&scene[a.primitive as usize], ray);
                    unexplained.push(format!(
                        "ray {n} {ray:?}: walk {a:?}, GPU {b:?} id {id:#x}, f64 t u v cos {truth:?}"
                    ));
                }
                continue;
            }
            (Some(a), Some((b, _))) => {
                hits += 1;
                close(a.t, b.t, 1e-4)
                    || grazing(&a, &scene[a.primitive as usize], ray)
                    || grazing(&b, &scene[b.primitive as usize], ray)
            }
            (Some(a), None) => grazing(&a, &scene[a.primitive as usize], ray),
            (None, Some((b, _))) => grazing(&b, &scene[b.primitive as usize], ray),
        };
        if fine {
            explained += 1;
        } else {
            unexplained.push(format!("ray {n} {ray:?}: walk {want:?}, GPU {got:?}"));
        }
    }
    eprintln!("seed {seed:#x}: {hits} of {RAYS} rays hit; {explained} grazing or tied rays disagree");
    assert!(unexplained.is_empty(), "{} unexplained:\n{}", unexplained.len(), unexplained.join("\n"));
    assert!(explained * 100 <= RAYS, "{explained} grazing or tied disagreements");
    assert!(hits * 2 >= RAYS, "only {hits} hits: the scene or the rays are wrong");
}

/// The host scene until RT-HW-1 (`rt::scene`): an empty TLAS. It builds,
/// and a query of it misses every ray, which is what ray tracing off gives
/// the trace programs.
#[test]
fn an_empty_scene_builds_and_every_ray_misses() {
    let gpu = match gpu() {
        Ok(g) => g,
        Err(why) => {
            eprintln!("skipped: no hardware ray tracing here ({why})");
            return;
        }
    };
    let device: ID3D12Device = gpu.device.cast().expect("a device");
    let scene = super::empty_scene(&device).expect("the empty scene");
    assert_ne!(scene.tlas, 0);
    assert_ne!(scene.nodes, 0);
    let mut r = Random::new(0xe417);
    let triangles = reference::random_triangles(&mut r, 8);
    let rays = reference::random_rays(&mut r, 256, &triangles);
    let packed: Vec<[f32; 8]> = rays
        .iter()
        .map(|(o, d, t0, t1)| [o[0], o[1], o[2], *t0, d[0], d[1], d[2], *t1])
        .collect();
    for w in trace_scene(&gpu, scene.tlas, &packed) {
        assert_eq!(w[7], 0, "committed status of a ray into an empty scene: {w:x?}");
        assert_eq!(w[1], u32::MAX, "{w:x?}");
    }
}

/// The 8 result dwords of each of `rays` (packed as `nearest_hit::RAYS`
/// reads them) traced through the built TLAS at `tlas`.
fn trace_scene(gpu: &Gpu, tlas: u64, rays: &[[f32; 8]]) -> Vec<[u32; 8]> {
    let device = &gpu.device;
    let rb = upload(device, rays);
    let out_bytes = (rays.len() * 32) as u64;
    let out = buffer(
        device,
        out_bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
    .expect("results");
    let back = buffer(
        device,
        out_bytes,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .expect("read-back");
    let (root, pso) = pipeline(device);
    // SAFETY: one list on live objects, waited for before they are dropped.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("allocator");
        let list: ID3D12GraphicsCommandList4 = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("list");
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetComputeRootShaderResourceView(0, tlas);
        list.SetComputeRootShaderResourceView(1, rb.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        list.Dispatch((rays.len() as u32).div_ceil(nearest_hit::THREADS), 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&back, &out);
        list.Close().expect("close");
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        gpu.queue.Signal(&fence, 1).expect("signal");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("event on completion");
        WaitForSingleObject(event, INFINITE);
        let _ = CloseHandle(event);
        device.GetDeviceRemovedReason().expect("the device is still there");
        let mut at = std::ptr::null_mut();
        back.Map(0, None, Some(&mut at)).expect("map");
        let words = std::slice::from_raw_parts(at.cast::<[u32; 8]>(), rays.len()).to_vec();
        back.Unmap(0, None);
        words
    }
}
