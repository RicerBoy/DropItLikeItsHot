//! RT-HW-2 end to end: a trace program's traversal loop, the console's
//! way (a stack in LDS, boxes nearest first, the extent cut to the nearest
//! hit so far, the hit's node pointer, distance and barycentrics left in
//! registers), written in GFX10 code, lowered twice:
//!
//! - with the node test emulated (the unit tests' reference, never the
//!   game's), walking a structure in the console's node format;
//! - with ray queries ([`super::ray_queries`]): the loop is recognised
//!   ([`super::walk`]) and its node tests are answered by the RT cores from
//!   a BLAS/TLAS over the same triangles, and the scene's node table maps
//!   what they find back to the console's node pointers.
//!
//! Both run on the card; the walk's outputs must agree within the
//! tolerance RT-HW-0 measured (docs/rt-hardware-path.md).

use std::collections::HashMap;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower::intersect::{TEST_EMULATED, TEST_HARDWARE};
use super::{HostShader, SLOT_SCENE, SLOT_SCENE_NODES, lower, take_walk_notes, validator, walk};
use crate::bvh::reference::{Random, Structure, TestRay, Triangle, random_rays, random_triangles};
use crate::bvh::{self, Ray};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

/// Threads of the one group.
const THREADS: u32 = 32;
/// Bytes of a thread's record: the root pointer (two dwords), the ray's
/// extent, origin, direction and inverse direction.
const RECORD: u32 = 64;
/// LDS bytes of a thread's stack.
const STACK: u32 = 128;

// GFX10 encodings (the fields as `gfx10::fields` decodes them).
const VCC: u32 = 106;
const EXEC: u32 = 126;
/// A VGPR as a 9-bit source operand.
const fn v(n: u32) -> u32 {
    256 + n
}
/// Inline integer constants as source operands.
const fn k(n: i32) -> u32 {
    if n >= 0 { 128 + n as u32 } else { 192 + (-n) as u32 }
}
const fn sop1(op: u32, sdst: u32, s0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | s0
}
const fn sop2(op: u32, sdst: u32, s0: u32, s1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | s1 << 8 | s0
}
const fn vop1(op: u32, vdst: u32, s0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | s0
}
const fn vop2(op: u32, vdst: u32, s0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | s0
}
/// A compare writing VCC.
const fn vopc(op: u32, s0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | s0
}
/// A compare writing SGPR `sdst` (VOP3).
const fn vop3c(op: u32, sdst: u32, s0: u32, s1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | sdst, s0 | s1 << 9]
}
const fn ds(op: u32, addr: u32, data0: u32, vdst: u32) -> [u32; 2] {
    [0xD800_0000 | op << 18, addr | data0 << 8 | vdst << 24]
}
const S_MOV_B32: u32 = 0x03;
const S_AND_SAVEEXEC_B32: u32 = 0x3c;
const S_AND_B32: u32 = 0x0e;
const S_ANDN2_B32: u32 = 0x14;
const V_MOV_B32: u32 = 0x01;
const V_RCP_F32: u32 = 0x2a;
const V_CNDMASK_B32: u32 = 0x01;
const V_MUL_F32: u32 = 0x08;
const V_LSHLREV_B32: u32 = 0x1a;
const V_AND_B32: u32 = 0x1b;
const V_ADD_NC_U32: u32 = 0x25;
const V_CMP_LT_F32: u32 = 0x01;
const V_CMP_LE_F32: u32 = 0x03;
const V_CMP_EQ_U32: u32 = 0xc2;
const V_CMP_GT_U32: u32 = 0xc4;
const V_CMP_NE_U32: u32 = 0xc5;
const DS_WRITE_B32: u32 = 0x0d;
const DS_READ_B32: u32 = 0x36;

/// Words with labels for the two branches.
#[derive(Default)]
struct Asm {
    w: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    /// (word index of a branch, its target)
    fixups: Vec<(usize, &'static str)>,
}

impl Asm {
    fn put(&mut self, words: &[u32]) {
        self.w.extend_from_slice(words);
    }
    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.w.len());
    }
    /// `s_branch` (2) or `s_cbranch_execz` (8) to `to`.
    fn branch(&mut self, op: u32, to: &'static str) {
        self.fixups.push((self.w.len(), to));
        self.w.push(0xBF80_0000 | op << 16);
    }
    fn finish(mut self) -> Vec<u32> {
        for (at, to) in &self.fixups {
            let delta = self.labels[to] as i64 - (*at as i64 + 1);
            self.w[*at] |= (delta as i16 as u16) as u32;
        }
        self.w
    }
}

/// How the walk is changed, for the recogniser's refusals.
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    /// The console's walk.
    Walk,
    /// A shadow ray's walk: done at the first hit it accepts (any hit).
    Shadow,
    /// The pointer of the next node read from the node buffer instead of
    /// the stack: not a walk to the nodes the test names.
    FromMemory,
}

/// The program: thread n walks from the root in its record with its ray
/// (v1 node, v3 extent = the nearest hit so far, v4-v12 the ray), pushing
/// a box's children farthest first so the nearest is tested next, keeping
/// the nearest triangle hit in (v3, v17 its node pointer, v18 v19 its
/// barycentrics; none: the extent, -1, 0, 0), and stores those four
/// dwords to the UAV at 16 bytes a thread. `wide`: the 64-bit form of the
/// test (the pointer's high dword in v2, 0).
fn program(shape: Shape, wide: bool) -> Vec<u32> {
    use Shape::*;
    let mut a = Asm::default();
    a.put(&[
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xF408_0402,
        0xFA00_0040, // s_load_dwordx4 s[16:19], s[4:5], 0x40
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
    ]);
    a.put(&[
        vop1(V_MOV_B32, 17, k(-1)),
        vop1(V_MOV_B32, 18, k(0)),
        vop1(V_MOV_B32, 19, k(0)),
        vop2(V_LSHLREV_B32, 21, k(7), 0), // the stack's base, v0 * 128
        vop1(V_MOV_B32, 22, v(21)),       // the stack's top
        sop1(S_MOV_B32, 20, EXEC),
    ]);
    a.label("loop");
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[16:19]
        a.put(&[0xF19C_9F07, 0x0004_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[16:19]
        a.put(&[0xF198_9F07, 0x0004_0D01, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    a.put(&[vop2(V_AND_B32, 23, k(7), 1), vop2(V_AND_B32, 28, k(6), 1)]);
    a.put(&vop3c(V_CMP_GT_U32, 24, k(4), v(23))); // a triangle
    a.put(&vop3c(V_CMP_EQ_U32, 25, k(4), v(28))); // a box
    // The triangle's distance and barycentrics; nearer than the nearest?
    a.put(&[
        vop1(V_RCP_F32, 24, v(14)), // (v24; s24 is the triangle mask)
        vop2(V_MUL_F32, 25, v(13), 24),
        vop2(V_MUL_F32, 26, v(15), 24),
        vop2(V_MUL_F32, 27, v(16), 24),
        vopc(V_CMP_LE_F32, k(0), 25),
        sop2(S_AND_B32, VCC, VCC, 24),
    ]);
    a.put(&vop3c(V_CMP_LT_F32, 21, v(25), v(3))); // (s21; v21 is the stack base)
    a.put(&[
        sop2(S_AND_B32, VCC, VCC, 21),
        vop2(V_CNDMASK_B32, 3, v(3), 25),
        vop2(V_CNDMASK_B32, 17, v(17), 1),
        vop2(V_CNDMASK_B32, 18, v(18), 26),
        vop2(V_CNDMASK_B32, 19, v(19), 27),
    ]);
    if shape == Shadow {
        // A hit taken: the stack is emptied, so the walk ends here.
        a.put(&[vop2(V_CNDMASK_B32, 22, v(22), 21)]);
    }
    // A box's children, farthest first.
    for child in [16, 15, 14, 13] {
        a.put(&[
            vopc(V_CMP_NE_U32, k(-1), child),
            sop2(S_AND_B32, VCC, VCC, 25),
            sop1(S_AND_SAVEEXEC_B32, 26, VCC),
        ]);
        a.put(&ds(DS_WRITE_B32, 22, child, 0));
        a.put(&[vop2(V_ADD_NC_U32, 22, k(4), 22), sop1(S_MOV_B32, EXEC, 26)]);
    }
    // Done when the stack is empty; else the next node from its top.
    a.put(&[vopc(V_CMP_EQ_U32, v(22), 21), sop2(S_ANDN2_B32, EXEC, EXEC, VCC)]);
    a.branch(8, "exit");
    a.put(&[vop2(V_ADD_NC_U32, 22, k(-4), 22)]);
    match shape {
        Walk | Shadow => a.put(&ds(DS_READ_B32, 22, 0, 1)),
        FromMemory => a.put(&[
            0xE030_1000,
            0x8002_0116, // buffer_load_dword v1, v22, s[8:11], 0 offen
        ]),
    }
    a.branch(2, "loop");
    a.label("exit");
    a.put(&[
        sop1(S_MOV_B32, EXEC, 20),
        vop1(V_MOV_B32, 16, v(3)),
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_1015, // buffer_store_dwordx4 v[16:19], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    a.finish()
}

fn native(words: &[u32]) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            table(ResourceType::Srv, 0),
            table(ResourceType::Uav, 8),
            table(ResourceType::Srv, 16),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | (THREADS * STACK / 512) << 15,
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The program's node test: (block, instruction).
fn site(p: &ir::Program) -> (usize, usize) {
    p.blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| {
            let i = block.insts.iter().position(|x| x.name().starts_with("image_bvh"))?;
            Some((b, i))
        })
        .expect("a node test")
}

/// Lowers `words` with ray queries on or off (then emulated); the DXIL is
/// validated when the validator is there. Also the notes the lowering
/// made.
fn build(words: &[u32], queries: bool) -> (HostShader, Vec<super::WalkNote>) {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _ = take_walk_notes();
    TEST_HARDWARE.set(queries);
    TEST_EMULATED.set(!queries);
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        dropped: Vec::new(),
    });
    TEST_HARDWARE.set(false);
    TEST_EMULATED.set(true);
    let lowered = lowered.expect("the walk lowers");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    (shader, take_walk_notes())
}

fn listing(words: &[u32]) -> String {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| format!("{:#06x} {}\n", i.offset, i.text(false)))
        .collect()
}

#[test]
fn the_walk_is_the_code_it_means_to_be() {
    let text = listing(&program(Shape::Walk, false));
    for want in [
        "v_cmp_gt_u32 s24, 4, v23",
        "v_cmp_lt_f32 s21, v25, v3",
        "v_cndmask_b32 v3, v3, v25, vcc",
        "ds_write_b32 v22, v13",
        "s_and_saveexec_b32 s26, vcc_lo",
        "s_andn2_b32 exec_lo, exec_lo, vcc_lo",
        "ds_read_b32 v1, v22",
        "image_bvh_intersect_ray",
    ] {
        assert!(text.contains(want), "no `{want}` in\n{text}");
    }
}

#[test]
fn the_console_walk_is_recognised_as_a_traversal_loop() {
    for wide in [false, true] {
        let words = program(Shape::Walk, wide);
        let native = native(&words);
        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let w = walk::recognise(&p, site(&p)).unwrap_or_else(|e| panic!("{e}\n{}", listing(&words)));
        assert!(w.stacked, "{w}");
        assert!(w.ray_invariant, "{w}");
        assert!(!w.extent_invariant, "{w}");
        assert_eq!((w.tests, w.lds), (1, 5), "{w}");
    }
}

#[test]
fn a_loop_that_takes_its_next_node_from_memory_is_not_a_walk() {
    let words = program(Shape::FromMemory, false);
    let native = native(&words);
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
    assert_eq!(
        walk::recognise(&p, site(&p)),
        Err("the node pointer does not come from the test's results")
    );
    // ... and keeps ray tracing off, with a note saying why.
    let (shader, notes) = build(&words, true);
    assert!(!shader.root_srvs.contains(&SLOT_SCENE), "{:?}", shader.root_srvs);
    assert_eq!(notes.len(), 1);
    assert!(notes[0].1.is_err());
}

#[test]
fn a_node_test_outside_a_loop_stays_off() {
    // One test, no loop: the node test end-to-end program's shape.
    let mut words = program(Shape::Walk, false);
    let at = words.iter().position(|&w| w == 0xF198_9F07).expect("the test");
    words.truncate(at + 5);
    words.push(0xBF81_0000);
    let native = native(&words);
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
    assert_eq!(walk::recognise(&p, site(&p)), Err("the node test is not in a loop"));
}

#[test]
fn with_ray_queries_the_walk_binds_the_scene_and_reads_no_nodes() {
    let (shader, notes) = build(&program(Shape::Walk, false), true);
    assert!(shader.root_srvs.contains(&SLOT_SCENE), "{:?}", shader.root_srvs);
    assert!(shader.root_srvs.contains(&SLOT_SCENE_NODES), "{:?}", shader.root_srvs);
    assert_eq!(notes.len(), 1);
    assert!(notes[0].1.is_ok(), "{:?}", notes[0]);
    // Off, the same program binds neither.
    let (off, notes) = build(&program(Shape::Walk, false), false);
    assert!(!off.root_srvs.contains(&SLOT_SCENE));
    assert!(notes.is_empty());
}

/// The scene on the card: one BLAS over `triangles` (opaque, unindexed),
/// one identity instance of id 0 in a TLAS. The structures and the
/// buffers they need, and the TLAS's address.
fn scene_on_card(host: &Host, triangles: &[Triangle]) -> Result<(Vec<ID3D12Resource>, u64), String> {
    let e = |e: windows::core::Error| e.message().to_string();
    let device: ID3D12Device5 = host.device.cast().map_err(e)?;
    // SAFETY: plain D3D12 calls on live objects; the list is waited for
    // before this returns, and the buffers it reads are returned.
    unsafe {
        let make = |size: u64, heap, flags, state| -> Result<ID3D12Resource, String> {
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size.max(256),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .map_err(e)?;
            r.ok_or_else(|| "no buffer".to_string())
        };
        let upload = |bytes: &[u8]| -> Result<ID3D12Resource, String> {
            let b = make(
                bytes.len() as u64,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut at = std::ptr::null_mut();
            b.Map(0, None, Some(&mut at)).map_err(e)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
            Ok(b)
        };
        let floats: Vec<u8> = triangles.iter().flatten().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let vertices = upload(&floats)?;
        let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: 3 * triangles.len() as u32,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vertices.GetGPUVirtualAddress(),
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let alloc: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList4 = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .map_err(e)?;
        let mut keep = vec![vertices];
        let mut build = |inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS| -> Result<u64, String> {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            let result = make(
                info.ResultDataMaxSizeInBytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )?;
            let scratch = make(
                info.ScratchDataSizeInBytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: result.GetGPUVirtualAddress(),
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::transmute_copy(&result),
                    }),
                },
            }]);
            let va = result.GetGPUVirtualAddress();
            keep.extend([result, scratch]);
            Ok(va)
        };
        let blas = build(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geometry,
            },
        })?;
        let instance = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            _bitfield1: 0xff << 24,
            _bitfield2: 0,
            AccelerationStructure: blas,
        };
        let instances = upload(std::slice::from_raw_parts(
            (&raw const instance).cast::<u8>(),
            size_of_val(&instance),
        ))?;
        let tlas = build(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: instances.GetGPUVirtualAddress(),
            },
        })?;
        keep.push(instances);
        list.Close().map_err(e)?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .map_err(e)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        while fence.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
        device.GetDeviceRemovedReason().map_err(e)?;
        Ok((keep, tlas))
    }
}

/// The threads' records for one batch of rays (root, ray); the nodes are
/// a buffer of their own, node pointers counting from its start.
fn records(s: &Structure, rays: &[TestRay]) -> Vec<u32> {
    let mut data = vec![0u32; (THREADS * RECORD / 4) as usize];
    for (t, (o, d, _, t_max)) in rays.iter().enumerate() {
        let ray = Ray::new(*o, *d, *t_max);
        let r = &mut data[t * (RECORD / 4) as usize..][..12];
        let root = s.root;
        (r[0], r[1]) = (root as u32, (root >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
    }
    data
}

/// A walk's output: distance (the extent on a miss), node pointer (-1 on
/// a miss), barycentrics.
type Out = (f32, u32, [f32; 2]);

fn run(host: &Host, shader: &HostShader, roots: Vec<(u32, Root)>, data: &[u32], nodes: &[u32]) -> Vec<Out> {
    let (root, pso) = host.compute_pipeline(shader).expect("compute_pipeline");
    let mut all = vec![(0, Root::Constants(vec![0; 5]))];
    all.extend(roots);
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: all,
                views: &[
                    View::Buffer {
                        data,
                        stride: Stride::Raw,
                    },
                    View::RawUav(4 * THREADS),
                    View::Buffer {
                        data: nodes,
                        stride: Stride::Raw,
                    },
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    out[0]
        .chunks(4)
        .map(|w| (f32::from_bits(w[0]), w[1], [f32::from_bits(w[2]), f32::from_bits(w[3])]))
        .collect()
}

fn close(a: f32, b: f32, relative: f32) -> bool {
    (a - b).abs() <= relative * a.abs().max(b.abs()).max(1.0)
}

/// The cosine between the ray and the triangle's normal.
fn cosine(t: &Triangle, d: [f32; 3]) -> f32 {
    let e1: [f32; 3] = std::array::from_fn(|a| t[1][a] - t[0][a]);
    let e2: [f32; 3] = std::array::from_fn(|a| t[2][a] - t[0][a]);
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    dot(n, d) / (dot(n, n) * dot(d, d)).sqrt()
}

#[test]
fn the_walk_on_the_rt_cores_finds_what_the_emulated_walk_finds() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: writes `o5` of the given size.
    let tier = unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .map(|()| o5.RaytracingTier.0)
            .unwrap_or(0)
    };
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        eprintln!("no ray tracing tier 1.1 ({tier}); skipped");
        return;
    }
    for (shape, wide, seeds) in [
        (Shape::Walk, false, [0x5eed_u64, 0xb0b, 0x7a11]),
        (Shape::Walk, true, [0x64, 0xd1ce, 0xface]),
        (Shape::Shadow, false, [0x5ad0, 0xda4c, 0x1d]),
    ] {
        agree(&host, shape, wide, seeds);
    }
}

/// The walk of `shape` emulated and on the RT cores, over three random
/// scenes. A shadow walk (any hit) is compared by whether it hit.
fn agree(host: &Host, shape: Shape, wide: bool, seeds: [u64; 3]) {
    let words = program(shape, wide);
    let (emulated, _) = build(&words, false);
    let (queried, notes) = build(&words, true);
    assert!(notes.iter().all(|n| n.1.is_ok()), "{notes:?}");
    let (mut rays_seen, mut hits, mut odd) = (0, 0, 0);
    for seed in seeds {
        let mut r = Random::new(seed);
        // Few enough triangles that no walk passes the loop limit.
        let triangles = random_triangles(&mut r, 64);
        let s = Structure::build(&triangles);
        let (_keep, tlas) = scene_on_card(host, &triangles).expect("the scene");
        let pointers = s.pointers();
        let by_pointer: HashMap<u32, usize> = pointers
            .iter()
            .enumerate()
            .map(|(n, &p)| (p as u32, n))
            .collect();
        let table: Vec<u32> = pointers
            .iter()
            .flat_map(|&p| [p as u32, 0])
            .collect();
        let rays = random_rays(&mut r, 32 * 16, &triangles);
        for batch in rays.chunks(THREADS as usize) {
            let data = records(&s, batch);
            let want = run(host, &emulated, Vec::new(), &data, &s.words);
            // Root parameters after the constants, by slot (as the test
            // host orders them).
            assert!(queried.root_cbvs.is_empty(), "{:?}", queried.root_cbvs);
            let mut slots = queried.root_srvs.clone();
            slots.sort_unstable();
            let roots = slots
                .iter()
                .enumerate()
                .map(|(i, &slot)| {
                    let root = match slot {
                        SLOT_SCENE => Root::Address(tlas),
                        SLOT_SCENE_NODES => Root::View { srv: true, data: table.clone() },
                        _ => panic!("an unexpected root SRV t{slot}"),
                    };
                    (1 + i as u32, root)
                })
                .collect();
            let got = run(host, &queried, roots, &data, &s.words);
            for (n, ray) in batch.iter().enumerate() {
                rays_seen += 1;
                let ((t0, p0, b0), (t1, p1, b1)) = (want[n], got[n]);
                if p0 == bvh::NONE && p1 == bvh::NONE {
                    assert_eq!(t0.to_bits(), ray.3.to_bits(), "ray {n}: a miss leaves the extent");
                    assert_eq!(t1.to_bits(), ray.3.to_bits(), "ray {n}: a miss leaves the extent");
                    continue;
                }
                let tri = |p: u32| by_pointer.get(&p).map(|&i| &triangles[i]);
                if shape == Shape::Shadow && p0 != bvh::NONE && p1 != bvh::NONE {
                    // Both in shadow (any hit: not the same triangle).
                    hits += 1;
                    continue;
                }
                if p0 == p1 {
                    hits += 1;
                    let t = tri(p0).expect("a triangle's pointer");
                    let w = (0.1 / cosine(t, ray.1).abs()).max(1.0);
                    let ok = close(t0, t1, 1e-5 * w)
                        && (b0[0] - b1[0]).abs() <= 1e-4 * w
                        && (b0[1] - b1[1]).abs() <= 1e-4 * w;
                    assert!(ok, "seed {seed:#x} ray {n}: {:?} vs {:?}", want[n], got[n]);
                    continue;
                }
                // Different triangles, or a hit on one side only: a tie, an
                // edge, an end of the ray, or a grazing ray.
                let explained = |(t, p, b): Out| {
                    p == bvh::NONE
                        || b[0].min(b[1]).min(1.0 - b[0] - b[1]) <= 1e-4
                        || close(t, ray.3, 1e-5)
                        || tri(p).is_some_and(|x| cosine(x, ray.1).abs() < 1e-3)
                };
                let tie = p0 != bvh::NONE && p1 != bvh::NONE && close(t0, t1, 1e-4);
                assert!(
                    tie || (explained(want[n]) && explained(got[n])),
                    "seed {seed:#x} ray {n}: emulated {:?}, RT cores {:?}",
                    want[n],
                    got[n]
                );
                odd += 1;
            }
        }
    }
    let form = if wide { "64-bit" } else { "32-bit" };
    let what = if shape == Shape::Shadow { "shadow walk" } else { "nearest-hit walk" };
    eprintln!("{what}, {form} node test: {rays_seen} rays, {hits} hit on both sides (nearest hit: the same triangle), {odd} explained differences");
    assert!(hits > rays_seen / 2, "{hits} of {rays_seen} rays hit");
    assert!(odd * 100 <= rays_seen, "{odd} of {rays_seen} differ");
}
