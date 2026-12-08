//! The host's zero added to each user-data row on NVIDIA (`super::super::shader::USER_ZERO`,
//! larpcity/larp#2811 by cafeoh). A module of its own: `lower.rs`
//! is near the repository's size limit.

use super::{Lowered, Parts, SigElement, TEST_USER_ZERO, lower, user_zero_for};
use crate::emit::USER_ZERO;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

fn lower_native(native: &NativeProgram, outputs: Vec<SigElement>) -> Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    lower(&Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower")
}

/// A compute program that reads its four root constants (user data 0 to 3, row 0) and its
/// UAV table (user data 4, row 1), and stores to the UAV.
fn lower_cs() -> Lowered {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend((0..4u8).map(|i| vop1(0x001, i + 1, u16::from(i))));
    words.extend_from_slice(&buffer_store_dword(1, 8, 0));
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        postfx: Vec::new(),
    };
    lower_native(&native, Vec::new())
}

/// [`lower_cs`] with user-data rows adding the host's zero (`wanted`) or not.
fn lower_cs_with_user_zero(wanted: bool) -> Lowered {
    TEST_USER_ZERO.set(Some(wanted));
    let lowered = lower_cs();
    TEST_USER_ZERO.set(None);
    lowered
}

#[test]
fn user_data_rows_add_the_host_zero() {
    // When wanted, every user-data read adds the host's zero dword to its row (`USER_ZERO`,
    // #433): the program reads several user-data dwords and asks for the zero once.
    let zero = RootType::Other(USER_ZERO);
    let on = lower_cs_with_user_zero(true);
    assert_eq!(on.user_data.iter().filter(|u| u.root == zero).count(), 1, "{:?}", on.user_data);
    assert!(on.user_data.iter().any(|u| u.root != zero), "{:?}", on.user_data);
    // Otherwise the translation is the one without it: no zero dword, the same DXIL as
    // with the host's own choice for a compute program (never wanted).
    let off = lower_cs_with_user_zero(false);
    assert!(off.user_data.iter().all(|u| u.root != zero), "{:?}", off.user_data);
    assert_eq!(off.dxil, lower_cs().dxil);
}

#[test]
fn user_zero_is_for_nvidia_graphics_stages_only() {
    for (nvidia, stage, wanted) in [
        (true, HwStage::Ps, true),
        (true, HwStage::Ms, true),
        (true, HwStage::Vs, true),
        (true, HwStage::Cs, false),
        (false, HwStage::Ps, false),
        (false, HwStage::Ms, false),
        (false, HwStage::Cs, false),
    ] {
        assert_eq!(user_zero_for(nvidia, stage), wanted, "nvidia {nvidia}, {stage:?}");
    }
}
