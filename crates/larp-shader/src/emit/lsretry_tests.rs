//! `LARP_LOCAL_SHADOW_RETRY` ([`super::by_hash::local_shadow_retry_of`]): register-index retry
//! loops of exactly the compiler's form ([`crate::resource::index_retry_loop`]) proven and served
//! in one pass in the rule's wave-wide form, and every other loop left as it stands.

use super::by_hash::TEST_LOCAL_SHADOW_RETRY;
use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::resource::{self, IndexRetries, index_retry_loop, with_index_retries};
use crate::{ir, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
/// `v_and_b32 v0, 3, v0`: each lane's index, 0 to 3.
const INDEX: u32 = 0x3600_0083;
/// `s_mov_b64 s[12:13], exec` and back.
const SAVE_EXEC: u32 = 0xBE8C_047E;
const RESTORE_EXEC: u32 = 0xBEFE_040C;
/// `v_readfirstlane_b32 s14, v0`.
const READ_FIRST: u32 = 0x7E1C_0500;
/// `v_cmp_eq_u32 vcc, s14, v0` (the lanes with the first lane's index).
const CMP_INDEX: u32 = 0x7D84_000E;
/// `v_cmp_eq_u32 vcc, s14, v1`: another register than the one read.
const CMP_OTHER: u32 = 0x7D84_020E;
/// `s_and_saveexec_b64 s[16:17], vcc`.
const SAVEEXEC: u32 = 0xBE90_246A;
/// `s_mov_b32 m0, s14`.
const M0_INDEX: u32 = 0xBEFC_030E;
/// `v_movrels_b32 v1, v2` (`v1 = v[2 + m0]`).
const MOVRELS: u32 = 0x7E02_8702;
/// `v_movreld_b32 v2, v1` (`v[2 + m0] = v1`).
const MOVRELD: u32 = 0x7E04_8501;
/// `v_add_u32 v6, 1, v6`: a count of the passes a lane waits through.
const COUNT: u32 = 0x4A0C_0C81;
/// `s_xor_b64 exec, exec, s[16:17]`: the served lanes out.
const RETRY: u32 = 0x89FE_107E;
/// `s_xor_b64 exec, exec, vcc`: not the saved mask.
const RETRY_VCC: u32 = 0x89FE_6A7E;

/// The retry loop: read the first waiting lane's index, run the lanes with it, move, retry the
/// others. `cmp` and `retry` as given, `extra` after the move.
fn retry_loop(cmp: u32, mov: u32, extra: &[u32], retry: u32) -> Vec<u32> {
    let mut w = vec![READ_FIRST, cmp, SAVEEXEC, M0_INDEX, mov];
    w.extend_from_slice(extra);
    w.push(retry);
    // s_cbranch_execnz back to the read
    let back = -(w.len() as i32 + 1);
    w.push(0xBF89_0000 | (back as u32 & 0xFFFF));
    w
}

/// A wave64 compute program of 64 threads: root constants in `s0..s3` copied to `v2..v5` (the
/// indexed array), the lane's index, `loops`, then `v1` stored through the table's view.
fn program(loops: &[Vec<u32>]) -> (NativeProgram, ir::Program) {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    for i in 0..4u32 {
        words.push(0x7E00_0000 | (i + 2) << 17 | 0x001 << 9 | i); // v_mov_b32 v(2+i), s(i)
    }
    words.push(INDEX);
    for l in loops {
        words.push(SAVE_EXEC);
        words.extend_from_slice(l);
        words.push(RESTORE_EXEC);
    }
    words.extend([0xE070_0000, 0x8002_0100]); // buffer_store_dword v1, off, s[8:11], 0
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        postfx: Vec::new(),
    };
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    (native, p)
}

/// The loops of `p` of exactly the compiler's form, and what [`resource::track`] proved of them
/// inside [`with_index_retries`] (the per-lane structure); the compares it proved.
fn tracked(loops: &[Vec<u32>]) -> (Vec<usize>, IndexRetries, usize) {
    let (native, p) = program(loops);
    let shaped = (0..p.blocks.len()).filter(|&b| index_retry_loop(&p, b)).collect();
    let st = structure::structure(&p).expect("structure");
    let (res, found) = with_index_retries(|| resource::track(&p, &native.layout, native.stage, Some(&st)));
    (shaped, found, res.expect("track").waterfall.compares.len())
}

#[test]
fn a_retry_loop_of_the_compilers_form_is_proven() {
    for mov in [MOVRELS, MOVRELD] {
        let (shaped, found, compares) = tracked(&[retry_loop(CMP_INDEX, mov, &[], RETRY)]);
        assert_eq!(shaped.len(), 1, "{mov:#x}");
        assert_eq!(found, IndexRetries { loops: 1, proven: 1 }, "{mov:#x}");
        assert!(found.all_proven());
        assert_eq!(compares, 1);
    }
    // two moves of one kind through the same M0
    let (_, found, _) = tracked(&[retry_loop(CMP_INDEX, MOVRELS, &[MOVRELS], RETRY)]);
    assert_eq!(found, IndexRetries { loops: 1, proven: 1 });
}

#[test]
fn without_the_switch_nothing_is_proven() {
    // (unless `LARP_MOVREL_WATERFALL` proves every such loop in this run)
    if dilih_core::switch::on("LARP_MOVREL_WATERFALL") {
        return;
    }
    let (native, p) = program(&[retry_loop(CMP_INDEX, MOVRELS, &[], RETRY)]);
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    assert!(res.waterfall.compares.is_empty());
}

/// A barrier, a pass counter, a retry that does not take the saved lanes out, or moves of two
/// kinds: not the form, not proven, the loop as it stands.
#[test]
fn other_loop_forms_are_left_as_they_stand() {
    for body in [
        retry_loop(CMP_INDEX, MOVRELS, &[S_BARRIER], RETRY),
        retry_loop(CMP_INDEX, MOVRELS, &[COUNT], RETRY),
        retry_loop(CMP_INDEX, MOVRELS, &[], RETRY_VCC),
        retry_loop(CMP_INDEX, MOVRELS, &[MOVRELD], RETRY),
    ] {
        let (shaped, found, compares) = tracked(std::slice::from_ref(&body));
        assert!(shaped.is_empty(), "{body:x?}");
        assert_eq!(found, IndexRetries::default(), "{body:x?}");
        assert!(!found.all_proven());
        assert_eq!(compares, 0, "{body:x?}");
    }
}

/// A loop of the form whose compare is not of the register it read: the proof does not hold,
/// and a program with such a loop beside a proven one is not all proven.
#[test]
fn a_compare_of_another_register_is_not_proven() {
    let (shaped, found, compares) = tracked(&[retry_loop(CMP_OTHER, MOVRELS, &[], RETRY)]);
    assert_eq!((shaped.len(), found), (1, IndexRetries { loops: 1, proven: 0 }));
    assert_eq!(compares, 0);
    let (_, found, _) = tracked(&[retry_loop(CMP_INDEX, MOVRELD, &[], RETRY), retry_loop(CMP_OTHER, MOVRELS, &[], RETRY)]);
    assert_eq!(found, IndexRetries { loops: 2, proven: 1 });
    assert!(!found.all_proven());
}

/// The program in the rule's whole-wave form on a host of 32-lane waves: [`super::widen`] as
/// without the switch, and [`super::wave_wide_one_pass`] (`None`: refused), each validated; with
/// what the switch said it did.
fn whole_wave(loops: &[Vec<u32>]) -> (Option<Vec<u8>>, Option<Vec<u8>>, Option<bool>) {
    let (native, p) = program(loops);
    let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
    let wave32 = lower::TEST_HOST_WAVE32.replace(Some(true));
    let plain = super::widen(&c, &native, &p, false);
    lower::take_needs();
    let one_pass = super::wave_wide_one_pass(&c, &native, &p);
    let acted = super::last_local_shadow_retry();
    lower::TEST_HOST_WAVE32.set(wave32);
    let plain = plain.ok().map(|(shader, wave)| {
        assert_ne!(wave, Some(64));
        shader.dxil
    });
    let one_pass = one_pass.map(|(shader, wave)| {
        assert_ne!(wave, Some(64));
        shader.dxil
    });
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        for dxil in plain.iter().chain(&one_pass) {
            v.validate(&mut dxil.clone()).expect("DXIL validation failed");
        }
    }
    (plain, one_pass, acted)
}

#[test]
fn the_rules_form_serves_proven_loops_in_one_pass() {
    let loops = [retry_loop(CMP_INDEX, MOVRELD, &[], RETRY), retry_loop(CMP_INDEX, MOVRELS, &[], RETRY)];
    let (plain, one_pass, acted) = whole_wave(&loops);
    assert_eq!(acted, Some(true));
    let (plain, one_pass) = (plain.expect("the whole-wave form"), one_pass.expect("served"));
    assert_ne!(one_pass, plain, "the loops served in one pass");
    // (and the plain form is untouched by it: the same bytes again)
    assert_eq!(whole_wave(&loops).0, Some(plain));
}

/// Unequal retries must never be mixed: with one loop unproven, its passes still meet the other
/// host wave for the first lane's index at the group's barriers, so the program is refused as a
/// whole (the proven loop too) and keeps the rule's form as without the switch.
#[test]
fn an_unproven_loop_refuses_the_whole_program() {
    for loops in [
        vec![retry_loop(CMP_INDEX, MOVRELD, &[], RETRY), retry_loop(CMP_OTHER, MOVRELS, &[], RETRY)],
        vec![retry_loop(CMP_INDEX, MOVRELS, &[S_BARRIER], RETRY)],
        vec![],
    ] {
        let (_, one_pass, acted) = whole_wave(&loops);
        assert_eq!(acted, Some(false), "{loops:x?}");
        assert!(one_pass.is_none(), "{loops:x?}");
    }
}

/// The rule's own switch only: off, the classifier's form is never tried.
#[test]
fn off_the_switch_is_not_tried() {
    let previous = TEST_LOCAL_SHADOW_RETRY.replace(Some(false));
    assert!(!super::by_hash::local_shadow_retry_of(0x2620_6188_6907_2a85));
    TEST_LOCAL_SHADOW_RETRY.set(previous);
}

/// Offline, with `LARP_BOOK` naming a local shader book (nothing of it is kept or printed but
/// counts): the classifier translated for a host of 32-lane waves without and with the switch.
/// Run once more with `LARP_MOVREL_WATERFALL=1`: the "off" digest is then the per-lane form of
/// every such loop, which the "on" one of the first run must match.
#[test]
#[ignore = "needs LARP_BOOK"]
fn the_classifier_offline() {
    let path = dilih_core::env::var_os("LARP_BOOK").expect("LARP_BOOK");
    let data = std::fs::read(path).expect("the book");
    let target = 0x2620_6188_6907_2a85;
    let c = (0..data.len().saturating_sub(4))
        .filter(|&at| &data[at..at + 4] == b"DXBC")
        .filter_map(|at| {
            let size = crate::Container::parse(&data[at..]).ok()?.size;
            let bytes = &data[at..at + size];
            (super::by_hash::hash(&crate::Container::parse(bytes).ok()?) == target).then_some(bytes)
        })
        .next()
        .expect("the classifier in the book");
    super::set_host_max_wave(32);
    let native = super::translated_program(&crate::Container::parse(c).unwrap()).unwrap();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let loops = (0..p.blocks.len()).filter(|&b| index_retry_loop(&p, b)).count();
    for on in [false, true] {
        let previous = TEST_LOCAL_SHADOW_RETRY.replace(Some(on));
        let shader = super::translate(c).expect("translates");
        let acted = super::last_local_shadow_retry();
        TEST_LOCAL_SHADOW_RETRY.set(previous);
        let served = acted == Some(true);
        let digest = blake3::hash(&shader.dxil);
        println!(
            "classifier on={on}: retry loops {} of {loops} left, {} bytes, acted {acted:?}, digest {}",
            if served { 0 } else { loops },
            shader.dxil.len(),
            &digest.to_hex()[..16],
        );
    }
}
