//! `LARP_WAVE64_LEAN` (`lower/lean.rs`): the fences a lane-pairs program keeps, and the first-lane
//! reads of a lone lane. A module of its own: `lower.rs` is near the repository's size limit.

use super::user_zero_tests::{S_ENDPGM, lower_native, vop1};
use super::{Lowered, with_lane_pairs};
use crate::emit::{TEST_LANE_PAIRS_LDS, TEST_WAVE64_LEAN};
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

const VCC: u32 = 106;
const EXEC: u32 = 126;

/// DS `op vdst, addr, data0` at byte `offset` of group memory.
const fn ds(op: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> [u32; 2] {
    [0x36 << 26 | op << 18 | (offset >> 8 & 0xFF) << 8 | (offset & 0xFF), vdst << 24 | data0 << 8 | addr]
}
const fn write(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    ds(0x0D, 0, addr, data, offset)
}
const fn read(vdst: u32, addr: u32, offset: u32) -> [u32; 2] {
    ds(0x36, vdst, addr, 0, offset)
}
/// VOPC `v_cmp_eq_u32 vcc, k, v0` (`k` an inline constant 0..=64; v0: the thread's number).
const fn tid_is(k: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | (128 + k)
}
/// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
const fn and_saveexec(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC
}
/// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
const fn or_exec(s: u32) -> u32 {
    0x8000_0000 | 0x11 << 23 | EXEC << 16 | s << 8 | EXEC
}
const S_BARRIER: u32 = 0xBF8A_0000;

/// `body` as a console wave64 compute program of `threads` x 1 x 1 with group memory, lowered
/// as lane pairs with group memory and `LARP_WAVE64_LEAN` as `lean` says; the op names the
/// lowering made.
fn lowered(body: &[u32], threads: u32, lean: bool) -> (Lowered, Vec<String>) {
    // v_mov_b32 v1, 0; v_mbcnt_lo_u32_b32 v9, -1, 0 (a lane count: the console's lanes, as the
    // programs lane pairs are for have; the thread's number is then the flat one the pairing knows)
    let mut words = vec![vop1(0x01, 1, 128), 0xD400_0000 | 0x365 << 16 | 9, 193 | (128 << 9)];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [threads, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        postfx: Vec::new(),
    };
    let was = (TEST_LANE_PAIRS_LDS.replace(Some(true)), TEST_WAVE64_LEAN.replace(Some(lean)));
    super::lean::take_lean_counts();
    let r = super::super::shader::recording(|| with_lane_pairs(|| lower_native(&native, Vec::new())));
    TEST_LANE_PAIRS_LDS.set(was.0);
    TEST_WAVE64_LEAN.set(was.1);
    if let Ok(mut v) = super::super::validator::Validator::load(super::super::validator::Validator::default_path().as_deref()) {
        let mut copy = r.0.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    r
}

/// The fences put in without and with the switch.
fn fences(body: &[u32], threads: u32) -> (u32, u32) {
    let off = lowered(body, threads, false).0;
    let on = lowered(body, threads, true).0;
    assert_eq!(off.wave_size, on.wave_size);
    (off.lds_fences, on.lds_fences)
}

#[test]
fn no_fence_after_a_barrier_with_no_access_between() {
    let mut body = Vec::new();
    body.extend(write(1, 1, 0));
    body.push(S_BARRIER);
    body.extend(read(2, 1, 0));
    // (the program's start, then the barrier, before each)
    assert_eq!(fences(&body, 64), (2, 0));
}

#[test]
fn one_lane_alone_keeps_its_order_without_fences() {
    let mut body = vec![tid_is(0), and_saveexec(20)];
    body.extend(write(1, 1, 0));
    body.extend(read(2, 1, 0));
    body.extend(write(1, 2, 4));
    body.push(or_exec(20));
    // every lane reads what lane 0 wrote: a fence first
    body.extend(read(3, 1, 4));
    assert_eq!(fences(&body, 64), (4, 1));
    // in a group of two console waves, the second wave's lane 0 is not in EXEC: the same
    assert_eq!(fences(&body, 128), (4, 1));
}

#[test]
fn another_lane_takes_a_fence() {
    let mut body = vec![tid_is(0), and_saveexec(20)];
    body.extend(write(1, 1, 0));
    body.push(or_exec(20));
    body.extend([tid_is(5), and_saveexec(20)]);
    body.extend(read(2, 1, 0));
    body.push(or_exec(20));
    assert_eq!(fences(&body, 64), (2, 1));
    // lanes 0 and 64 are lane 0 of their console waves: one lane of each, no fence
    let mut body = vec![tid_is(0), and_saveexec(20)];
    body.extend(write(1, 1, 0));
    body.push(or_exec(20));
    let mut also = body.clone();
    also.extend([tid_is(64), and_saveexec(20)]);
    also.extend(read(2, 1, 0));
    also.push(or_exec(20));
    assert_eq!(fences(&also, 128), (2, 0));
}

#[test]
fn every_lane_keeps_its_fences() {
    let mut body = Vec::new();
    body.extend(write(1, 1, 0));
    body.extend(read(2, 1, 0));
    body.extend(write(1, 2, 4));
    // the first access follows the start; the others follow every lane's
    assert_eq!(fences(&body, 64), (3, 2));
}

#[test]
fn a_first_lane_read_of_a_lone_lane_is_one_lane_read() {
    for (k, threads) in [(0, 64), (0, 128), (37, 64)] {
        let mut body = vec![vop1(0x01, 2, 256), tid_is(k), and_saveexec(20)];
        body.push(vop1(0x02, 22, 256 + 2)); // v_readfirstlane_b32 s22, v2
        body.push(or_exec(20));
        body.push(vop1(0x01, 3, 22)); // v_mov_b32 v3, s22
        body.extend(write(1, 3, 0));
        let (_, off) = lowered(&body, threads, false);
        let ballots = |ops: &[String]| ops.iter().filter(|o| o.as_str() == "waveActiveBallot").count();
        assert!(ballots(&off) > 0, "without the switch: the general form");
        let (_, on) = lowered(&body, threads, true);
        assert_eq!(super::lean::take_lean_counts()[1], 1, "lane {k} of {threads}");
        assert_eq!(ballots(&on), 0, "lane {k} of {threads}: no ballot");
        let votes = on.iter().filter(|o| o.as_str() == "waveAnyTrue").count();
        assert_eq!(votes, usize::from(k != 0), "lane {k}: a vote only for a lane other than 0");
    }
}

/// The four programs of the wave64-on-32 difference from the test harness's `created-shaders.bin`
/// (named by `LARP_TEST_CREATED_SHADERS`; skipped where that is unset or a program is absent; the
/// programs are never in the repository), translated for a host of 32-lane waves without and with
/// the switch: both validate; the raster classifiers (lane pairs) keep fewer fences and ballots;
/// the bilateral grid and the hair shadow masks are the same bytes. The counts are the lowering's
/// (before the pairing and the clean-up), printed for the record.
#[test]
fn the_wave64_programs_translate_leaner() {
    let Some(path) = dilih_core::env::var_os("LARP_TEST_CREATED_SHADERS") else {
        eprintln!("skipped: LARP_TEST_CREATED_SHADERS is not set");
        return;
    };
    let Ok(data) = std::fs::read(&path) else {
        eprintln!("skipped: no {}", path.to_string_lossy());
        return;
    };
    // (length-prefixed containers after `VICPSHD1`)
    let mut containers = Vec::new();
    let mut rest = data.strip_prefix(b"VICPSHD1").unwrap_or_default();
    while let Some((n, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*n) as usize;
        let Some(c) = tail.get(..n) else { break };
        containers.push(c);
        rest = &tail[n..];
    }
    const PROGRAMS: [u64; 4] = [0xeae3_498e_6553_afa8, 0xb8f3_f797_9d6b_bc50, 0xfd46_5200_3220_8bed, 0x0a5e_cfee_6b79_e13b];
    let validator = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref());
    let mut validator = validator.ok();
    for h in PROGRAMS {
        let Some(raw) = containers
            .iter()
            .copied()
            .find(|raw| crate::dxbc::Container::parse(raw).is_ok_and(|c| crate::emit::by_hash::hash(&c) == h))
        else {
            eprintln!("skipped: {h:016x} is not in {}", path.to_string_lossy());
            continue;
        };
        let translate = |lean: bool| {
            let was = (super::TEST_HOST_WAVE32.replace(Some(true)), TEST_WAVE64_LEAN.replace(Some(lean)));
            let r = super::super::shader::recording(|| crate::emit::translate_with_ops(raw).expect("translates"));
            super::TEST_HOST_WAVE32.set(was.0);
            TEST_WAVE64_LEAN.set(was.1);
            r
        };
        let (off, off_ops) = translate(false);
        let (on, on_ops) = translate(true);
        let count = |ops: &[String], name: &str| ops.iter().filter(|o| o.as_str() == name).count();
        let line = |ops: &[String]| {
            format!("{} ops, {} barriers and fences, {} ballots", ops.len(), count(ops, "barrier"), count(ops, "waveActiveBallot"))
        };
        eprintln!("{h:016x}: off {}; on {}; DXIL {} -> {} bytes", line(&off_ops), line(&on_ops), off.dxil.len(), on.dxil.len());
        if let Some(v) = validator.as_mut() {
            for (what, s) in [("off", &off), ("on", &on)] {
                let mut copy = s.dxil.clone();
                v.validate(&mut copy).unwrap_or_else(|e| panic!("{h:016x} {what}: DXIL validation failed: {e}"));
            }
        }
        match h {
            0xeae3_498e_6553_afa8 | 0xb8f3_f797_9d6b_bc50 => {
                assert!(count(&on_ops, "barrier") < count(&off_ops, "barrier"), "{h:016x}: fewer fences");
                assert!(count(&on_ops, "waveActiveBallot") <= count(&off_ops, "waveActiveBallot"), "{h:016x}: ballots");
            }
            // (not a lane-pairs program: the switch leaves it as it is)
            _ => assert_eq!(on.dxil, off.dxil, "{h:016x}: the same bytes"),
        }
    }
}
