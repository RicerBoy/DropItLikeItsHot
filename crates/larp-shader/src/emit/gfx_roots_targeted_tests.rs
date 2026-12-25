//! `LARP_GFX_ROOTS_TARGETED`: the composites' root constant buffers with host bounds and the tiled
//! lighting's constant views through root constant buffers (`lower/roots.rs`,
//! `by_hash::gfx_roots_targeted`).

use super::by_hash;
use super::lower::roots::{TRACE, Targeted};
use super::{TEST_COMPOSITE_LEAN, TEST_CONST_ROOT_HOST_BOUNDS, TEST_GFX_ROOTS_TARGETED};

/// The twelve composites (`by_hash::COMPOSITE`).
const COMPOSITES: [u64; 12] = [
    0x7c64_9c42_2f62_08e4,
    0xbfd6_18d6_a92d_6fbd,
    0x6318_f669_e4f1_7d65,
    0x0416_2eae_d327_d750,
    0x21da_915f_3071_c7a5,
    0x0d51_6ef9_c316_e80e,
    0x5970_ee6d_bc47_ec61,
    0xedc1_d860_ca8c_db6f,
    0xbe9c_4e35_19c1_360a,
    0x7e42_3c68_e634_6a24,
    0x31d2_5b75_128c_30a0,
    0x7a5b_7c59_1df6_8abf,
];
const LIGHTING: [u64; 3] = [0x1cd9_bc63_4417_a981, 0xa9a0_b814_cd93_8ec0, 0x48e7_4d16_cbfa_45e3];

/// The containers of the corpus a run created (`LARP_TEST_CREATED_SHADERS`; never in the
/// repository), `None` (said) where that is unset or unreadable.
fn corpus() -> Option<Vec<u8>> {
    let Some(path) = dilih_core::env::var_os("LARP_TEST_CREATED_SHADERS") else {
        eprintln!("skipped: LARP_TEST_CREATED_SHADERS is not set");
        return None;
    };
    let data = std::fs::read(&path).ok();
    if data.is_none() {
        eprintln!("skipped: no {}", path.to_string_lossy());
    }
    data
}

/// The length-prefixed containers after `VICPSHD1`.
fn containers(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = data.strip_prefix(b"VICPSHD1").unwrap_or_default();
    while let Some((n, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*n) as usize;
        let Some(c) = tail.get(..n) else { break };
        out.push(c);
        rest = &tail[n..];
    }
    out
}

/// `f` with the switch `on`, `LARP_COMPOSITE_LEAN` on and `LARP_CONST_ROOT_HOST_BOUNDS` as
/// `host_bounds` (the defaults of 1.5 RC11 but the switch).
fn with<R>(on: bool, host_bounds: bool, f: impl FnOnce() -> R) -> R {
    let was = (
        TEST_GFX_ROOTS_TARGETED.replace(Some(on)),
        TEST_COMPOSITE_LEAN.replace(Some(true)),
        TEST_CONST_ROOT_HOST_BOUNDS.replace(Some(host_bounds)),
    );
    let r = f();
    TEST_GFX_ROOTS_TARGETED.set(was.0);
    TEST_COMPOSITE_LEAN.set(was.1);
    TEST_CONST_ROOT_HOST_BOUNDS.set(was.2);
    r
}

fn translated(raw: &[u8], on: bool, host_bounds: bool) -> Result<super::HostShader, super::ShaderError> {
    with(on, host_bounds, || super::translate(raw))
}

#[test]
fn the_switch_names_its_programs_only() {
    with(true, true, || {
        for h in LIGHTING {
            assert_eq!(by_hash::gfx_roots_targeted_test_of(h), Targeted::Lighting, "{h:016x}");
        }
        for h in COMPOSITES.into_iter().chain([0x25eb_c920_75b6_2822, 0x940c_2635_dc13_12f4, 0]) {
            assert_eq!(by_hash::gfx_roots_targeted_test_of(h), Targeted::None, "{h:016x}");
        }
    });
    with(false, true, || {
        assert_eq!(by_hash::gfx_roots_targeted_test_of(LIGHTING[0]), Targeted::None);
    });
}

/// Over the corpus, with RC11's defaults (`LARP_COMPOSITE_LEAN`, `LARP_CONST_ROOT_HOST_BOUNDS`):
/// - composites: with the switch their root constant buffers read with no bound (other DXIL,
///   the same binding); their bounded form (host bounds read as off, what the host draws a
///   short view with) and their quad mask variant are byte for byte the translation without the
///   switch;
/// - lighting: with the switch each reads constant views through root constant buffers; its
///   bounded form has the same binding;
/// - every form validates.
#[test]
fn the_targeted_programs_change() {
    let Some(data) = corpus() else { return };
    let mut validator = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()).ok();
    if validator.is_none() {
        eprintln!("(no validator: DXIL not validated)");
    }
    let mut validate = |what: &str, dxil: &[u8]| {
        if let Some(v) = validator.as_mut() {
            let mut copy = dxil.to_vec();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e}"));
        }
    };
    let same_binding = |a: &super::HostShader, b: &super::HostShader| super::HostShader { dxil: a.dxil.clone(), ..b.clone() } == *a;
    let (mut composites, mut lighting) = (0, 0);
    for raw in containers(&data) {
        let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
        let h = by_hash::hash(&c);
        if COMPOSITES.contains(&h) {
            let off = translated(raw, false, true).expect("translates without the switch");
            let on = translated(raw, true, true).expect("translates with the switch");
            let bounded = translated(raw, true, false).expect("its bounded form translates");
            assert!(!on.const_roots.is_empty(), "{h:016x}");
            assert_ne!(on.dxil, off.dxil, "{h:016x}: no bound left out");
            assert!(same_binding(&on, &off), "{h:016x}: the switch changed the binding");
            assert_eq!(bounded, off, "{h:016x}: the bounded form is not RC11's");
            let quad_off = with(false, true, || super::translate_quad_masked(raw)).ok();
            let quad_on = with(true, true, || super::translate_quad_masked(raw)).ok();
            assert_eq!(quad_on, quad_off, "{h:016x}: the quad mask variant changed");
            validate(&format!("{h:016x} on"), &on.dxil);
            validate(&format!("{h:016x} bounded"), &bounded.dxil);
            eprintln!("composite {h:016x}: DXIL {} -> {} bytes, views {:?}", off.dxil.len(), on.dxil.len(), on.const_roots);
            composites += 1;
        } else if LIGHTING.contains(&h) {
            let off = translated(raw, false, true).expect("translates without the switch");
            TRACE.set(true);
            eprintln!("lighting {h:016x}:");
            let on = translated(raw, true, true).expect("translates with the switch");
            TRACE.set(false);
            let bounded = translated(raw, true, false).expect("its bounded form translates");
            assert!(off.const_roots.is_empty(), "{h:016x}: root constant buffers without the switch");
            assert!(!on.const_roots.is_empty(), "{h:016x}: no root constant buffer with the switch");
            assert!(same_binding(&bounded, &on), "{h:016x}: the bounded form binds otherwise");
            assert_ne!(bounded.dxil, on.dxil, "{h:016x}");
            validate(&format!("{h:016x} off"), &off.dxil);
            validate(&format!("{h:016x} on"), &on.dxil);
            validate(&format!("{h:016x} bounded"), &bounded.dxil);
            eprintln!(
                "lighting {h:016x}: views {:?}; DXIL {} -> {} bytes (bounded {}), root dwords {} -> {}",
                on.const_roots,
                off.dxil.len(),
                on.dxil.len(),
                bounded.dxil.len(),
                off.user_data_dwords(),
                on.user_data_dwords()
            );
            lighting += 1;
        }
    }
    eprintln!("{composites} composites, {lighting} lighting");
    assert!(composites > 0 && lighting > 0, "a targeted program is not in the corpus");
}

/// The switch leaves every other program of the corpus byte for byte as it was: the first 200
/// (`--ignored`: all of them, slow).
#[test]
fn no_other_program_changes() {
    others(200);
}

#[test]
#[ignore = "every program of the corpus, twice: slow"]
fn no_other_program_of_the_whole_corpus_changes() {
    others(usize::MAX);
}

fn others(cap: usize) {
    let Some(data) = corpus() else { return };
    let mut n = 0;
    for raw in containers(&data) {
        let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
        let h = by_hash::hash(&c);
        if COMPOSITES.contains(&h) || LIGHTING.contains(&h) {
            continue;
        }
        if n >= cap {
            break;
        }
        n += 1;
        let (off, on) = (translated(raw, false, true), translated(raw, true, true));
        assert_eq!(off.ok(), on.ok(), "{h:016x}: another program changed");
    }
    eprintln!("{n} other programs alike");
}
