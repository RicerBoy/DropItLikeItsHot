//! `LARP_COMPOSITE_LEAN`: the title's final composite pixel programs read their constant view
//! through a root constant buffer (`lower/roots.rs`, `by_hash::composite_lean`).

use super::by_hash;
use super::{TEST_COMPOSITE_LEAN, TEST_CONST_ROOT_HOST_BOUNDS};

/// The twelve composites, as `by_hash::COMPOSITE` and `larp-gpu` `postfx.rs` list them.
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

/// The containers of the corpus a run created (named by `LARP_TEST_CREATED_SHADERS`; never in
/// the repository), `None` (said) where that is unset or unreadable.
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

/// `raw` translated with the switch `on` and `LARP_CONST_ROOT_HOST_BOUNDS` as `host_bounds`.
fn translated(raw: &[u8], on: bool, host_bounds: bool) -> Result<super::HostShader, super::ShaderError> {
    let was = (TEST_COMPOSITE_LEAN.replace(Some(on)), TEST_CONST_ROOT_HOST_BOUNDS.replace(Some(host_bounds)));
    let shader = super::translate_with_ops(raw);
    TEST_COMPOSITE_LEAN.set(was.0);
    TEST_CONST_ROOT_HOST_BOUNDS.set(was.1);
    shader
}

#[test]
fn the_switch_names_the_twelve_composites_only() {
    let was = TEST_COMPOSITE_LEAN.replace(Some(true));
    // (the hashes the layer logs, by `by_hash::hash`'s reading of the 16 hex digits)
    for h in COMPOSITES {
        assert!(by_hash::composite_lean_test_of(h), "{h:016x}");
    }
    for h in [0x7aff_bd5b_baa8_30f3_u64, 0x1cd9_0000_0000_0000, 0] {
        assert!(!by_hash::composite_lean_test_of(h), "{h:016x}");
    }
    TEST_COMPOSITE_LEAN.set(Some(false));
    assert!(!by_hash::composite_lean_test_of(COMPOSITES[0]));
    TEST_COMPOSITE_LEAN.set(was);
}

/// The composites of the corpus: with the switch each reads at least one constant view through
/// a root constant buffer (the DXIL differs, both forms validate), in the bounded form whatever
/// `LARP_CONST_ROOT_HOST_BOUNDS` says (a draw has no bounded twin); without it, none. The first
/// 300 other pixel programs translate alike either way.
#[test]
fn the_composites_read_their_constants_through_root_constant_buffers() {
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
    let (mut found, mut others) = (0, 0);
    for raw in containers(&data) {
        let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
        let h = by_hash::hash(&c);
        if COMPOSITES.contains(&h) {
            let off = translated(raw, false, true).expect("translates without the switch");
            let on = translated(raw, true, true).expect("translates with the switch");
            let on_guarded = translated(raw, true, false).expect("translates with the switch, guards kept");
            assert!(off.const_roots.is_empty(), "{h:016x}: a root constant buffer without the switch");
            assert!(!on.const_roots.is_empty(), "{h:016x}: no root constant buffer with the switch");
            assert_ne!(off.dxil, on.dxil, "{h:016x}");
            assert_eq!(on, on_guarded, "{h:016x}: the host bounds changed a pixel program");
            validate(&format!("{h:016x} off"), &off.dxil);
            validate(&format!("{h:016x} on"), &on.dxil);
            eprintln!(
                "{h:016x}: {} constant views through root constant buffers ({:?}); DXIL {} -> {} bytes",
                on.const_roots.len(),
                on.const_roots,
                off.dxil.len(),
                on.dxil.len()
            );
            found += 1;
        } else if others < 300 {
            let Ok(native) = super::translated_program(&c) else { continue };
            if native.stage != crate::HwStage::Ps {
                continue;
            }
            others += 1;
            let (off, on) = (translated(raw, false, true), translated(raw, true, true));
            assert_eq!(off.ok(), on.ok(), "{h:016x}: another pixel program changed");
        }
    }
    eprintln!("{found} composites, {others} other pixel programs");
}
