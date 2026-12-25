//! `LARP_RQ_DEAD_LDS`: the listed ray-query programs of the corpus without the LDS nothing reads
//! (`dead_lds.rs`).

use super::{by_hash, dead_lds, sites};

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

/// `raw` translated with the switch `on`, and the LDS bytes it left out.
fn translated(raw: &[u8], on: bool) -> (Result<super::HostShader, super::ShaderError>, u64) {
    let was = dead_lds::TEST_ON.replace(Some(on));
    let before = dead_lds::counts()[1];
    let shader = super::translate_with_ops(raw);
    let freed = dead_lds::counts()[1] - before;
    dead_lds::TEST_ON.set(was);
    (shader, freed)
}

/// Every listed ray-query program of the corpus translates with the switch as without it, or
/// without its LDS (both forms validate; the same where the clean-up had taken it already);
/// b58eb3ca and 6d7fe774 lose their 2,048-byte stack.
#[test]
fn ray_query_programs_lose_the_lds_nothing_reads() {
    let Some(data) = corpus() else { return };
    if !sites::host_ray_queries() {
        eprintln!("skipped: LARP_SOFTWARE_RT=1");
        return;
    }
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
    let (mut listed, mut stripped, mut bytes) = (0, 0, 0);
    let mut seen = std::collections::HashSet::new();
    let mut lost = Vec::new();
    for raw in containers(&data) {
        let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
        let h = by_hash::hash(&c);
        if !sites::listed(h) || !seen.insert(h) {
            continue;
        }
        listed += 1;
        let (off, none) = translated(raw, false);
        let (on, freed) = translated(raw, true);
        assert_eq!(none, 0, "{h:016x}: left out LDS with the switch off");
        let (Ok(off), Ok(on)) = (off, on) else {
            panic!("{h:016x}: translates with the switch as without it");
        };
        if freed == 0 {
            assert_eq!(off, on, "{h:016x}: changed with no LDS left out");
            continue;
        }
        if off == on {
            // (the clean-up had already taken the writes and the array: nothing changes)
            eprintln!("{h:016x}: {freed} LDS bytes left out; the DXIL had none already");
            continue;
        }
        validate(&format!("{h:016x} off"), &off.dxil);
        validate(&format!("{h:016x} on"), &on.dxil);
        eprintln!("{h:016x}: {freed} LDS bytes a group left out; DXIL {} -> {} bytes", off.dxil.len(), on.dxil.len());
        stripped += 1;
        bytes += freed;
        lost.push(h);
    }
    eprintln!("{listed} listed ray-query programs, {stripped} without their LDS ({bytes} bytes)");
    if listed > 0 {
        for h in [0xb58e_b3ca_6ee4_6427_u64, 0x6d7f_e774_5ab9_c6d8] {
            assert!(lost.contains(&h) || !seen.contains(&h), "{h:016x} kept its LDS");
        }
    }
}

/// `LARP_0A5E_FIX`: the hair shadow masks of the corpus translate without the list-word pass
/// (both forms validate); the first 100 other compute programs translate alike either way.
#[test]
fn the_hair_shadow_masks_keep_their_list_reads_in_place() {
    let Some(data) = corpus() else { return };
    let mut validator = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()).ok();
    let mut validate = |what: &str, dxil: &[u8]| {
        if let Some(v) = validator.as_mut() {
            let mut copy = dxil.to_vec();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e}"));
        }
    };
    let fixed = |raw: &[u8], on: bool| {
        let was = super::TEST_HAIR_ONLY_FIX.replace(Some(on));
        let shader = super::translate_with_ops(raw);
        super::TEST_HAIR_ONLY_FIX.set(was);
        shader
    };
    let (mut found, mut others) = (0, 0);
    for raw in containers(&data) {
        let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
        let h = by_hash::hash(&c);
        if h == super::HAIR_ONLY {
            let (off, on) = (fixed(raw, false).expect("translates"), fixed(raw, true).expect("translates with the fix"));
            validate("off", &off.dxil);
            validate("on", &on.dxil);
            if super::list_words_early() {
                assert_ne!(off.dxil, on.dxil);
            }
            eprintln!("{h:016x}: DXIL {} -> {} bytes", off.dxil.len(), on.dxil.len());
            found += 1;
        } else if others < 100 {
            let Ok(native) = super::translated_program(&c) else { continue };
            if native.stage != crate::HwStage::Cs {
                continue;
            }
            others += 1;
            assert_eq!(fixed(raw, false).ok(), fixed(raw, true).ok(), "{h:016x}: another compute program changed");
        }
    }
    eprintln!("{found} hair shadow mask programs, {others} other compute programs");
}
