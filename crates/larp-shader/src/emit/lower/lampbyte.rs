//! `LARP_LAMP_BYTE_DECODE=1` (off by default; only with `LARP_SHADOW_ATLAS_LAYOUT` on): the tiled
//! lighting's read of the ray-traced local (lamp) shadows' atlas byte takes the visibility from
//! the byte's six high bits, `(byte >> 2) / 63`, in place of the whole byte over 255. A part of
//! `Lower` kept in its own file to keep `lower.rs` under the repository's file size limit.
//!
//! With the atlas layout (`by_hash/shadow_atlas.rs`) every writer of the atlas stores
//! `value << 2 | class`, the class being the pixel's history length (0..3), and with the lamp
//! fix (`by_hash/lamp_shadow.rs`) the value is `round(63 v)`. The tiled lighting's pixel programs
//! load the byte as an integer, convert it and scale it by 1/255, so the class is read as light:
//! up to 3/255 more in a pixel whose history is long, none where it restarted. A pixel in full
//! shadow is then lit at 0..3/255 of the lamp by its history alone, in patches that follow the
//! history's (a new history where a tile restarted, an old one beside it). Decoded, the class
//! is left out and a fully lit byte reads 1.
//!
//! The read is found by its shape, not by a program's hash (the lighting has many variants):
//! a float multiply by 1/255 (no modifiers) of an unsigned convert (no modifiers) of a value
//! an `image_load` loads, where the same loaded value is also read for its bits 4..7 (the
//! lighting's 4-bit atlas form, `v_bfe_u32 x, 4, 4`, which is left as it is). Every other
//! multiply, convert and load is translated as before. The idea: IBKR-BouncyBot's closed PR #452
//! (credited in CREDITS.md); this matcher and its code are ours.

#[allow(clippy::wildcard_imports)]
use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// 1/255 as the title's code holds it.
const INV_255: u32 = 0x3B80_8081;

/// Whether the decode is on: `LARP_LAMP_BYTE_DECODE` (off unless set on; read once) with the
/// shadow atlas layout, without which the byte holds the class in its high bits.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dilih_core::switch::on("LARP_LAMP_BYTE_DECODE") && crate::emit::shadow_atlas_layout())
}

/// This process's translations: programs with a read decoded, reads decoded.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`COUNTS`], as `[programs, reads]`.
pub(crate) fn counts() -> [u64; 2] {
    COUNTS.each_ref().map(|c| c.load(Relaxed))
}

/// Counts one translated program that decoded `reads` reads (none: not counted).
pub(crate) fn count(reads: u32) {
    if reads > 0 {
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(u64::from(reads), Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    /// For tests: the switch as a test sets it on this thread (`None`: as the run has it).
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`on`].
#[cfg(not(test))]
fn wanted() -> bool {
    on()
}

/// [`on`], or what a test set.
#[cfg(test)]
fn wanted() -> bool {
    TEST_ON.get().unwrap_or_else(on)
}

/// The atlas byte reads of a pixel program, with the switch on (nothing otherwise): the value
/// each matched multiply writes, with the loaded byte it scales.
pub(super) fn select(p: &Program, stage: HwStage) -> HashMap<Value, Value> {
    if stage != HwStage::Ps || !wanted() {
        return HashMap::new();
    }
    atlas_reads(p)
}

/// A VALU instruction's sources when it has no modifier of any kind.
fn bare(i: &Inst) -> Option<&[Operand]> {
    let Fields::Valu(v) = &i.fields else {
        return None;
    };
    let plain = v.dpp.is_none() && v.sdwa.is_none() && !v.clamp && v.omod == 0 && v.abs == 0 && v.neg == 0;
    plain.then_some(v.src.as_slice())
}

/// The atlas byte reads of `p` (see the module's text): the value each matched multiply writes,
/// with the loaded value it scales.
fn atlas_reads(p: &Program) -> HashMap<Value, Value> {
    scaled_bytes(p, true)
}

/// The multiplies by 1/255 of a converted loaded value in `p`, those whose value's bits 4..7
/// are read too only with `nibble`: the value each writes, with the loaded value it scales.
fn scaled_bytes(p: &Program, nibble: bool) -> HashMap<Value, Value> {
    let mut made: HashMap<Value, &Inst> = HashMap::new();
    let mut read_by: HashMap<Value, Vec<&Inst>> = HashMap::new();
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        for &(_, w) in &i.writes {
            made.insert(w, i);
        }
        for &(_, r) in &i.reads {
            read_by.entry(r).or_default().push(i);
        }
    }
    // a value's bits 4..7 taken: `v_bfe_u32 dst, x, 4, 4`
    let high_nibble = |u: &Inst, x: Value| {
        let four = |o: &Operand| matches!(o, Operand::Const(132) | Operand::Literal(4));
        u.name() == "v_bfe_u32"
            && matches!(bare(u), Some([Operand::Vector { reg, .. }, a, b]) if u.read(Reg::V(*reg)) == Some(x) && four(a) && four(b))
    };
    let mut reads = HashMap::new();
    for mul in p.blocks.iter().flat_map(|b| &b.insts) {
        if !matches!(mul.name(), "v_mul_f32" | "v_mul_legacy_f32") {
            continue;
        }
        let reg = match bare(mul) {
            Some([Operand::Literal(INV_255), Operand::Vector { reg, .. }] | [Operand::Vector { reg, .. }, Operand::Literal(INV_255)]) => *reg,
            _ => continue,
        };
        let Some(cvt) = mul.read(Reg::V(reg)).and_then(|f| made.get(&f)) else { continue };
        if cvt.name() != "v_cvt_f32_u32" {
            continue;
        }
        let Some([Operand::Vector { reg: from, .. }]) = bare(cvt) else { continue };
        let Some(byte) = cvt.read(Reg::V(*from)) else { continue };
        let loaded = made.get(&byte).is_some_and(|l| {
            matches!(l.name(), "image_load" | "image_load_mip") && matches!(l.fields, Fields::Image { d16: false, .. })
        });
        if !loaded || nibble && !read_by.get(&byte).is_some_and(|us| us.iter().any(|u| high_nibble(u, byte))) {
            continue;
        }
        let Some(&(_, result)) = mul.writes.iter().find(|w| matches!(w.0, Reg::V(_))) else { continue };
        reads.insert(result, byte);
    }
    reads
}

impl Lower<'_> {
    /// The decoded visibility `(byte >> 2) / 63` when `inst` is a matched atlas byte read
    /// ([`select`]), else `None`.
    pub(super) fn lamp_byte(&mut self, inst: &Inst) -> Result<Option<V>, Why> {
        let Some(byte) = inst.writes.iter().find_map(|w| self.lamp_bytes.get(&w.1).copied()) else {
            return Ok(None);
        };
        let c = self.cur;
        let x = self.i32_of(byte)?;
        let two = self.s.m.i32(2);
        let value = self.s.m.bin(c, Bin::LShr, x, two);
        let value = self.s.m.cast(c, Cast::UiToFp, value, self.s.t.f32);
        let scale = self.s.m.f32((1.0f32 / 63.0).to_bits());
        self.lamp_byte_reads += 1;
        Ok(Some(self.s.m.bin(c, Bin::Mul, value, scale)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDPGM: u32 = 0xBF81_0000;
    /// image_load v5, v[0:1], s[8:15] dmask:0x1 dim:2D
    const LOAD: [u32; 2] = [0xF000_0108, 0x0002_0500];
    /// v_cvt_f32_u32 v6, v5
    const CVT: u32 = 0x7E0C_0D05;
    /// v_mul_f32 v7, 1/255, v6 (src0 the literal)
    const MUL: [u32; 2] = [0x100E_0CFF, INV_255];
    /// v_bfe_u32 v8, v5, 4, 4
    const BFE: [u32; 2] = [0xD548_0008, 0x0211_0905];

    fn program(words: &[u32]) -> Program {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&bytes, false, 16).expect("ir::build")
    }

    fn matched(words: &[u32]) -> usize {
        atlas_reads(&program(words)).len()
    }

    fn words(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).chain([ENDPGM]).collect()
    }

    #[test]
    fn the_words_decode_as_named() {
        let p = program(&words(&[&LOAD, &[CVT], &MUL, &BFE]));
        let names: Vec<&str> = p.blocks[0].insts.iter().map(Inst::name).collect();
        assert_eq!(names, ["image_load", "v_cvt_f32_u32", "v_mul_f32", "v_bfe_u32", "s_endpgm"]);
    }

    #[test]
    fn a_scaled_byte_with_its_nibble_read_is_matched() {
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &MUL, &BFE])), 1);
        // (the nibble read first, and the literal second: v_mul_f32 v7, v6, 1/255, VOP3)
        let swapped = [0xD508_0007, 0x0001_FF06, INV_255];
        let p = program(&words(&[&LOAD, &BFE, &[CVT], &swapped]));
        assert_eq!(p.blocks[0].insts[3].name(), "v_mul_f32");
        assert_eq!(atlas_reads(&p).len(), 1);
        // (the legacy multiply: v_mul_legacy_f32 v7, 1/255, v6)
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &[MUL[0] - (1 << 25), INV_255], &BFE])), 1);
    }

    #[test]
    fn anything_else_is_left_as_it_is() {
        // no nibble read: an ordinary byte texel scaled to 0..1
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &MUL])), 0);
        // another scale
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &[MUL[0], 0x3C80_8081], &BFE])), 0);
        // another nibble (bits 0..3)
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &MUL, &[BFE[0], 0x0211_0105]])), 0);
        // the nibble of another value: v_bfe_u32 v8, v6, 4, 4
        assert_eq!(matched(&words(&[&LOAD, &[CVT], &MUL, &[BFE[0], BFE[1] + 1]])), 0);
        // a signed convert: v_cvt_f32_i32 v6, v5
        assert_eq!(matched(&words(&[&LOAD, &[CVT - (1 << 9)], &MUL, &BFE])), 0);
        // a convert with a clamp: v_cvt_f32_u32 v6, v5 clamp (VOP3)
        assert_eq!(matched(&words(&[&LOAD, &[0xD586_8006, 0x0000_0105], &MUL, &BFE])), 0);
    }

    #[test]
    fn the_decode_reads_the_six_high_bits() {
        // what the lowering computes, in f32 as the host does it
        let decode = |byte: u32| (byte >> 2) as f32 * (1.0f32 / 63.0);
        assert_eq!(decode(0xFF), 1.0);
        assert_eq!(decode(0xFC), 1.0);
        for class in 0..4 {
            assert_eq!(decode(class), 0.0);
            for v in 0..64u32 {
                let byte = v << 2 | class;
                assert!((decode(byte) - v as f32 / 63.0).abs() <= f32::EPSILON);
                // (the whole byte over 255, as before: off by up to 3/255)
                assert!((byte as f32 / 255.0 - v as f32 / 63.0).abs() <= 3.0 / 255.0 + 1e-6);
            }
        }
    }

    /// The corpus of the title's programs a run created (named by `LARP_TEST_CREATED_SHADERS`;
    /// skipped where that is unset; never in the repository): the programs whose reads are
    /// matched, each translated with the decode and without (the DXIL differs, both validate,
    /// the counts say each read was decoded), and the pixel programs that scale a loaded byte
    /// by 1/255 without the nibble read, translated alike either way.
    #[test]
    fn the_corpus_reads_are_decoded_and_nothing_else() {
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
        let (mut programs, mut pixel) = (0, 0);
        let mut matched = Vec::new();
        let mut others = Vec::new();
        for raw in containers {
            let Ok(c) = crate::dxbc::Container::parse(raw) else { continue };
            let Ok(native) = crate::emit::translated_program(&c) else { continue };
            programs += 1;
            if native.stage != HwStage::Ps {
                continue;
            }
            pixel += 1;
            let Ok(p) = crate::ir::build(&native.code, native.wave64, native.vgprs) else { continue };
            let (reads, scaled) = (atlas_reads(&p).len(), scaled_bytes(&p, false).len());
            if reads > 0 {
                matched.push((crate::emit::by_hash::hash(&c), reads, scaled, raw));
            } else if scaled > 0 {
                others.push((crate::emit::by_hash::hash(&c), scaled, raw));
            }
        }
        let reads: usize = matched.iter().map(|m| m.1).sum();
        eprintln!(
            "LARP_LAMP_BYTE_DECODE corpus: {programs} programs, {pixel} pixel programs; {} matched with {reads} reads; \
             {} other pixel programs scale a loaded byte by 1/255",
            matched.len(),
            others.len()
        );
        for (hash, reads, scaled, _) in &matched {
            eprintln!("  matched {hash:016x}: {reads} reads (of {scaled} scaled loaded values)");
        }
        for (hash, scaled, _) in &others {
            eprintln!("  left {hash:016x}: {scaled} scaled loaded values, no nibble read");
        }
        let mut validator =
            crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()).ok();
        if validator.is_none() {
            eprintln!("(no validator: DXIL not validated)");
        }
        let mut translate = |raw: &[u8], on: bool| {
            TEST_ON.set(Some(on));
            let before = counts();
            let shader = crate::emit::translate_with_ops(raw);
            TEST_ON.set(None);
            let after = counts();
            let shader = shader.map(|s| {
                if let Some(v) = validator.as_mut() {
                    let mut copy = s.dxil.clone();
                    v.validate(&mut copy).expect("DXIL validation failed");
                }
                s.dxil
            });
            (shader, after[1] - before[1])
        };
        let (mut validated, mut failed) = (0, 0);
        for (hash, reads, _, raw) in &matched {
            let (off, none) = translate(raw, false);
            let (on, decoded) = translate(raw, true);
            assert_eq!(none, 0);
            match (off, on) {
                (Ok(off), Ok(on)) => {
                    assert_ne!(off, on, "{hash:016x}: the decode changed nothing");
                    assert_eq!(decoded, *reads as u64, "{hash:016x}: reads decoded");
                    validated += 1;
                }
                (Err(_), Err(_)) => failed += 1,
                (off, on) => panic!("{hash:016x}: translates {} without, {} with", off.is_ok(), on.is_ok()),
            }
        }
        for (hash, _, raw) in &others {
            let (off, _) = translate(raw, false);
            let (on, decoded) = translate(raw, true);
            assert_eq!(decoded, 0, "{hash:016x}");
            assert_eq!(off.ok(), on.ok(), "{hash:016x}: an unmatched program changed");
        }
        eprintln!("  {validated} matched programs translated both ways (validated), {failed} translate neither way");
    }

    #[test]
    fn only_pixel_programs_with_the_switch_are_selected() {
        let p = program(&words(&[&LOAD, &[CVT], &MUL, &BFE]));
        TEST_ON.set(Some(true));
        let (cs, ps) = (select(&p, HwStage::Cs).len(), select(&p, HwStage::Ps).len());
        TEST_ON.set(Some(false));
        let off = select(&p, HwStage::Ps).len();
        TEST_ON.set(None);
        assert_eq!((cs, ps, off), (0, 1, 0));
    }
}
