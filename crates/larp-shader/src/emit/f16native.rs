//! `LARP_F16_NATIVE`: the console's 16-bit float results, narrowed from the
//! f32 the lowering computes them in, by a shorter sequence that gives the
//! same bits as the emulation (`Lower::f16_bits`) for every input.
//!
//! What the emulation costs: 43 operations per narrowing (round to nearest
//! even; 27 toward zero), most of them the path of results below the
//! smallest normal half (a variable shift with a sticky bit and a tie test),
//! and the infinity, overflow and NaN selects.
//!
//! Why not the host's own 16-bit conversion (`fptrunc` to `half`, SM 6.2
//! native 16-bit types): nothing in D3D fixes how it rounds. The translator
//! already found the legacy conversion (`f32tof16`) rounding toward zero on
//! NVIDIA, AMD and WARP where the console rounds to nearest even; whether
//! half denormals survive and which NaN comes out are not fixed either. So a
//! bare native conversion cannot be shown bit-identical for every input, and
//! is not emitted (see `LARP-BUILD-NOTES.md`, 6 Dec, for what would prove it
//! on the card). The short form below uses only operations whose result D3D
//! fixes exactly: integer arithmetic, bit casts, `Round_ne` / `Round_z` (to
//! an integer, exact by definition) and `fptoui` of an integer-valued float
//! under 2^11. It needs no device feature beyond what every translation
//! already needs (SM 6.6).
//!
//! The short form, on `a` = |x| bits:
//! - normal halves: as the emulation, `(a - 0x3800_0000 + 0xFFF + lsb) >> 13`
//!   (toward zero: `(a - 0x3800_0000) >> 13`), an overflow to infinity
//!   (toward zero: to 0x7BFF, infinity itself kept);
//! - below the smallest normal half (a < 0x3880_0000): `fptoui(round(f))`,
//!   with `f` the float whose bits are `a + 0x0C00_0000`: |x| * 2^24 exactly
//!   (the exponent field moved up by 24, never past 136), rounded to an integer
//!   as the mode says; that integer is the half's bits (1024 is the smallest
//!   normal half, 0x400, which is right). An f32 denormal gives a value under
//!   2^-102 there, so 0, as the emulation's flush;
//! - NaN: the emulation's own NaN (the payload's top 10 bits, quieted);
//! - the sign or'ed back.
//!
//! Results that are already a half (`exact`: max, min, med3, max3, min3,
//! floor, ceil, trunc, rndne, with no output modifier; clamp keeps them one)
//! skip the rounding: `(a - 0x3800_0000) >> 13`, and `fptoui(f)` without the
//! round. These equal the emulation for every f32 that is a half, an
//! infinity or a NaN; the f32 those operations give is always one of these
//! (D3D: min/max return an operand, the rounding operations are exact).
//!
//! Modes (unset, `0`, `off`: today's translation byte for byte):
//! - `1`: the short form at every narrowing. Part of the shader cache's key
//!   (`larp_shader::SWITCHES`). GIMZZY's `report` (counts by producing
//!   operation) and its exact form for results that are already a half are
//!   not ported: every narrowing takes the rounded short form.
//!
//! Ported from GIMZZY's larp fork v3.0.0 (GPL-3.0-or-later).

/// `LARP_F16_NATIVE`, read once: `1` (or `on`) takes the short form; anything else is
/// today's emulation.
pub fn f16_native_live() -> bool {
    static LIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LIVE.get_or_init(|| dilih_core::switch::on("LARP_F16_NATIVE"))
}

#[cfg(test)]
pub(crate) mod model {
    pub fn emulated(x: u32, rtz: bool) -> u32 {
        let t = x >> 16;
        let sign = t & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
            up >> 13
        };
        let (inf, big) = (0x7C00, if rtz { 0x7BFF } else { 0x7C00 });
        let normal = if normal >= inf { big } else { normal };
        let normal = if a == 0x7F80_0000 { inf } else { normal };
        let e = a >> 23;
        let s = 126u32.wrapping_sub(e);
        let s = if s > 31 { 31 } else { s };
        let mant = (a & 0x7F_FFFF) | 0x80_0000;
        let mant = if e == 0 { 0 } else { mant };
        let q = mant.wrapping_shr(s);
        let den = if rtz {
            q
        } else {
            let s1 = s.wrapping_sub(1);
            let half = mant.wrapping_shr(s1) & 1;
            let below = 1u32.wrapping_shl(s1).wrapping_sub(1);
            let rest = u32::from(mant & below != 0);
            let lsb = q & 1;
            let tie = rest | lsb;
            let up = half & tie;
            q.wrapping_add(up)
        };
        let small = a < 0x3880_0000;
        let r = if small { den } else { normal };
        let is_nan = a > 0x7F80_0000;
        let nan = ((a >> 13) & 0x3FF) | 0x7E00;
        let r = if is_nan { nan } else { r };
        r | sign
    }

    pub fn short(x: u32, rtz: bool, exact: bool) -> u32 {
        let t = x >> 16;
        let sign = t & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if exact || rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
            up >> 13
        };
        let inf = 0x7C00;
        let over = normal >= inf;
        let normal = if rtz && !exact {
            let big = if over { 0x7BFF } else { normal };
            if a == 0x7F80_0000 { inf } else { big }
        } else if over {
            inf
        } else {
            normal
        };
        let f = f32::from_bits(a.wrapping_add(0x0C00_0000));
        let f = if exact {
            f
        } else if rtz {
            f.trunc()
        } else {
            f.round_ties_even()
        };
        let den = f as u32;
        let small = a < 0x3880_0000;
        let r = if small { den } else { normal };
        let is_nan = a > 0x7F80_0000;
        let nan = ((a >> 13) & 0x3FF) | 0x7E00;
        let r = if is_nan { nan } else { r };
        r | sign
    }

    /// The half `h` as an f64 (exact).
    pub fn half_to_f64(h: u16) -> f64 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let (e, m) = (i32::from(h >> 10 & 0x1F), f64::from(h & 0x3FF));
        sign * match e {
            0 => m * 2f64.powi(-24),
            31 if m == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            _ => (1024.0 + m) * 2f64.powi(e - 25),
        }
    }

    /// `x` rounded to a half as IEEE 754 does (to nearest even, half denormals kept, past the
    /// largest half an infinity); a NaN gives 0x7E00 (with the sign).
    pub fn f64_to_half(x: f64) -> u16 {
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let a = x.abs();
        if a.is_nan() {
            return 0x7E00 | sign;
        }
        if a == f64::INFINITY {
            return 0x7C00 | sign;
        }
        if a == 0.0 {
            return sign;
        }
        // 2^e <= a < 2^(e + 1); the half's unit in the last place there is 2^q.
        let e = ((a.to_bits() >> 52) as i32) - 1023;
        let q = e.max(-14) - 10;
        let r = (a * 2f64.powi(-q)).round_ties_even();
        if r * 2f64.powi(q) >= 65536.0 {
            return 0x7C00 | sign;
        }
        let r = r as u32;
        if q == -24 {
            // below the smallest normal half: the bits are the multiple of 2^-24 (1024 is 0x400)
            return sign | r as u16;
        }
        let (r, e) = if r == 2048 { (1024, e + 1) } else { (r, e) };
        if e > 15 {
            return 0x7C00 | sign;
        }
        sign | ((e + 15) as u16) << 10 | (r - 1024) as u16
    }

    /// IEEE's half sum (`op` 0), difference (1) or product (2) of halves `a` and `b`: what a
    /// native half operation gives (`LARP_F16_ALU_NATIVE`), from the exact result in f64 (two
    /// halves' sum or product has at most 41 bits).
    pub fn half_ieee(op: u8, a: u16, b: u16) -> u16 {
        let (x, y) = (half_to_f64(a), half_to_f64(b));
        f64_to_half(match op {
            0 => x + y,
            1 => x - y,
            _ => x * y,
        })
    }

    /// The emulation's result of the same operation: the halves widened to f32, the operation
    /// in f32, the result narrowed to nearest even ([`emulated`]): the console's result, and
    /// the translation's with `LARP_FAST_FP=0`.
    pub fn half_emulated(op: u8, a: u16, b: u16) -> u16 {
        let (x, y) = (half_to_f64(a) as f32, half_to_f64(b) as f32);
        let r = match op {
            0 => x + y,
            1 => x - y,
            _ => x * y,
        };
        emulated(r.to_bits(), false) as u16
    }

    /// Whether half `h` is a NaN.
    pub fn half_nan(h: u16) -> bool {
        h & 0x7C00 == 0x7C00 && h & 0x3FF != 0
    }
}

#[cfg(test)]
mod tests {
    use super::model::{emulated, short};

    /// The f32 of half `h`, exactly, built in f64 (independent of both forms).
    fn widen(h: u32) -> u32 {
        let sign = (h & 0x8000) << 16;
        let e = (h >> 10) & 0x1F;
        let m = h & 0x3FF;
        if e == 0x1F {
            return sign | 0x7F80_0000 | m << 13;
        }
        let v = if e == 0 {
            f64::from(m) * 2f64.powi(-24)
        } else {
            f64::from(m + 1024) * 2f64.powi(e as i32 - 25)
        };
        (v as f32).to_bits() | sign
    }

    /// IEEE binary16 of the f32 `x`, from its exact value in f64: to nearest
    /// even, or toward zero (`rtz`: an overflow gives the largest half). As the
    /// console narrows: an f32 denormal reads as zero; a NaN keeps the top of
    /// its payload, quieted.
    fn ieee(x: u32, rtz: bool) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        if a > 0x7F80_0000 {
            return sign | 0x7E00 | ((a >> 13) & 0x3FF);
        }
        if a == 0x7F80_0000 {
            return sign | 0x7C00;
        }
        if a < 0x80_0000 {
            return sign;
        }
        sign | ieee_magnitude(f64::from(f32::from_bits(a)), rtz)
    }

    /// The binary16 bits of a finite `v >= 0` (no sign), rounded once from `v`.
    fn ieee_magnitude(v: f64, rtz: bool) -> u32 {
        let sign = 0;
        if v.is_infinite() {
            return 0x7C00;
        }
        let round = |q: f64| if rtz { q.trunc() } else { q.round_ties_even() };
        if v < 2f64.powi(-14) {
            return sign | round(v * 2f64.powi(24)) as u32;
        }
        let mut e = v.log2().floor() as i32;
        // (log2 of a value just under a power of two may round up)
        if 2f64.powi(e) > v {
            e -= 1;
        }
        let mut m = round(v / 2f64.powi(e - 10)) as u32;
        if m == 2048 {
            m = 1024;
            e += 1;
        }
        if e > 15 {
            return sign | if rtz { 0x7BFF } else { 0x7C00 };
        }
        sign | ((e + 15) as u32) << 10 | (m - 1024)
    }

    /// Every half, widened, narrows back to itself in every form; NaNs as the console's.
    #[test]
    fn every_half_round_trips_in_every_form() {
        for h in 0..=0xFFFFu32 {
            let x = widen(h);
            let nan = (h & 0x7FFF) > 0x7C00;
            let want = if nan { (h & 0x8000) | 0x7E00 | (h & 0x3FF) } else { h };
            for rtz in [false, true] {
                assert_eq!(ieee(x, rtz), want, "reference h={h:#06x} rtz={rtz}");
                assert_eq!(emulated(x, rtz), want, "emulation h={h:#06x} rtz={rtz}");
                assert_eq!(short(x, rtz, false), want, "short h={h:#06x} rtz={rtz}");
                assert_eq!(short(x, rtz, true), want, "short exact h={h:#06x} rtz={rtz}");
            }
        }
    }

    /// A fixed sample of f32 bit patterns: every top 19 bits (sign, exponent,
    /// top 10 mantissa bits) with the low 13 bits at the rounding edges and
    /// two pseudo-random values.
    fn sample() -> impl Iterator<Item = u32> {
        const LOW: [u32; 12] = [0, 1, 0x7FF, 0x800, 0x801, 0xFFE, 0xFFF, 0x1000, 0x1001, 0x17FF, 0x1800, 0x1FFF];
        let mut seed = 0x9E37_79B9u32;
        (0..1u32 << 19).flat_map(move |hi| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = seed >> 19;
            LOW.iter().copied().chain([r, r ^ 0x1555]).map(move |lo| hi << 13 | lo)
        })
    }

    /// The emulation is IEEE (to nearest even and toward zero) and the short
    /// form is the emulation, bit for bit, on the sample.
    #[test]
    fn sampled_f32_short_form_is_the_emulation_is_ieee() {
        for x in sample() {
            for rtz in [false, true] {
                let e = emulated(x, rtz);
                assert_eq!(e, ieee(x, rtz), "emulation vs IEEE x={x:#010x} rtz={rtz}");
                assert_eq!(short(x, rtz, false), e, "short vs emulation x={x:#010x} rtz={rtz}");
            }
        }
    }

    /// The exact form equals the emulation on every NaN payload (sampled) and infinity.
    #[test]
    fn exact_form_on_nans_and_infinities() {
        for m in (1..0x80_0000u32).step_by(7).chain([0x40_0000, 0x7F_FFFF, 0x1FFF, 0x2000]) {
            for s in [0, 0x8000_0000] {
                let x = s | 0x7F80_0000 | m;
                for rtz in [false, true] {
                    assert_eq!(short(x, rtz, true), emulated(x, rtz), "x={x:#010x} rtz={rtz}");
                }
            }
        }
        for x in [0x7F80_0000u32, 0xFF80_0000] {
            for rtz in [false, true] {
                assert_eq!(short(x, rtz, true), emulated(x, rtz));
            }
        }
    }

    /// Per producing operation: f32 results made as the lowering makes them
    /// (from halves, in f32), narrowed by both forms; the IEEE half operation
    /// on the exact values for sums, differences and products.
    #[test]
    fn per_operation_kind_sampled() {
        let f = |h: u32| f32::from_bits(widen(h));
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for _ in 0..400_000 {
            let (ha, hb, hc) = (next(), next(), next());
            let (a, b, c) = (f(ha), f(hb), f(hc));
            let nan_in = [ha, hb, hc].iter().any(|h| (h & 0x7FFF) > 0x7C00);
            let rounded: [(&str, f32); 7] = [
                ("v_add_f16", a + b),
                ("v_sub_f16", a - b),
                ("v_mul_f16", a * b),
                ("v_fma_f16", a.mul_add(b, c)),
                ("v_mad_f16", a * b + c),
                ("v_rcp_f16", 1.0 / a),
                ("v_sqrt_f16", a.abs().sqrt()),
            ];
            for (kind, r) in rounded {
                let x = r.to_bits();
                for rtz in [false, true] {
                    assert_eq!(short(x, rtz, false), emulated(x, rtz), "{kind} x={x:#010x} rtz={rtz}");
                }
                // Sums, differences and products of halves are exact in f64; f32 holds
                // 2 x 11 + 2 bits, so its rounding then ours is the IEEE half result.
                if !nan_in && matches!(kind, "v_add_f16" | "v_sub_f16" | "v_mul_f16") {
                    let (a, b) = (f64::from(a), f64::from(b));
                    let exact = match kind {
                        "v_add_f16" => a + b,
                        "v_sub_f16" => a - b,
                        _ => a * b,
                    };
                    if !exact.is_nan() {
                        let s = if exact.is_sign_negative() { 0x8000 } else { 0 };
                        let want = s | ieee_magnitude(exact.abs(), false);
                        assert_eq!(short(x, false, false), want, "{kind} IEEE x={x:#010x}");
                    }
                }
            }
            let exact_kinds: [(&str, f32); 7] = [
                ("v_max_f16", a.max(b)),
                ("v_min_f16", a.min(b)),
                ("v_med3_f16", a.max(b).min(a.min(b).max(c))),
                ("v_trunc_f16", a.trunc()),
                ("v_floor_f16", a.floor()),
                ("v_ceil_f16", a.ceil()),
                ("v_rndne_f16", a.round_ties_even()),
            ];
            for (kind, r) in exact_kinds {
                let x = r.to_bits();
                for rtz in [false, true] {
                    let e = emulated(x, rtz);
                    assert_eq!(short(x, rtz, true), e, "{kind} exact x={x:#010x} rtz={rtz}");
                    assert_eq!(short(x, rtz, false), e, "{kind} x={x:#010x} rtz={rtz}");
                }
            }
            // Any f32 (v_cvt_f16_f32, d16 loads, interpolation, v_cvt_pkrtz toward zero).
            let any = next() << 16 | next();
            for rtz in [false, true] {
                assert_eq!(short(any, rtz, false), emulated(any, rtz), "any x={any:#010x} rtz={rtz}");
            }
        }
    }

    /// Every f32 bit pattern, both roundings: `cargo test --release -p larp-shader
    /// -- --ignored f16_every_f32`.
    #[test]
    #[ignore = "2^32 inputs; run with --release"]
    fn f16_every_f32() {
        for x in 0..=u32::MAX {
            for rtz in [false, true] {
                assert_eq!(short(x, rtz, false), emulated(x, rtz), "x={x:#010x} rtz={rtz}");
            }
        }
    }

    /// `LARP_F16_ALU_NATIVE`'s claim, on the CPU: IEEE's half sum, difference and product (what
    /// a native half operation gives) equal the emulation's (the operation in f32, narrowed to
    /// nearest even) for every pair of halves that gives no NaN. Here every half against a
    /// spread of others (the edges, denormals, ties); every pair behind `--ignored`.
    #[test]
    fn native_half_sums_differences_and_products_equal_the_emulation() {
        let mut others: Vec<u16> = vec![
            0, 0x8000, 1, 0x8001, 2, 0x3FF, 0x400, 0x401, 0x7FF, 0x3C00, 0xBC00, 0x3C01, 0x3BFF, 0x7BFF, 0xFBFF, 0x7C00,
            0xFC00, 0x7E00, 0x0200, 0x1000, 0x2000, 0x5640, 0x6400, 0x7800, 0x7A00, 0x0001, 0x8200, 0x3555, 0xC248,
        ];
        let mut r = 0x9E37_79B9u32;
        while others.len() < 96 {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            others.push(r as u16);
        }
        for a in 0..=u16::MAX {
            for &b in &others {
                for op in 0..3 {
                    for (a, b) in [(a, b), (b, a)] {
                        let want = super::model::half_ieee(op, a, b);
                        if super::model::half_nan(want) {
                            continue;
                        }
                        let got = super::model::half_emulated(op, a, b);
                        assert_eq!(got, want, "op {op} of {a:#06x} and {b:#06x}");
                    }
                }
            }
        }
    }

    /// [`native_half_sums_differences_and_products_equal_the_emulation`] for every pair.
    /// `cargo test -p larp-shader --release every_pair_of_halves -- --ignored`
    #[test]
    #[ignore = "every pair of halves (2^32, three operations): minutes"]
    fn every_pair_of_halves_sums_and_multiplies_as_the_emulation() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u32;
        let wrong = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..threads {
                let wrong = &wrong;
                s.spawn(move || {
                    let mut a = t;
                    while a <= 0xFFFF {
                        for b in 0..=u16::MAX {
                            for op in 0..3 {
                                let want = super::model::half_ieee(op, a as u16, b);
                                if !super::model::half_nan(want) && super::model::half_emulated(op, a as u16, b) != want {
                                    wrong.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        a += threads;
                    }
                });
            }
        });
        assert_eq!(wrong.into_inner(), 0);
    }

    #[test]
    fn the_half_reference_rounds_as_ieee() {
        use super::model::{f64_to_half, half_to_f64};
        for h in 0..=u16::MAX {
            if !super::model::half_nan(h) {
                assert_eq!(f64_to_half(half_to_f64(h)), h, "{h:#06x}");
            }
        }
        // ties to even, the smallest denormal's half rounds to 0, the largest half's half-ulp
        // rounds to infinity
        assert_eq!(f64_to_half(1.0 + 2f64.powi(-11)), 0x3C00);
        assert_eq!(f64_to_half(1.0 + 3.0 * 2f64.powi(-11)), 0x3C02);
        assert_eq!(f64_to_half(2f64.powi(-25)), 0);
        assert_eq!(f64_to_half(3.0 * 2f64.powi(-26)), 1);
        assert_eq!(f64_to_half(65520.0), 0x7C00);
        assert_eq!(f64_to_half(65519.0), 0x7BFF);
        assert_eq!(f64_to_half(-0.0), 0x8000);
    }
}
