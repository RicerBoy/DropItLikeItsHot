// `LARP_F16_ALU_NATIVE`'s proof on a card (`f16host_tests`): the card's native half sum,
// difference and product (`fadd`/`fsub`/`fmul half` in DXIL, what the translation emits) against
// the emulation (the halves widened to f32, the operation in f32, narrowed to nearest even by the
// integer port of `Lower::f16_bits`), for every pair of halves; and against the form the
// translation makes without the switch while `LARP_FAST_FP` is on (narrowed by the card's own
// `f32tof16`), to count where the switch changes what this card gave. Compile with
// `dxc -T cs_6_6 -E main -enable-16bit-types`.
//
// Each thread takes 64 pairs: a = (base + thread * 64 + k) >> 16, b = its low 16 bits; `op`
// 0 sum, 1 difference, 2 product. out[0]: pairs whose native result is not a NaN and differs
// from the emulation's (the first 1,000 as (pair, native, emulated) at out[8 + 3i], bytes 32 on); out[1]:
// pairs whose native result is no NaN and differs from the `f32tof16` form; out[2]: thread
// groups run; out[3]: pairs whose native result is a NaN; out[4]: pairs whose result is a half
// denormal (shows they were reached and kept).

RWByteAddressBuffer outb : register(u0);
cbuffer Case : register(b0) {
    uint base;
    uint op;
};

uint emulated(uint x) {
    uint t = x >> 16;
    uint sign = t & 0x8000;
    uint a = x & 0x7FFFFFFF;
    uint rebased = a - 0x38000000;
    uint lsb = (rebased >> 13) & 1;
    uint up = rebased + 0xFFF + lsb;
    uint normal = up >> 13;
    normal = normal >= 0x7C00 ? 0x7C00 : normal;
    normal = a == 0x7F800000 ? 0x7C00 : normal;
    uint e = a >> 23;
    uint s = 126 - e;
    s = s > 31 ? 31 : s;
    uint mant = (a & 0x7FFFFF) | 0x800000;
    mant = e == 0 ? 0 : mant;
    uint q = mant >> s;
    uint s1 = s - 1;
    uint halfbit = (mant >> (s1 & 31)) & 1;
    uint below = (1u << (s1 & 31)) - 1;
    uint rest = (mant & below) != 0 ? 1 : 0;
    uint tie = rest | (q & 1);
    uint den = q + (halfbit & tie);
    uint r = a < 0x38800000 ? den : normal;
    uint nan = ((a >> 13) & 0x3FF) | 0x7E00;
    r = a > 0x7F800000 ? nan : r;
    return r | sign;
}

// The half bits `h` as an f32, exactly (integer arithmetic only: no conversion the card rounds
// or flushes).
float widen(uint h) {
    uint sign = (h & 0x8000) << 16;
    uint e = (h >> 10) & 0x1F;
    uint m = h & 0x3FF;
    if (e == 0) {
        // m * 2^-24 (an integer below 2^10, exact as a float, times a power of two)
        return asfloat(sign | asuint((float)m * asfloat(0x33800000)));
    }
    if (e == 31) {
        return asfloat(sign | 0x7F800000 | (m << 13));
    }
    return asfloat(sign | ((e + 112) << 23) | (m << 13));
}

[numthreads(1024, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex) {
    uint thread = group.x * 1024 + index;
    for (uint k = 0; k < 64; k++) {
        uint pair = base + thread * 64 + k;
        uint ua = pair >> 16;
        uint ub = pair & 0xFFFF;
        half ha = asfloat16((uint16_t)ua);
        half hb = asfloat16((uint16_t)ub);
        precise half hn = op == 0 ? ha + hb : (op == 1 ? ha - hb : ha * hb);
        uint native = (uint)asuint16(hn);
        precise float fa = widen(ua);
        precise float fb = widen(ub);
        precise float fr = op == 0 ? fa + fb : (op == 1 ? fa - fb : fa * fb);
        uint want = emulated(asuint(fr));
        uint legacy = f32tof16(fr);
        bool is_nan = (native & 0x7C00) == 0x7C00 && (native & 0x3FF) != 0;
        if (is_nan) {
            outb.InterlockedAdd(12, 1);
            continue;
        }
        if ((native & 0x7C00) == 0 && (native & 0x3FF) != 0) {
            outb.InterlockedAdd(16, 1);
        }
        if (native != want) {
            uint i;
            outb.InterlockedAdd(0, 1, i);
            if (i < 1000) {
                outb.Store3(32 + 12 * i, uint3(pair, native, want));
            }
        }
        if (native != (legacy & 0xFFFF)) {
            outb.InterlockedAdd(4, 1);
        }
    }
    if (index == 0) {
        outb.InterlockedAdd(8, 1);
    }
}
