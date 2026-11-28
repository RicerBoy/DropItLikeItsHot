//! Compute shader replay suite (#61): record a translated shader's inputs and
//! outputs once from a diagnostics run (`VICTORY_REPLAY_RECORD=<dir>`), then
//! re-translate the recorded console container and re-run it on the card (or
//! WARP) inside `cargo test` to catch translator and pipeline regressions
//! without launching the game.
//!
//! - Plain release builds compile out all recording hooks (`diagnostics`
//!   feature only), so there is zero runtime impact on gameplay.
//! - Fixtures are zlib-compressed `.vreplay` files stored outside the repo
//!   (never committed; `*.vreplay` and `/replay-fixtures/` are gitignored).

#![cfg_attr(not(any(test, all(windows, feature = "diagnostics"))), allow(dead_code))]

#[cfg(any(test, all(windows, feature = "diagnostics")))]
use std::io::Write;
#[cfg(any(test, all(windows, feature = "diagnostics")))]
use std::path::Path;

/// File magic for `.vreplay` fixtures.
#[cfg(any(test, all(windows, feature = "diagnostics")))]
const MAGIC: &[u8; 4] = b"VREP";
/// Binary fixture format version.
#[cfg(any(test, all(windows, feature = "diagnostics")))]
const VERSION: u32 = 1;
/// Hard ceiling on decompressed fixture payload size (256 MiB) when reading.
#[cfg(test)]
const MAX_DECODED_BYTES: usize = 256 << 20;

/// How recorded and replayed output bytes are compared.
#[cfg(any(test, all(windows, feature = "diagnostics")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompareMode {
    /// Bitwise-exact match (default for integer / raw byte outputs).
    Exact,
    /// Per-dword IEEE 754 `f32` comparison allowing up to `max_ulp` ULPs.
    #[cfg_attr(not(test), allow(dead_code))]
    FloatUlp { max_ulp: u32 },
}

/// A single recorded output mismatch for diagnostics.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mismatch {
    pub(crate) byte_offset: usize,
    pub(crate) expected: u32,
    pub(crate) actual: u32,
    pub(crate) ulp_delta: u32,
}

/// Result of comparing a replayed output buffer/texture against its recorded
/// `after` bytes.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompareReport {
    pub(crate) matched: bool,
    pub(crate) total_elements: usize,
    pub(crate) mismatched_elements: usize,
    pub(crate) max_ulp_seen: u32,
    pub(crate) first_mismatches: Vec<Mismatch>,
}

/// A recorded root CBV or root SRV buffer binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RootBufferBinding {
    pub(crate) slot: u8,
    /// Byte offset bias added when a raw root view starts at a 16-byte aligned
    /// address below the title address (`USER_VIEW_BIAS`).
    pub(crate) bias: u32,
    pub(crate) bytes: Vec<u8>,
}

/// A recorded root UAV buffer binding with its bytes before and after dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RootUavBinding {
    pub(crate) slot: u8,
    pub(crate) bias: u32,
    pub(crate) before: Vec<u8>,
    pub(crate) after: Vec<u8>,
}

/// A descriptor-heap view binding referenced by the recorded dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TableViewBinding {
    /// Exact index in the shader-visible CBV/SRV/UAV descriptor heap.
    pub(crate) heap_index: u32,
    pub(crate) kind: TableViewKind,
}

/// Payload for a single view-heap descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TableViewKind {
    Cbv {
        bytes: Vec<u8>,
    },
    BufferSrv {
        format: u32,
        first_element: u32,
        num_elements: u32,
        stride: u32,
        raw: bool,
        bytes: Vec<u8>,
    },
    BufferUav {
        format: u32,
        first_element: u32,
        num_elements: u32,
        stride: u32,
        raw: bool,
        before: Vec<u8>,
        after: Vec<u8>,
    },
    Texture2dSrv {
        width: u32,
        height: u32,
        format: u32,
        row_pitch: u32,
        bytes: Vec<u8>,
        /// Additional mip levels (`1..mip_levels`) as `(row_pitch, bytes)`.
        extra_mips: Vec<(u32, Vec<u8>)>,
    },
    Texture2dUav {
        width: u32,
        height: u32,
        format: u32,
        row_pitch: u32,
        before: Vec<u8>,
        after: Vec<u8>,
    },
}

/// A sampler-heap descriptor used by the recorded dispatch.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SamplerBinding {
    pub(crate) heap_index: u32,
    pub(crate) filter: i32,
    pub(crate) address: [i32; 3],
    pub(crate) mip_lod_bias: f32,
    pub(crate) max_anisotropy: u32,
    pub(crate) comparison: i32,
    pub(crate) border: [f32; 4],
    pub(crate) min_lod: f32,
    pub(crate) max_lod: f32,
}

/// A complete self-contained compute shader replay fixture.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReplayFixture {
    /// 16-hex BLAKE3 prefix as logged by `victory_gpu::pipeline::Shader`.
    pub(crate) shader_hash: String,
    /// Original Xbox DXBC/DXIL/GFX10 container bytes. When non-empty, replay
    /// re-translates this container with the current translator.
    pub(crate) console_container: Vec<u8>,
    /// Optional translated DXIL fallback (used only if `console_container` is
    /// empty, e.g. in direct-DXIL harness tests).
    pub(crate) recorded_dxil: Vec<u8>,
    /// `Dispatch(x, y, z)` thread-group counts.
    pub(crate) groups: [u32; 3],
    /// Root 32-bit constants bound at `b0, space1` (`USER_DATA_SPACE`).
    pub(crate) user_data: Vec<u32>,
    pub(crate) root_cbvs: Vec<RootBufferBinding>,
    pub(crate) root_srvs: Vec<RootBufferBinding>,
    pub(crate) root_uavs: Vec<RootUavBinding>,
    pub(crate) table_views: Vec<TableViewBinding>,
    pub(crate) samplers: Vec<SamplerBinding>,
    pub(crate) compare_mode: CompareMode,
}

/// Compare two byte slices under `mode`, returning up to 8 mismatch entries.
#[cfg(test)]
pub(crate) fn compare_bytes(expected: &[u8], actual: &[u8], mode: CompareMode) -> CompareReport {
    const MAX_REPORTED: usize = 8;
    if expected.len() != actual.len() {
        return CompareReport {
            matched: false,
            total_elements: expected.len().max(actual.len()),
            mismatched_elements: expected.len().abs_diff(actual.len()),
            max_ulp_seen: u32::MAX,
            first_mismatches: vec![Mismatch {
                byte_offset: expected.len().min(actual.len()),
                expected: expected.len() as u32,
                actual: actual.len() as u32,
                ulp_delta: u32::MAX,
            }],
        };
    }

    match mode {
        CompareMode::Exact => {
            let dwords = expected.len() / 4;
            let mut mismatched = 0usize;
            let mut first = Vec::new();
            for i in 0..dwords {
                let off = i * 4;
                let e = u32::from_le_bytes(expected[off..off + 4].try_into().unwrap());
                let a = u32::from_le_bytes(actual[off..off + 4].try_into().unwrap());
                if e != a {
                    mismatched += 1;
                    if first.len() < MAX_REPORTED {
                        first.push(Mismatch {
                            byte_offset: off,
                            expected: e,
                            actual: a,
                            ulp_delta: e.abs_diff(a),
                        });
                    }
                }
            }
            let tail = dwords * 4;
            for off in tail..expected.len() {
                if expected[off] != actual[off] {
                    mismatched += 1;
                    if first.len() < MAX_REPORTED {
                        first.push(Mismatch {
                            byte_offset: off,
                            expected: u32::from(expected[off]),
                            actual: u32::from(actual[off]),
                            ulp_delta: u32::from(expected[off].abs_diff(actual[off])),
                        });
                    }
                }
            }
            CompareReport {
                matched: mismatched == 0,
                total_elements: dwords + (expected.len() - tail),
                mismatched_elements: mismatched,
                max_ulp_seen: if mismatched == 0 { 0 } else { 1 },
                first_mismatches: first,
            }
        }
        CompareMode::FloatUlp { max_ulp } => {
            let dwords = expected.len() / 4;
            let mut mismatched = 0usize;
            let mut max_seen = 0u32;
            let mut first = Vec::new();
            for i in 0..dwords {
                let off = i * 4;
                let eb = u32::from_le_bytes(expected[off..off + 4].try_into().unwrap());
                let ab = u32::from_le_bytes(actual[off..off + 4].try_into().unwrap());
                let ulp = float_ulp_distance(eb, ab);
                max_seen = max_seen.max(ulp);
                if ulp > max_ulp {
                    mismatched += 1;
                    if first.len() < MAX_REPORTED {
                        first.push(Mismatch {
                            byte_offset: off,
                            expected: eb,
                            actual: ab,
                            ulp_delta: ulp,
                        });
                    }
                }
            }
            let tail = dwords * 4;
            for off in tail..expected.len() {
                if expected[off] != actual[off] {
                    mismatched += 1;
                    max_seen = u32::MAX;
                    if first.len() < MAX_REPORTED {
                        first.push(Mismatch {
                            byte_offset: off,
                            expected: u32::from(expected[off]),
                            actual: u32::from(actual[off]),
                            ulp_delta: u32::MAX,
                        });
                    }
                }
            }
            CompareReport {
                matched: mismatched == 0,
                total_elements: dwords + (expected.len() - tail),
                mismatched_elements: mismatched,
                max_ulp_seen: max_seen,
                first_mismatches: first,
            }
        }
    }
}

/// Compare two `Texture2d` readback payloads row-by-row over only the active
/// texel bytes of each row, ignoring undefined `row_pitch` padding.
#[cfg(all(test, windows))]
fn compare_texture2d_bytes(
    expected: &[u8],
    actual: &[u8],
    width: u32,
    height: u32,
    format: u32,
    row_pitch: u32,
    mode: CompareMode,
) -> CompareReport {
    let Some((elem_bytes, block)) = crate::resource::element(format) else {
        return compare_bytes(expected, actual, mode);
    };
    let blocks_x = u64::from(width).div_ceil(block);
    let blocks_y = u64::from(height).div_ceil(block) as usize;
    let active_row = (blocks_x * elem_bytes) as usize;
    let pitch = row_pitch as usize;
    if pitch < active_row || expected.len() != actual.len() {
        return compare_bytes(expected, actual, mode);
    }
    let mut exp_packed = Vec::with_capacity(active_row * blocks_y);
    let mut act_packed = Vec::with_capacity(active_row * blocks_y);
    for row in 0..blocks_y {
        let start = row * pitch;
        let end = start + active_row;
        if end > expected.len() {
            break;
        }
        exp_packed.extend_from_slice(&expected[start..end]);
        act_packed.extend_from_slice(&actual[start..end]);
    }
    compare_bytes(&exp_packed, &act_packed, mode)
}

/// Ordered IEEE 754 `f32` ULP distance: `-0.0` and `+0.0` are 0 ULPs apart,
/// two NaNs are 0 ULPs apart, and NaN vs non-NaN is `u32::MAX`.
#[cfg(test)]
fn float_ulp_distance(a_bits: u32, b_bits: u32) -> u32 {
    if a_bits == b_bits {
        return 0;
    }
    let af = f32::from_bits(a_bits);
    let bf = f32::from_bits(b_bits);
    if af.is_nan() && bf.is_nan() {
        return 0;
    }
    if af.is_nan() || bf.is_nan() {
        return u32::MAX;
    }
    if af == 0.0 && bf == 0.0 {
        return 0;
    }
    let order = |bits: u32| -> i64 {
        if bits & 0x8000_0000 != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            bits as i64
        }
    };
    let diff = (order(a_bits) - order(b_bits)).unsigned_abs();
    diff.min(u64::from(u32::MAX)) as u32
}

// ---------------------------------------------------------------------------
// Binary serialization + zlib compression
// ---------------------------------------------------------------------------

#[cfg(any(test, all(windows, feature = "diagnostics")))]
struct Writer(Vec<u8>);

#[cfg(any(test, all(windows, feature = "diagnostics")))]
impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn bytes(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.0.extend_from_slice(data);
    }
    fn u32s(&mut self, data: &[u32]) {
        self.u32(data.len() as u32);
        for &v in data {
            self.u32(v);
        }
    }
}

#[cfg(test)]
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[cfg(test)]
impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "fixture read overflow".to_owned())?;
        if end > self.data.len() {
            return Err(format!(
                "truncated fixture: needed {n} bytes at {}, only {} left",
                self.pos,
                self.data.len() - self.pos
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn u32s(&mut self) -> Result<Vec<u32>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(
            n.checked_mul(4)
                .ok_or_else(|| "u32 slice length overflow".to_owned())?,
        )?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

#[cfg(any(test, all(windows, feature = "diagnostics")))]
impl ReplayFixture {
    /// Serializes and compresses the fixture into `.vreplay` bytes.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer(Vec::with_capacity(4096));
        w.bytes(self.shader_hash.as_bytes());
        w.bytes(&self.console_container);
        w.bytes(&self.recorded_dxil);
        for g in self.groups {
            w.u32(g);
        }
        w.u32s(&self.user_data);
        w.u32(self.root_cbvs.len() as u32);
        for b in &self.root_cbvs {
            w.u8(b.slot);
            w.u32(b.bias);
            w.bytes(&b.bytes);
        }
        w.u32(self.root_srvs.len() as u32);
        for b in &self.root_srvs {
            w.u8(b.slot);
            w.u32(b.bias);
            w.bytes(&b.bytes);
        }
        w.u32(self.root_uavs.len() as u32);
        for u in &self.root_uavs {
            w.u8(u.slot);
            w.u32(u.bias);
            w.bytes(&u.before);
            w.bytes(&u.after);
        }
        w.u32(self.table_views.len() as u32);
        for tv in &self.table_views {
            w.u32(tv.heap_index);
            match &tv.kind {
                TableViewKind::Cbv { bytes } => {
                    w.u8(0);
                    w.bytes(bytes);
                }
                TableViewKind::BufferSrv {
                    format,
                    first_element,
                    num_elements,
                    stride,
                    raw,
                    bytes,
                } => {
                    w.u8(1);
                    w.u32(*format);
                    w.u32(*first_element);
                    w.u32(*num_elements);
                    w.u32(*stride);
                    w.u8(u8::from(*raw));
                    w.bytes(bytes);
                }
                TableViewKind::BufferUav {
                    format,
                    first_element,
                    num_elements,
                    stride,
                    raw,
                    before,
                    after,
                } => {
                    w.u8(2);
                    w.u32(*format);
                    w.u32(*first_element);
                    w.u32(*num_elements);
                    w.u32(*stride);
                    w.u8(u8::from(*raw));
                    w.bytes(before);
                    w.bytes(after);
                }
                TableViewKind::Texture2dSrv {
                    width,
                    height,
                    format,
                    row_pitch,
                    bytes,
                    extra_mips,
                } => {
                    w.u8(3);
                    w.u32(*width);
                    w.u32(*height);
                    w.u32(*format);
                    w.u32(*row_pitch);
                    w.bytes(bytes);
                    w.u32(extra_mips.len() as u32);
                    for (pitch, mip_bytes) in extra_mips {
                        w.u32(*pitch);
                        w.bytes(mip_bytes);
                    }
                }
                TableViewKind::Texture2dUav {
                    width,
                    height,
                    format,
                    row_pitch,
                    before,
                    after,
                } => {
                    w.u8(4);
                    w.u32(*width);
                    w.u32(*height);
                    w.u32(*format);
                    w.u32(*row_pitch);
                    w.bytes(before);
                    w.bytes(after);
                }
            }
        }
        w.u32(self.samplers.len() as u32);
        for s in &self.samplers {
            w.u32(s.heap_index);
            w.i32(s.filter);
            for a in s.address {
                w.i32(a);
            }
            w.f32(s.mip_lod_bias);
            w.u32(s.max_anisotropy);
            w.i32(s.comparison);
            for c in s.border {
                w.f32(c);
            }
            w.f32(s.min_lod);
            w.f32(s.max_lod);
        }
        match self.compare_mode {
            CompareMode::Exact => w.u8(0),
            CompareMode::FloatUlp { max_ulp } => {
                w.u8(1);
                w.u32(max_ulp);
            }
        }

        let payload = w.0;
        let raw_len = u32::try_from(payload.len())
            .map_err(|_| "replay fixture exceeds 4 GiB".to_owned())?;
        let mut out = Vec::with_capacity(13 + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        #[cfg(windows)]
        {
            let mut compressed = vec![0u8; zlib_rs::compress_bound(payload.len())];
            let (deflated, rc) = zlib_rs::compress_slice(
                &mut compressed,
                &payload,
                zlib_rs::DeflateConfig::new(3),
            );
            if rc == zlib_rs::ReturnCode::Ok && deflated.len() < payload.len() {
                out.push(1);
                out.extend_from_slice(deflated);
                return Ok(out);
            }
        }
        out.push(0);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodes a `.vreplay` byte slice.
    #[cfg(test)]
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 13 {
            return Err("replay fixture too short for header".to_owned());
        }
        if &bytes[..4] != MAGIC {
            return Err("invalid replay fixture magic".to_owned());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(format!("unsupported replay fixture version {version}"));
        }
        let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if raw_len > MAX_DECODED_BYTES {
            return Err(format!("replay fixture payload too large ({raw_len} bytes)"));
        }
        let compression = bytes[12];
        let body = &bytes[13..];
        let owned: Vec<u8>;
        let payload: &[u8] = match compression {
            0 => {
                if body.len() != raw_len {
                    return Err(format!(
                        "raw replay fixture length mismatch: header {raw_len}, body {}",
                        body.len()
                    ));
                }
                body
            }
            #[cfg(windows)]
            1 => {
                let mut inflated = vec![0u8; raw_len];
                let (out, rc) = zlib_rs::decompress_slice(
                    &mut inflated,
                    body,
                    zlib_rs::InflateConfig::default(),
                );
                if rc != zlib_rs::ReturnCode::Ok || out.len() != raw_len {
                    return Err(format!(
                        "zlib decompression failed: {rc:?}, got {} of {raw_len} bytes",
                        out.len()
                    ));
                }
                owned = inflated;
                &owned
            }
            other => {
                return Err(format!(
                    "unsupported replay fixture compression mode {other}"
                ));
            }
        };

        let mut r = Reader::new(payload);
        let hash_bytes = r.bytes()?;
        let shader_hash =
            String::from_utf8(hash_bytes).map_err(|_| "non-UTF-8 shader hash".to_owned())?;
        let console_container = r.bytes()?;
        let recorded_dxil = r.bytes()?;
        let groups = [r.u32()?, r.u32()?, r.u32()?];
        let user_data = r.u32s()?;
        let cbv_n = r.u32()? as usize;
        let mut root_cbvs = Vec::with_capacity(cbv_n);
        for _ in 0..cbv_n {
            root_cbvs.push(RootBufferBinding {
                slot: r.u8()?,
                bias: r.u32()?,
                bytes: r.bytes()?,
            });
        }
        let srv_n = r.u32()? as usize;
        let mut root_srvs = Vec::with_capacity(srv_n);
        for _ in 0..srv_n {
            root_srvs.push(RootBufferBinding {
                slot: r.u8()?,
                bias: r.u32()?,
                bytes: r.bytes()?,
            });
        }
        let uav_n = r.u32()? as usize;
        let mut root_uavs = Vec::with_capacity(uav_n);
        for _ in 0..uav_n {
            root_uavs.push(RootUavBinding {
                slot: r.u8()?,
                bias: r.u32()?,
                before: r.bytes()?,
                after: r.bytes()?,
            });
        }
        let tv_n = r.u32()? as usize;
        let mut table_views = Vec::with_capacity(tv_n);
        for _ in 0..tv_n {
            let heap_index = r.u32()?;
            let kind = match r.u8()? {
                0 => TableViewKind::Cbv { bytes: r.bytes()? },
                1 => TableViewKind::BufferSrv {
                    format: r.u32()?,
                    first_element: r.u32()?,
                    num_elements: r.u32()?,
                    stride: r.u32()?,
                    raw: r.u8()? != 0,
                    bytes: r.bytes()?,
                },
                2 => TableViewKind::BufferUav {
                    format: r.u32()?,
                    first_element: r.u32()?,
                    num_elements: r.u32()?,
                    stride: r.u32()?,
                    raw: r.u8()? != 0,
                    before: r.bytes()?,
                    after: r.bytes()?,
                },
                3 => {
                    let width = r.u32()?;
                    let height = r.u32()?;
                    let format = r.u32()?;
                    let row_pitch = r.u32()?;
                    let bytes = r.bytes()?;
                    let extra_n = r.u32()? as usize;
                    let mut extra_mips = Vec::with_capacity(extra_n);
                    for _ in 0..extra_n {
                        extra_mips.push((r.u32()?, r.bytes()?));
                    }
                    TableViewKind::Texture2dSrv {
                        width,
                        height,
                        format,
                        row_pitch,
                        bytes,
                        extra_mips,
                    }
                }
                4 => TableViewKind::Texture2dUav {
                    width: r.u32()?,
                    height: r.u32()?,
                    format: r.u32()?,
                    row_pitch: r.u32()?,
                    before: r.bytes()?,
                    after: r.bytes()?,
                },
                tag => return Err(format!("unknown table view tag {tag}")),
            };
            table_views.push(TableViewBinding { heap_index, kind });
        }
        let samp_n = r.u32()? as usize;
        let mut samplers = Vec::with_capacity(samp_n);
        for _ in 0..samp_n {
            samplers.push(SamplerBinding {
                heap_index: r.u32()?,
                filter: r.i32()?,
                address: [r.i32()?, r.i32()?, r.i32()?],
                mip_lod_bias: r.f32()?,
                max_anisotropy: r.u32()?,
                comparison: r.i32()?,
                border: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
                min_lod: r.f32()?,
                max_lod: r.f32()?,
            });
        }
        let compare_mode = match r.u8()? {
            0 => CompareMode::Exact,
            1 => CompareMode::FloatUlp { max_ulp: r.u32()? },
            tag => return Err(format!("unknown compare mode tag {tag}")),
        };
        if r.pos != payload.len() {
            return Err(format!(
                "trailing bytes in replay fixture: {} unread",
                payload.len() - r.pos
            ));
        }
        Ok(Self {
            shader_hash,
            console_container,
            recorded_dxil,
            groups,
            user_data,
            root_cbvs,
            root_srvs,
            root_uavs,
            table_views,
            samplers,
            compare_mode,
        })
    }

    /// Writes the fixture atomically (`.tmp` then rename) to `path`.
    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        let encoded = self.encode()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let tmp = path.with_extension("vreplay.tmp");
        {
            let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create tmp: {e}"))?;
            f.write_all(&encoded).map_err(|e| format!("write tmp: {e}"))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| format!("rename fixture: {e}"))
    }

    /// Loads and decodes a fixture from `path`.
    #[cfg(test)]
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::decode(&bytes)
    }
}

// ---------------------------------------------------------------------------
// Standalone D3D12 compute replay runner (Windows)
// ---------------------------------------------------------------------------

#[cfg(all(test, windows))]
mod runner {
    use super::*;
    use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    /// Replayed outputs read back from the GPU after executing a fixture.
    #[derive(Debug)]
    pub(crate) struct ReplayOutput {
        pub(crate) root_uavs: Vec<(u8, Vec<u8>)>,
        pub(crate) table_uavs: Vec<(u32, Vec<u8>)>,
        pub(crate) elapsed_us: u64,
    }

    fn err(e: windows::core::Error) -> String {
        e.message().to_string()
    }

    fn transition(
        resource: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    ) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()),
            },
        }
    }

    /// Opens a standalone D3D12 SM 6.6 device on hardware or WARP.
    pub(crate) fn create_device(warp: bool) -> Result<ID3D12Device, String> {
        let warp = warp || std::env::var("VICTORY_WARP").is_ok_and(|v| v == "1");
        // SAFETY: plain D3D12/DXGI creation calls with valid out pointers.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else if let Ok(requested) = std::env::var("VICTORY_SHADER_ADAPTER") {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let requested = requested.to_lowercase();
                let mut index = 0;
                loop {
                    let adapter = factory
                        .EnumAdapters1(index)
                        .map_err(|e| format!("adapter {requested:?} not found: {e}"))?;
                    let desc = adapter.GetDesc1().map_err(err)?;
                    let end = desc
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    if desc.Flags & 2 == 0 && name.to_lowercase().contains(&requested) {
                        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                            .map_err(err)?;
                        break;
                    }
                    index += 1;
                }
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device {
                    let factory: IDXGIFactory4 =
                        CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                    if let Ok(adapter) =
                        factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                        && let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags & 2 != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                    {
                        return Err("the default device is the software adapter".to_owned());
                    }
                }
            }
            let device = device.ok_or_else(|| "no D3D12 device".to_owned())?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!(
                    "device supports SM {:#x}, need SM 6.6",
                    sm.HighestShaderModel.0
                ));
            }
            if warp {
                // WARP reports WaveLaneCountMax=128 but rejects SM 6.6 WaveSize(64)
                // in CreateComputePipelineState; lowering to 32-lane waves matches
                // NVIDIA hardware and runs cleanly on WARP.
                victory_shader::emit::set_host_max_wave(32);
            } else {
                let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
                if device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS1,
                        (&raw mut o1).cast(),
                        size_of_val(&o1) as u32,
                    )
                    .is_ok()
                    && o1.WaveLaneCountMax > 0
                {
                    victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
                }
            }
            Ok(device)
        }
    }

    fn resolve_shader(fixture: &ReplayFixture) -> Result<(Vec<u8>, HostShader), String> {
        if !fixture.console_container.is_empty() {
            let host = victory_shader::emit::translate(&fixture.console_container)
                .map_err(|e| format!("translate failed: {e}"))?;
            let dxil = host.dxil.clone();
            return Ok((dxil, host));
        }
        if fixture.recorded_dxil.is_empty() {
            return Err("fixture has neither console_container nor recorded_dxil".to_owned());
        }
        let host = HostShader {
            stage: victory_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: fixture.root_cbvs.iter().map(|b| b.slot).collect(),
            root_srvs: fixture.root_srvs.iter().map(|b| b.slot).collect(),
            root_uavs: fixture.root_uavs.iter().map(|b| b.slot).collect(),
            root_indexed_views: Vec::new(),
        };
        Ok((fixture.recorded_dxil.clone(), host))
    }

    /// Re-translates and runs `fixture` on a standalone D3D12 device, returning
    /// every recorded UAV's post-dispatch bytes.
    pub(crate) fn run_fixture(fixture: &ReplayFixture, warp: bool) -> Result<ReplayOutput, String> {
        let dev = create_device(warp)?;
        let (dxil, host_shader) = resolve_shader(fixture)?;
        let bounded = crate::pipeline::host::bounded_root_srvs();

        // Build root signature matching `HostPipeline::new` for compute.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut user_param: Option<(u32, u32)> = None;
        let user_dwords = host_shader
            .user_data_dwords()
            .max(fixture.user_data.len() as u32);
        if user_dwords > 0 {
            user_param = Some((params.len() as u32, user_dwords));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: user_dwords,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        let mut root_cbv_params = Vec::new();
        let mut root_srv_params = Vec::new();
        let mut root_uav_params = Vec::new();
        for (slots, kind, out) in [
            (
                &host_shader.root_cbvs,
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &mut root_cbv_params,
            ),
            (
                &host_shader.root_srvs,
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &mut root_srv_params,
            ),
            (
                &host_shader.root_uavs,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &mut root_uav_params,
            ),
        ] {
            for &slot in slots {
                let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                let srv = kind == D3D12_ROOT_PARAMETER_TYPE_SRV;
                if (uav || srv) && bounded {
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    });
                } else {
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    });
                }
            }
        }
        let mut static_samplers = Vec::new();
        for (n, s) in host_shader.static_samplers.iter().enumerate() {
            static_samplers.push(D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias,
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: SAMPLER_SPACE,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }

        // SAFETY: all D3D12 pointers live across serialization, creation, and execution.
        unsafe {
            let root_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        NumStaticSamplers: static_samplers.len() as u32,
                        pStaticSamplers: static_samplers.as_ptr(),
                        Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            let mut error: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&root_desc, &mut blob, Some(&mut error))
                .map_err(|e| {
                    let msg = error.map_or_else(
                        || err(e),
                        |b| {
                            String::from_utf8_lossy(std::slice::from_raw_parts(
                                b.GetBufferPointer().cast::<u8>(),
                                b.GetBufferSize(),
                            ))
                            .into_owned()
                        },
                    );
                    format!("serialize root sig: {msg}")
                })?;
            let blob = blob.ok_or_else(|| "empty root signature blob".to_owned())?;
            let root_bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = dev.CreateRootSignature(0, root_bytes).map_err(err)?;
            drop(ranges);

            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = dev
                .CreateComputePipelineState(&pso_desc)
                .map_err(|e| format!("CreateComputePipelineState: {}", err(e)))?;

            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(err)?;
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(err)?;
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso)
                .map_err(err)?;

            let make = |heap: D3D12_HEAP_TYPE,
                        desc: &D3D12_RESOURCE_DESC,
                        state: D3D12_RESOURCE_STATES|
             -> Result<ID3D12Resource, String> {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    state,
                    None,
                    &mut r,
                )
                .map_err(err)?;
                r.ok_or_else(|| "no resource created".to_owned())
            };
            let buf_desc = |size: u64, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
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
            };
            let upload_bytes = |data: &[u8]| -> Result<ID3D12Resource, String> {
                let size = data.len().max(4).next_multiple_of(256) as u64;
                let b = make(
                    D3D12_HEAP_TYPE_UPLOAD,
                    &buf_desc(size, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                )?;
                let mut p = std::ptr::null_mut();
                b.Map(0, None, Some(&mut p)).map_err(err)?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, size as usize);
                if !data.is_empty() {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), p.cast::<u8>(), data.len());
                }
                b.Unmap(0, None);
                Ok(b)
            };

            let max_view_index = fixture
                .table_views
                .iter()
                .map(|v| v.heap_index)
                .max()
                .map_or(0, |m| m + 1);
            let extra_root_slots = (root_srv_params.len() + root_uav_params.len()) as u32;
            let view_heap_len = (max_view_index + extra_root_slots).max(1);
            let sampler_heap_len = fixture
                .samplers
                .iter()
                .map(|s| s.heap_index)
                .max()
                .map_or(1, |m| m + 1);

            let view_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: view_heap_len,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .map_err(err)?;
            let sampler_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: sampler_heap_len,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .map_err(err)?;
            let view_step = dev
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let sampler_step = dev
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                as usize;

            let view_cpu = |index: u32| {
                let mut h = view_heap.GetCPUDescriptorHandleForHeapStart();
                h.ptr += index as usize * view_step;
                h
            };
            let view_gpu = |index: u32| {
                let mut h = view_heap.GetGPUDescriptorHandleForHeapStart();
                h.ptr += (index as usize * view_step) as u64;
                h
            };

            enum ReadbackTarget {
                Buffer {
                    res: ID3D12Resource,
                    rb: ID3D12Resource,
                    bytes: usize,
                },
                Texture2d {
                    res: ID3D12Resource,
                    rb: ID3D12Resource,
                    width: u32,
                    height: u32,
                    format: DXGI_FORMAT,
                    row_pitch: u32,
                    total_bytes: usize,
                },
            }

            let mut keep: Vec<ID3D12Resource> = Vec::new();
            let mut root_uav_rbs: Vec<(u8, ReadbackTarget)> = Vec::new();
            let mut table_uav_rbs: Vec<(u32, ReadbackTarget)> = Vec::new();

            // Helper to allocate a default UAV buffer initialized from `before`.
            let make_uav_buf = |before: &[u8],
                                keep: &mut Vec<ID3D12Resource>|
             -> Result<(ID3D12Resource, ID3D12Resource), String> {
                let len = before.len().max(4) as u64;
                let dst = make(
                    D3D12_HEAP_TYPE_DEFAULT,
                    &buf_desc(len, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_COMMON,
                )?;
                let src = upload_bytes(before)?;
                list.CopyBufferRegion(&dst, 0, &src, 0, len);
                list.ResourceBarrier(&[transition(
                    &dst,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                keep.push(src);
                let rb = make(
                    D3D12_HEAP_TYPE_READBACK,
                    &buf_desc(len, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )?;
                Ok((dst, rb))
            };

            // Populate view heap entries.
            for tv in &fixture.table_views {
                let at = view_cpu(tv.heap_index);
                match &tv.kind {
                    TableViewKind::Cbv { bytes } => {
                        let b = upload_bytes(bytes)?;
                        let size = bytes.len().max(4).next_multiple_of(256) as u32;
                        dev.CreateConstantBufferView(
                            Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                                BufferLocation: b.GetGPUVirtualAddress(),
                                SizeInBytes: size,
                            }),
                            at,
                        );
                        keep.push(b);
                    }
                    TableViewKind::BufferSrv {
                        format,
                        first_element,
                        num_elements,
                        stride,
                        raw,
                        bytes,
                    } => {
                        let b = upload_bytes(bytes)?;
                        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: if *raw {
                                DXGI_FORMAT_R32_TYPELESS
                            } else {
                                DXGI_FORMAT(*format as i32)
                            },
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV {
                                    FirstElement: u64::from(*first_element),
                                    NumElements: *num_elements,
                                    StructureByteStride: if *raw { 0 } else { *stride },
                                    Flags: if *raw {
                                        D3D12_BUFFER_SRV_FLAG_RAW
                                    } else {
                                        D3D12_BUFFER_SRV_FLAG_NONE
                                    },
                                },
                            },
                        };
                        dev.CreateShaderResourceView(&b, Some(&desc), at);
                        keep.push(b);
                    }
                    TableViewKind::BufferUav {
                        format,
                        first_element,
                        num_elements,
                        stride,
                        raw,
                        before,
                        ..
                    } => {
                        let (b, rb) = make_uav_buf(before, &mut keep)?;
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: if *raw {
                                DXGI_FORMAT_R32_TYPELESS
                            } else {
                                DXGI_FORMAT(*format as i32)
                            },
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    FirstElement: u64::from(*first_element),
                                    NumElements: *num_elements,
                                    StructureByteStride: if *raw { 0 } else { *stride },
                                    CounterOffsetInBytes: 0,
                                    Flags: if *raw {
                                        D3D12_BUFFER_UAV_FLAG_RAW
                                    } else {
                                        D3D12_BUFFER_UAV_FLAG_NONE
                                    },
                                },
                            },
                        };
                        dev.CreateUnorderedAccessView(&b, None, Some(&desc), at);
                        table_uav_rbs.push((
                            tv.heap_index,
                            ReadbackTarget::Buffer {
                                res: b,
                                rb,
                                bytes: before.len(),
                            },
                        ));
                    }
                    TableViewKind::Texture2dSrv {
                        width,
                        height,
                        format,
                        row_pitch,
                        bytes,
                        extra_mips,
                    } => {
                        let fmt = DXGI_FORMAT(*format as i32);
                        let mip_levels = 1 + extra_mips.len() as u32;
                        let tex_desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(*width),
                            Height: *height,
                            DepthOrArraySize: 1,
                            MipLevels: mip_levels as u16,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Flags: D3D12_RESOURCE_FLAG_NONE,
                            ..Default::default()
                        };
                        let tex = make(
                            D3D12_HEAP_TYPE_DEFAULT,
                            &tex_desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )?;
                        let copy_mip = |sub: u32,
                                        mw: u32,
                                        mh: u32,
                                        pitch: u32,
                                        data: &[u8],
                                        keep: &mut Vec<ID3D12Resource>|
                         -> Result<(), String> {
                            let up = upload_bytes(data)?;
                            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(&tex),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: sub,
                                },
                            };
                            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(&up),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                        Offset: 0,
                                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                            Format: fmt,
                                            Width: mw,
                                            Height: mh,
                                            Depth: 1,
                                            RowPitch: pitch,
                                        },
                                    },
                                },
                            };
                            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                            keep.push(up);
                            Ok(())
                        };
                        copy_mip(0, *width, *height, *row_pitch, bytes, &mut keep)?;
                        for (i, (mpitch, mbytes)) in extra_mips.iter().enumerate() {
                            let sub = (i + 1) as u32;
                            let mw = (*width >> sub).max(1);
                            let mh = (*height >> sub).max(1);
                            copy_mip(sub, mw, mh, *mpitch, mbytes, &mut keep)?;
                        }
                        list.ResourceBarrier(&[transition(
                            &tex,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        )]);
                        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: fmt,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: mip_levels,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        };
                        dev.CreateShaderResourceView(&tex, Some(&srv_desc), at);
                        keep.push(tex);
                    }
                    TableViewKind::Texture2dUav {
                        width,
                        height,
                        format,
                        row_pitch,
                        before,
                        ..
                    } => {
                        let fmt = DXGI_FORMAT(*format as i32);
                        let tex_desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(*width),
                            Height: *height,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        };
                        let tex = make(
                            D3D12_HEAP_TYPE_DEFAULT,
                            &tex_desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )?;
                        let up = upload_bytes(before)?;
                        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&tex),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: 0,
                            },
                        };
                        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&up),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: 0,
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                        Format: fmt,
                                        Width: *width,
                                        Height: *height,
                                        Depth: 1,
                                        RowPitch: *row_pitch,
                                    },
                                },
                            },
                        };
                        list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                        list.ResourceBarrier(&[transition(
                            &tex,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: fmt,
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_UAV {
                                    MipSlice: 0,
                                    PlaneSlice: 0,
                                },
                            },
                        };
                        dev.CreateUnorderedAccessView(&tex, None, Some(&uav_desc), at);
                        let mut rb_total = 0u64;
                        dev.GetCopyableFootprints(
                            &tex_desc,
                            0,
                            1,
                            0,
                            None,
                            None,
                            None,
                            Some(&mut rb_total),
                        );
                        let total_bytes = (rb_total as usize).max(before.len());
                        let rb = make(
                            D3D12_HEAP_TYPE_READBACK,
                            &buf_desc(total_bytes as u64, D3D12_RESOURCE_FLAG_NONE),
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )?;
                        keep.push(up);
                        table_uav_rbs.push((
                            tv.heap_index,
                            ReadbackTarget::Texture2d {
                                res: tex,
                                rb,
                                width: *width,
                                height: *height,
                                format: fmt,
                                row_pitch: *row_pitch,
                                total_bytes: before.len(),
                            },
                        ));
                    }
                }
            }

            // Populate sampler heap entries.
            for s in &fixture.samplers {
                let mut at = sampler_heap.GetCPUDescriptorHandleForHeapStart();
                at.ptr += s.heap_index as usize * sampler_step;
                dev.CreateSampler(
                    &D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER(s.filter),
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0]),
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1]),
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2]),
                        MipLODBias: s.mip_lod_bias,
                        MaxAnisotropy: s.max_anisotropy,
                        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison),
                        BorderColor: s.border,
                        MinLOD: s.min_lod,
                        MaxLOD: s.max_lod,
                    },
                    at,
                );
            }

            list.SetDescriptorHeaps(&[Some(view_heap.clone()), Some(sampler_heap.clone())]);
            list.SetComputeRootSignature(&root);

            if let Some((param, dwords)) = user_param {
                let mut vals = fixture.user_data.clone();
                vals.resize(dwords as usize, 0);
                list.SetComputeRoot32BitConstants(param, dwords, vals.as_ptr().cast(), 0);
            }

            for &(slot, param) in &root_cbv_params {
                let data = fixture
                    .root_cbvs
                    .iter()
                    .find(|b| b.slot == slot)
                    .map_or(&[][..], |b| &b.bytes);
                let b = upload_bytes(data)?;
                list.SetComputeRootConstantBufferView(param, b.GetGPUVirtualAddress());
                keep.push(b);
            }

            let mut next_dynamic = max_view_index;
            for &(slot, param) in &root_srv_params {
                let binding = fixture.root_srvs.iter().find(|b| b.slot == slot);
                let data = binding.map_or(&[][..], |b| &b.bytes);
                let b = upload_bytes(data)?;
                if bounded {
                    let idx = next_dynamic;
                    next_dynamic += 1;
                    let dwords = (data.len().max(4) / 4) as u32;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: 0,
                                NumElements: dwords,
                                StructureByteStride: 0,
                                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            },
                        },
                    };
                    dev.CreateShaderResourceView(&b, Some(&desc), view_cpu(idx));
                    list.SetComputeRootDescriptorTable(param, view_gpu(idx));
                } else {
                    list.SetComputeRootShaderResourceView(param, b.GetGPUVirtualAddress());
                }
                keep.push(b);
            }

            for &(slot, param) in &root_uav_params {
                let binding = fixture.root_uavs.iter().find(|b| b.slot == slot);
                let before = binding.map_or(&[][..], |b| &b.before);
                let (b, rb) = make_uav_buf(before, &mut keep)?;
                if bounded {
                    let idx = next_dynamic;
                    next_dynamic += 1;
                    let dwords = (before.len().max(4) / 4) as u32;
                    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                FirstElement: 0,
                                NumElements: dwords,
                                StructureByteStride: 0,
                                CounterOffsetInBytes: 0,
                                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            },
                        },
                    };
                    dev.CreateUnorderedAccessView(&b, None, Some(&desc), view_cpu(idx));
                    list.SetComputeRootDescriptorTable(param, view_gpu(idx));
                } else {
                    list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                }
                root_uav_rbs.push((
                    slot,
                    ReadbackTarget::Buffer {
                        res: b,
                        rb,
                        bytes: before.len(),
                    },
                ));
            }

            let [gx, gy, gz] = fixture.groups;
            list.Dispatch(gx, gy, gz);
            list.ResourceBarrier(&[uav_barrier()]);

            let copy_target = |t: &ReadbackTarget| match t {
                ReadbackTarget::Buffer { res, rb, bytes } => {
                    list.ResourceBarrier(&[transition(
                        res,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    if *bytes > 0 {
                        list.CopyBufferRegion(rb, 0, res, 0, *bytes as u64);
                    }
                }
                ReadbackTarget::Texture2d {
                    res,
                    rb,
                    width,
                    height,
                    format,
                    row_pitch,
                    ..
                } => {
                    list.ResourceBarrier(&[transition(
                        res,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(rb),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: *format,
                                    Width: *width,
                                    Height: *height,
                                    Depth: 1,
                                    RowPitch: *row_pitch,
                                },
                            },
                        },
                    };
                    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(res),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: 0,
                        },
                    };
                    list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                }
            };
            for (_, t) in &root_uav_rbs {
                copy_target(t);
            }
            for (_, t) in &table_uav_rbs {
                copy_target(t);
            }

            let started = std::time::Instant::now();
            list.Close().map_err(err)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
            queue.Signal(&fence, 1).map_err(err)?;
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = dev.GetDeviceRemovedReason() {
                    return Err(format!("device removed during replay: {}", err(e)));
                }
                std::thread::yield_now();
            }
            let elapsed_us = started.elapsed().as_micros() as u64;

            let map_target = |t: &ReadbackTarget| -> Result<Vec<u8>, String> {
                let (rb, len) = match t {
                    ReadbackTarget::Buffer { rb, bytes, .. } => (rb, *bytes),
                    ReadbackTarget::Texture2d {
                        rb, total_bytes, ..
                    } => (rb, *total_bytes),
                };
                if len == 0 {
                    return Ok(Vec::new());
                }
                let mut p = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).map_err(err)?;
                let out = std::slice::from_raw_parts(p.cast::<u8>(), len).to_vec();
                rb.Unmap(0, None);
                Ok(out)
            };

            let mut root_uavs = Vec::with_capacity(root_uav_rbs.len());
            for (slot, t) in &root_uav_rbs {
                root_uavs.push((*slot, map_target(t)?));
            }
            let mut table_uavs = Vec::with_capacity(table_uav_rbs.len());
            for (idx, t) in &table_uav_rbs {
                table_uavs.push((*idx, map_target(t)?));
            }
            drop(keep);
            Ok(ReplayOutput {
                root_uavs,
                table_uavs,
                elapsed_us,
            })
        }
    }
}

#[cfg(all(test, windows))]
pub(crate) use runner::run_fixture;

// ---------------------------------------------------------------------------
// Diagnostics-only live dispatch recorder (opt-in: VICTORY_REPLAY_RECORD=<dir>)
// ---------------------------------------------------------------------------

#[cfg(all(windows, feature = "diagnostics"))]
mod record {
    use std::collections::HashSet;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    use victory_shader::{ResourceType, RootType};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::*;
    use crate::descriptor::View;
    use crate::draw::State;
    use crate::host::HostList;
    use crate::object::This;
    use crate::pipeline::host::HostPipeline;

    struct Config {
        dir: PathBuf,
        hashes: Vec<String>,
        max_count: usize,
        max_bytes: usize,
        min_frame: u64,
    }

    fn config() -> Option<&'static Config> {
        static CFG: OnceLock<Option<Config>> = OnceLock::new();
        CFG.get_or_init(|| {
            let dir = std::env::var_os("VICTORY_REPLAY_RECORD").map(PathBuf::from)?;
            let hashes: Vec<String> = std::env::var("VICTORY_REPLAY_HASHES")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            let max_count = std::env::var("VICTORY_REPLAY_COUNT")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(10);
            let max_mb = std::env::var("VICTORY_REPLAY_MAX_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(16);
            let min_frame = std::env::var("VICTORY_REPLAY_FRAME")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(1);
            Some(Config {
                dir,
                hashes,
                max_count,
                max_bytes: max_mb.saturating_mul(1 << 20),
                min_frame,
            })
        })
        .as_ref()
    }

    /// True when `VICTORY_REPLAY_RECORD` is set in a diagnostics build.
    pub(crate) fn recording_active() -> bool {
        config().is_some()
    }

    static RECORDED: Mutex<Option<(HashSet<String>, HashSet<String>)>> = Mutex::new(None);

    fn claim_hash(hash: &str) -> bool {
        let Some(cfg) = config() else {
            return false;
        };
        if crate::queue::presented() + 1 < cfg.min_frame {
            return false;
        }
        let lower = hash.to_ascii_lowercase();
        if !cfg.hashes.is_empty() && !cfg.hashes.iter().any(|h| lower.starts_with(h)) {
            return false;
        }
        let mut guard = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        let (recorded, skipped) = guard.get_or_insert_with(|| (HashSet::new(), HashSet::new()));
        if recorded.contains(&lower) || skipped.contains(&lower) {
            return false;
        }
        if cfg.hashes.is_empty() && recorded.len() >= cfg.max_count {
            return false;
        }
        recorded.insert(lower);
        true
    }

    fn mark_skipped(hash: &str) {
        let lower = hash.to_ascii_lowercase();
        let mut guard = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        let (recorded, skipped) = guard.get_or_insert_with(|| (HashSet::new(), HashSet::new()));
        recorded.remove(&lower);
        skipped.insert(lower);
    }

    fn buffer_barrier(
        list: &HostList,
        resource: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    ) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: borrowed handle consumed immediately by `ResourceBarrier`.
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        // SAFETY: an open command list and a live buffer resource.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }

    struct SendRes(ID3D12Resource);
    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for SendRes {}

    fn make_readback(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(4),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut out,
                )
                .ok()?;
        }
        out
    }

    fn copy_buffer_to_readback(
        device: &ID3D12Device,
        list: &HostList,
        src: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> Option<SendRes> {
        let rb = make_readback(device, len)?;
        list.keep(src);
        list.keep(&rb);
        // SAFETY: an open command list with live buffer resources.
        unsafe {
            list.list.CopyBufferRegion(&rb, 0, src, offset, len);
        }
        Some(SendRes(rb))
    }

    fn read_rb(rb: &SendRes, len: usize) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: called in `defer_after` once the command list has completed.
        unsafe {
            if rb.0.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
                return Vec::new();
            }
            let out = std::slice::from_raw_parts(p.cast::<u8>(), len).to_vec();
            rb.0.Unmap(0, None);
            out
        }
    }

    struct PendingRootBuf {
        slot: u8,
        bias: u32,
        len: usize,
        rb: SendRes,
    }

    struct PendingRootUav {
        slot: u8,
        bias: u32,
        len: usize,
        src: SendRes,
        offset: u64,
        before: SendRes,
        after: Option<SendRes>,
    }

    enum PendingTableView {
        Cbv {
            heap_index: u32,
            bytes: Vec<u8>,
        },
        BufferSrv {
            heap_index: u32,
            format: u32,
            first_element: u32,
            num_elements: u32,
            stride: u32,
            raw: bool,
            len: usize,
            rb: SendRes,
        },
        BufferUav {
            heap_index: u32,
            format: u32,
            first_element: u32,
            num_elements: u32,
            stride: u32,
            raw: bool,
            len: usize,
            src: SendRes,
            offset: u64,
            before: SendRes,
            after: Option<SendRes>,
        },
        Texture2dSrv {
            heap_index: u32,
            width: u32,
            height: u32,
            format: u32,
            row_pitch: u32,
            total_bytes: usize,
            rb: SendRes,
            extra_mips: Vec<(u32, usize, SendRes)>,
        },
        Texture2dUav {
            heap_index: u32,
            resource: usize,
            width: u32,
            height: u32,
            format: u32,
            row_pitch: u32,
            total_bytes: usize,
            before: SendRes,
            after: Option<SendRes>,
        },
    }

    pub(crate) struct PendingReplay {
        dir: PathBuf,
        shader_hash: String,
        console_container: Vec<u8>,
        groups: [u32; 3],
        user_data: Vec<u32>,
        root_cbvs: Vec<PendingRootBuf>,
        root_srvs: Vec<PendingRootBuf>,
        root_uavs: Vec<PendingRootUav>,
        table_views: Vec<PendingTableView>,
        samplers: Vec<SamplerBinding>,
    }

    /// Snapshots inputs and `before` UAV states immediately before a compute
    /// `Dispatch(x, y, z)`. Returns `None` immediately when recording is off.
    pub(crate) fn before_dispatch(
        state: &State,
        list: &HostList,
        pipeline: &HostPipeline,
        groups: [u32; 3],
    ) -> Option<PendingReplay> {
        const MAX_ROOT_BUF: usize = 4 << 20;
        let cfg = config()?;
        let stage = pipeline.stages.first()?;
        let t = stage.translated();
        // Shaders that read raw title-memory page tables, bindless buffer
        // heaps, or raw buffer addresses depend on the whole address space;
        // skip them for standalone compute replay.
        let uses_internal = t.host.root_srvs.iter().any(|&s| {
            s == victory_shader::emit::SLOT_MEMORY
                || s == victory_shader::emit::SLOT_STRIDES
                || s == victory_shader::emit::SLOT_VIEWS
                || s == victory_shader::emit::SLOT_WORDS
        }) || t.host.root_uavs.iter().any(|&s| {
            s == victory_shader::emit::SLOT_FAULTS || s == victory_shader::emit::SLOT_HEAP_MARKS
        }) || t.host.user_data.iter().any(|u| {
            matches!(
                u.root,
                RootType::Other(k)
                    if k == victory_shader::emit::USER_MEMORY_BASE
                        || k == victory_shader::emit::USER_VIEW_ADDRESS
                        || k == victory_shader::emit::USER_VIEW_ADDRESS + 1
            )
        });
        if uses_internal {
            return None;
        }
        let hash = stage.shader.hash.clone();
        if !claim_hash(&hash) {
            return None;
        }
        let Some(console_container) = stage.shader.container_bytes() else {
            mark_skipped(&hash);
            tracing::warn!(hash, "replay record skipped: shader container evicted");
            return None;
        };
        let host = crate::host::host()?;
        let mut budget = cfg.max_bytes;
        let take_budget = |budget: &mut usize, bytes: usize| -> Option<usize> {
            if bytes == 0 || bytes > *budget {
                return None;
            }
            *budget -= bytes;
            Some(bytes)
        };

        let mut incomplete = false;
        let mut root_cbvs = Vec::new();
        for &(slot, _) in &stage.root_cbvs {
            if let Some(addr) = state.compute_root_view(slot)
                && let Some(shadow) = crate::shadow::find(addr, 1)
            {
                let len = shadow.left(addr).min(64 * 1024) as usize;
                let Some(len) = take_budget(&mut budget, len) else {
                    incomplete = true;
                    break;
                };
                // SAFETY: live shadow buffer.
                let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                let offset = shadow.gpu(addr) - base;
                if let Some(rb) = copy_buffer_to_readback(
                    &host.device,
                    list,
                    &shadow.buffer,
                    offset,
                    len as u64,
                ) {
                    root_cbvs.push(PendingRootBuf {
                        slot,
                        bias: 0,
                        len,
                        rb,
                    });
                } else {
                    incomplete = true;
                    break;
                }
            }
        }
        if incomplete {
            mark_skipped(&hash);
            return None;
        }

        let mut root_srvs = Vec::new();
        for &(slot, _) in &stage.root_srvs {
            if let Some(addr) = state.compute_root_view(slot)
                && let Some(shadow) = crate::shadow::find(addr, 1)
            {
                // SAFETY: live shadow buffer.
                let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                let offset = shadow.gpu(addr) - base;
                let biased = t.host.user_data.iter().any(|u| {
                    u.slot == slot
                        && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                });
                let bias = if biased { (offset & 15) as u32 } else { 0 };
                let start = offset - u64::from(bias);
                let len = (shadow.left(addr) + u64::from(bias))
                    .min(MAX_ROOT_BUF as u64) as usize;
                let Some(len) = take_budget(&mut budget, len) else {
                    incomplete = true;
                    break;
                };
                if let Some(rb) =
                    copy_buffer_to_readback(&host.device, list, &shadow.buffer, start, len as u64)
                {
                    root_srvs.push(PendingRootBuf {
                        slot,
                        bias,
                        len,
                        rb,
                    });
                } else {
                    incomplete = true;
                    break;
                }
            }
        }
        if incomplete {
            mark_skipped(&hash);
            return None;
        }

        let mut root_uavs = Vec::new();
        for &(slot, _) in &stage.root_uavs {
            if let Some(addr) = state.compute_root_view(slot)
                && let Some(shadow) = crate::shadow::find(addr, 1)
            {
                // SAFETY: live shadow buffer.
                let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                let offset = shadow.gpu(addr) - base;
                let bias = (offset & 15) as u32;
                let start = offset - u64::from(bias);
                let len = (shadow.left(addr) + u64::from(bias))
                    .min(MAX_ROOT_BUF as u64) as usize;
                let Some(len) = take_budget(&mut budget, len.saturating_mul(2)).map(|_| len) else {
                    incomplete = true;
                    break;
                };
                if let Some(before) = copy_buffer_to_readback(
                    &host.device,
                    list,
                    &shadow.buffer,
                    start,
                    len as u64,
                ) {
                    root_uavs.push(PendingRootUav {
                        slot,
                        bias,
                        len,
                        src: SendRes(shadow.buffer.clone()),
                        offset: start,
                        before,
                        after: None,
                    });
                } else {
                    incomplete = true;
                    break;
                }
            }
        }
        if incomplete {
            mark_skipped(&hash);
            return None;
        }

        // Compact descriptor-table heap indices so replay uses a tiny heap
        // (never overflowing NVIDIA's 1,000,000-descriptor limit). Each
        // `RootType::Table` root slot gets a contiguous compact base in either
        // the view heap (32-byte slots) or sampler heap (16-byte slots), and
        // `user_data` is rewritten to match.
        let mut table_entries: Vec<(u8, u32, Option<ResourceType>)> = t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| (u.slot, u.table_offset_dwords, Some(u.kind)))
            .collect();
        for idx in &t.host.root_indexed_views {
            let constant = state.compute_constant(idx.constant_slot, idx.constant_dword);
            let byte_off = idx.byte_offset.wrapping_add(constant << idx.shift);
            table_entries.push((idx.table_slot, byte_off / 4, None));
        }

        let mut table_max_view_slot: std::collections::BTreeMap<u8, u32> =
            std::collections::BTreeMap::new();
        let mut table_max_sampler_slot: std::collections::BTreeMap<u8, u32> =
            std::collections::BTreeMap::new();
        for &(slot, off_dwords, _) in &table_entries {
            let Some((_, is_sampler)) = state.compute_table_handle(slot, off_dwords) else {
                continue;
            };
            if is_sampler {
                let rel = off_dwords / 4;
                let e = table_max_sampler_slot.entry(slot).or_insert(0);
                *e = (*e).max(rel);
            } else {
                let rel = off_dwords / 8;
                let e = table_max_view_slot.entry(slot).or_insert(0);
                *e = (*e).max(rel);
            }
        }

        let mut view_table_base: std::collections::HashMap<u8, u32> =
            std::collections::HashMap::new();
        let mut next_view_base = 0u32;
        for (slot, max_rel) in table_max_view_slot {
            view_table_base.insert(slot, next_view_base);
            next_view_base += max_rel + 1;
        }
        let mut sampler_table_base: std::collections::HashMap<u8, u32> =
            std::collections::HashMap::new();
        let mut next_sampler_base = 0u32;
        for (slot, max_rel) in table_max_sampler_slot {
            sampler_table_base.insert(slot, next_sampler_base);
            next_sampler_base += max_rel + 1;
        }

        let mut user_data = state.compute_user_data().to_vec();
        for u in &t.host.user_data {
            if u.root == RootType::Table
                && let Some(dst) = user_data.get_mut(u.index as usize)
            {
                if let Some(&base) = view_table_base.get(&u.slot) {
                    *dst = base * 32;
                } else if let Some(&base) = sampler_table_base.get(&u.slot) {
                    *dst = base * 16;
                }
            }
        }

        let mut table_views = Vec::new();
        let mut samplers = Vec::new();
        let mut seen_view_slots = HashSet::new();
        let mut seen_sampler_slots = HashSet::new();
        for (slot, off_dwords, kind_hint) in table_entries {
            let Some((handle, is_sampler)) = state.compute_table_handle(slot, off_dwords) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(handle) else {
                continue;
            };
            if is_sampler {
                let Some(&base) = sampler_table_base.get(&slot) else {
                    continue;
                };
                let heap_index = base + off_dwords / 4;
                if !seen_sampler_slots.insert(heap_index) {
                    continue;
                }
                if let Some(desc) = crate::descriptor::host::replay_sampler_desc(&view) {
                    samplers.push(SamplerBinding {
                        heap_index,
                        filter: desc.Filter.0,
                        address: [desc.AddressU.0, desc.AddressV.0, desc.AddressW.0],
                        mip_lod_bias: desc.MipLODBias,
                        max_anisotropy: desc.MaxAnisotropy,
                        comparison: desc.ComparisonFunc.0,
                        border: desc.BorderColor,
                        min_lod: desc.MinLOD,
                        max_lod: desc.MaxLOD,
                    });
                }
                continue;
            }
            let Some(&base) = view_table_base.get(&slot) else {
                continue;
            };
            let heap_index = base + off_dwords / 8;
            if !seen_view_slots.insert(heap_index) {
                continue;
            }
            let is_uav_hint = match kind_hint {
                Some(ResourceType::Uav) => true,
                Some(ResourceType::Srv | ResourceType::Cbv | ResourceType::Sampler) => false,
                None | Some(ResourceType::Other(_)) => {
                    matches!(view, View::Unordered(..) | View::Placed(true, ..))
                }
            };
            match (&view, is_uav_hint) {
                (View::Constant(addr, size), _) => {
                    let len = crate::descriptor::constant_staging_bytes(*size) as usize;
                    if let Some(len) = take_budget(&mut budget, len) {
                        let mut bytes = vec![0u8; len];
                        crate::host::copy_mapped(bytes.as_mut_ptr(), *addr as *const u8, len, false);
                        table_views.push(PendingTableView::Cbv { heap_index, bytes });
                    } else {
                        incomplete = true;
                        break;
                    }
                }
                (_, false) if crate::descriptor::host::buffer_copy(&view).is_some() => {
                    if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(&view)
                        && let Some((format, stride, elem_bytes, raw)) =
                            crate::descriptor::host::replay_buffer_view(&view)
                        && let Some(len) = take_budget(&mut budget, len as usize)
                    {
                        let elem = (elem_bytes as usize).max(4);
                        let aligned_len = (len / elem) * elem;
                        // SAFETY: live shadow buffer.
                        let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                        let offset = shadow.gpu(addr) - base;
                        if aligned_len > 0
                            && let Some(rb) = copy_buffer_to_readback(
                                &host.device,
                                list,
                                &shadow.buffer,
                                offset,
                                aligned_len as u64,
                            )
                        {
                            table_views.push(PendingTableView::BufferSrv {
                                heap_index,
                                format,
                                first_element: 0,
                                num_elements: (aligned_len / elem) as u32,
                                stride,
                                raw,
                                len: aligned_len,
                                rb,
                            });
                        } else {
                            incomplete = true;
                            break;
                        }
                    } else {
                        incomplete = true;
                        break;
                    }
                }
                (_, true) if crate::descriptor::host::buffer_copy(&view).is_some() => {
                    if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(&view)
                        && let Some((format, stride, elem_bytes, raw)) =
                            crate::descriptor::host::replay_buffer_view(&view)
                        && let Some(len) =
                            take_budget(&mut budget, (len as usize).saturating_mul(2))
                                .map(|b| b / 2)
                    {
                        let elem = (elem_bytes as usize).max(4);
                        let aligned_len = (len / elem) * elem;
                        // SAFETY: live shadow buffer.
                        let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                        let offset = shadow.gpu(addr) - base;
                        if aligned_len > 0
                            && let Some(before) = copy_buffer_to_readback(
                                &host.device,
                                list,
                                &shadow.buffer,
                                offset,
                                aligned_len as u64,
                            )
                        {
                            table_views.push(PendingTableView::BufferUav {
                                heap_index,
                                format,
                                first_element: 0,
                                num_elements: (aligned_len / elem) as u32,
                                stride,
                                raw,
                                len: aligned_len,
                                src: SendRes(shadow.buffer.clone()),
                                offset,
                                before,
                                after: None,
                            });
                        } else {
                            incomplete = true;
                            break;
                        }
                    } else {
                        incomplete = true;
                        break;
                    }
                }
                _ => {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    let target = placed.as_ref().unwrap_or(&view);
                    let (res, is_uav) = match *target {
                        View::Shader(r, _) => (r, false),
                        View::Unordered(r, _, _) => (r, true),
                        _ => {
                            incomplete = true;
                            break;
                        }
                    };
                    let Some(copy) = crate::resource::host_copy(res as This) else {
                        incomplete = true;
                        break;
                    };
                    // SAFETY: live D3D12 texture resource.
                    let desc = unsafe { copy.texture.GetDesc() };
                    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        || desc.DepthOrArraySize != 1
                        || desc.SampleDesc.Count > 1
                    {
                        incomplete = true;
                        break;
                    }
                    // Check exact copyable footprint size BEFORE issuing GPU
                    // readback so no readback resource is dropped in flight.
                    let mip_count = if is_uav {
                        1u32
                    } else {
                        u32::from(desc.MipLevels).max(1)
                    };
                    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); mip_count as usize];
                    let mut total = 0u64;
                    // SAFETY: live texture descriptor.
                    unsafe {
                        host.device.GetCopyableFootprints(
                            &desc,
                            0,
                            mip_count,
                            0,
                            Some(fps.as_mut_ptr()),
                            None,
                            None,
                            Some(&mut total),
                        );
                    }
                    let mut mip0_total = 0u64;
                    // SAFETY: live texture descriptor.
                    unsafe {
                        host.device.GetCopyableFootprints(
                            &desc,
                            0,
                            1,
                            0,
                            None,
                            None,
                            None,
                            Some(&mut mip0_total),
                        );
                    }
                    let total_bytes = mip0_total as usize;
                    let all_mips_need = if is_uav {
                        total_bytes.saturating_mul(2)
                    } else {
                        total as usize
                    };
                    let capture_mips = if !is_uav && mip_count > 1 && take_budget(&mut budget, all_mips_need).is_some() {
                        mip_count
                    } else if take_budget(&mut budget, if is_uav { total_bytes.saturating_mul(2) } else { total_bytes }).is_some() {
                        1
                    } else {
                        incomplete = true;
                        break;
                    };
                    let view_fmt =
                        crate::descriptor::host::replay_texture_format(target, fps[0].Footprint.Format);
                    let restore_state = if is_uav {
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32
                    } else {
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32
                    };
                    crate::list::ensure_state(
                        list,
                        res as This,
                        D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
                    );
                    let rb_opt = crate::capture::read_back(&host.device, &list.list, &copy.texture);
                    let mut extra_mips = Vec::new();
                    if rb_opt.is_some() && capture_mips > 1 {
                        for sub in 1..capture_mips {
                            let mut sub_total = 0u64;
                            // SAFETY: live texture descriptor.
                            unsafe {
                                host.device.GetCopyableFootprints(
                                    &desc,
                                    sub,
                                    1,
                                    0,
                                    None,
                                    None,
                                    None,
                                    Some(&mut sub_total),
                                );
                            }
                            if let Some((mrb, mfp)) = crate::capture::read_back_of(
                                &host.device,
                                &list.list,
                                &copy.texture,
                                sub,
                            ) {
                                list.keep(&mrb);
                                extra_mips.push((
                                    mfp.Footprint.RowPitch,
                                    sub_total as usize,
                                    SendRes(mrb),
                                ));
                            } else {
                                break;
                            }
                        }
                    }
                    crate::list::ensure_state(list, res as This, restore_state);
                    let Some((rb, fp)) = rb_opt else {
                        continue;
                    };
                    list.keep(&rb);
                    let f = fp.Footprint;
                    if is_uav {
                        table_views.push(PendingTableView::Texture2dUav {
                            heap_index,
                            resource: res,
                            width: f.Width,
                            height: f.Height,
                            format: view_fmt.0 as u32,
                            row_pitch: f.RowPitch,
                            total_bytes,
                            before: SendRes(rb),
                            after: None,
                        });
                    } else {
                        table_views.push(PendingTableView::Texture2dSrv {
                            heap_index,
                            width: f.Width,
                            height: f.Height,
                            format: view_fmt.0 as u32,
                            row_pitch: f.RowPitch,
                            total_bytes,
                            rb: SendRes(rb),
                            extra_mips,
                        });
                    }
                }
            }
        }

        if incomplete
            || (root_uavs.is_empty()
                && !table_views.iter().any(|v| {
                    matches!(
                        v,
                        PendingTableView::BufferUav { .. } | PendingTableView::Texture2dUav { .. }
                    )
                }))
        {
            // Restore any already-copied buffer UAVs back to `COMMON` before skipping.
            let mut restored = HashSet::new();
            for u in &root_uavs {
                let key = windows::core::Interface::as_raw(&u.src.0) as usize;
                if restored.insert(key) {
                    buffer_barrier(
                        list,
                        &u.src.0,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    );
                }
            }
            for tv in &table_views {
                if let PendingTableView::BufferUav { src, .. } = tv {
                    let key = windows::core::Interface::as_raw(&src.0) as usize;
                    if restored.insert(key) {
                        buffer_barrier(
                            list,
                            &src.0,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                        );
                    }
                }
            }
            mark_skipped(&hash);
            tracing::info!(
                hash,
                incomplete,
                "replay record skipped: dispatch incomplete or has no recordable UAV outputs within budget"
            );
            return None;
        }

        // Transition every buffer UAV copied for `before` out of `COPY_SOURCE`
        // into `UNORDERED_ACCESS` before the dispatch runs (deduped by resource
        // pointer so aliasing views in the same shadow buffer transition once).
        let mut transitioned = HashSet::new();
        for u in &root_uavs {
            let key = windows::core::Interface::as_raw(&u.src.0) as usize;
            if transitioned.insert(key) {
                buffer_barrier(
                    list,
                    &u.src.0,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
            }
        }
        for tv in &table_views {
            if let PendingTableView::BufferUav { src, .. } = tv {
                let key = windows::core::Interface::as_raw(&src.0) as usize;
                if transitioned.insert(key) {
                    buffer_barrier(
                        list,
                        &src.0,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    );
                }
            }
        }

        Some(PendingReplay {
            dir: cfg.dir.clone(),
            shader_hash: hash,
            console_container,
            groups,
            user_data,
            root_cbvs,
            root_srvs,
            root_uavs,
            table_views,
            samplers,
        })
    }

    /// Captures post-dispatch UAV outputs and schedules `.vreplay` writing once
    /// the command list completes on the GPU.
    pub(crate) fn after_dispatch(list: &HostList, mut pending: PendingReplay) {
        let Some(host) = crate::host::host() else {
            return;
        };
        // Ensure all UAV writes from the dispatch are visible to copy commands.
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()),
            },
        };
        // SAFETY: an open command list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };

        // Transition every recorded buffer UAV from `UNORDERED_ACCESS` to
        // `COPY_SOURCE` (deduped by resource pointer) so the GPU flushes UAV
        // writes before `CopyBufferRegion`, then restore to `COMMON`.
        let mut buf_uav_resources: Vec<(usize, ID3D12Resource)> = Vec::new();
        let mut seen_buf = HashSet::new();
        for u in &pending.root_uavs {
            let key = windows::core::Interface::as_raw(&u.src.0) as usize;
            if seen_buf.insert(key) {
                buf_uav_resources.push((key, u.src.0.clone()));
            }
        }
        for tv in &pending.table_views {
            if let PendingTableView::BufferUav { src, .. } = tv {
                let key = windows::core::Interface::as_raw(&src.0) as usize;
                if seen_buf.insert(key) {
                    buf_uav_resources.push((key, src.0.clone()));
                }
            }
        }
        for (_, res) in &buf_uav_resources {
            buffer_barrier(
                list,
                res,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
        }

        for u in &mut pending.root_uavs {
            u.after = copy_buffer_to_readback(
                &host.device,
                list,
                &u.src.0,
                u.offset,
                u.len as u64,
            );
        }
        for tv in &mut pending.table_views {
            match tv {
                PendingTableView::BufferUav {
                    src,
                    offset,
                    len,
                    after,
                    ..
                } => {
                    *after = copy_buffer_to_readback(
                        &host.device,
                        list,
                        &src.0,
                        *offset,
                        *len as u64,
                    );
                }
                PendingTableView::Texture2dUav {
                    resource, after, ..
                } => {
                    if let Some(copy) = crate::resource::host_copy(*resource as This) {
                        crate::list::ensure_state(
                            list,
                            *resource as This,
                            D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
                        );
                        if let Some((rb, _)) =
                            crate::capture::read_back(&host.device, &list.list, &copy.texture)
                        {
                            list.keep(&rb);
                            *after = Some(SendRes(rb));
                        }
                        crate::list::ensure_state(
                            list,
                            *resource as This,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                        );
                    }
                }
                _ => {}
            }
        }
        for (_, res) in &buf_uav_resources {
            buffer_barrier(
                list,
                res,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
        }

        let slot = Mutex::new(Some(pending));
        list.defer_after(move || {
            let Some(pending) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                return;
            };
            let root_cbvs = pending
                .root_cbvs
                .into_iter()
                .map(|b| RootBufferBinding {
                    slot: b.slot,
                    bias: b.bias,
                    bytes: read_rb(&b.rb, b.len),
                })
                .collect();
            let root_srvs = pending
                .root_srvs
                .into_iter()
                .map(|b| RootBufferBinding {
                    slot: b.slot,
                    bias: b.bias,
                    bytes: read_rb(&b.rb, b.len),
                })
                .collect();
            let root_uavs = pending
                .root_uavs
                .into_iter()
                .filter_map(|u| {
                    let after = u.after?;
                    Some(RootUavBinding {
                        slot: u.slot,
                        bias: u.bias,
                        before: read_rb(&u.before, u.len),
                        after: read_rb(&after, u.len),
                    })
                })
                .collect();
            let table_views = pending
                .table_views
                .into_iter()
                .filter_map(|tv| match tv {
                    PendingTableView::Cbv { heap_index, bytes } => Some(TableViewBinding {
                        heap_index,
                        kind: TableViewKind::Cbv { bytes },
                    }),
                    PendingTableView::BufferSrv {
                        heap_index,
                        format,
                        first_element,
                        num_elements,
                        stride,
                        raw,
                        len,
                        rb,
                    } => Some(TableViewBinding {
                        heap_index,
                        kind: TableViewKind::BufferSrv {
                            format,
                            first_element,
                            num_elements,
                            stride,
                            raw,
                            bytes: read_rb(&rb, len),
                        },
                    }),
                    PendingTableView::BufferUav {
                        heap_index,
                        format,
                        first_element,
                        num_elements,
                        stride,
                        raw,
                        len,
                        before,
                        after,
                        ..
                    } => {
                        let after = after?;
                        Some(TableViewBinding {
                            heap_index,
                            kind: TableViewKind::BufferUav {
                                format,
                                first_element,
                                num_elements,
                                stride,
                                raw,
                                before: read_rb(&before, len),
                                after: read_rb(&after, len),
                            },
                        })
                    }
                    PendingTableView::Texture2dSrv {
                        heap_index,
                        width,
                        height,
                        format,
                        row_pitch,
                        total_bytes,
                        rb,
                        extra_mips,
                    } => Some(TableViewBinding {
                        heap_index,
                        kind: TableViewKind::Texture2dSrv {
                            width,
                            height,
                            format,
                            row_pitch,
                            bytes: read_rb(&rb, total_bytes),
                            extra_mips: extra_mips
                                .into_iter()
                                .map(|(pitch, mlen, mrb)| (pitch, read_rb(&mrb, mlen)))
                                .collect(),
                        },
                    }),
                    PendingTableView::Texture2dUav {
                        heap_index,
                        width,
                        height,
                        format,
                        row_pitch,
                        total_bytes,
                        before,
                        after,
                        ..
                    } => {
                        let after = after?;
                        Some(TableViewBinding {
                            heap_index,
                            kind: TableViewKind::Texture2dUav {
                                width,
                                height,
                                format,
                                row_pitch,
                                before: read_rb(&before, total_bytes),
                                after: read_rb(&after, total_bytes),
                            },
                        })
                    }
                })
                .collect();

            let fixture = ReplayFixture {
                shader_hash: pending.shader_hash.clone(),
                console_container: pending.console_container,
                recorded_dxil: Vec::new(),
                groups: pending.groups,
                user_data: pending.user_data,
                root_cbvs,
                root_srvs,
                root_uavs,
                table_views,
                samplers: pending.samplers,
                compare_mode: CompareMode::Exact,
            };
            let path = pending
                .dir
                .join(format!("{}.vreplay", pending.shader_hash));
            match fixture.save(&path) {
                Ok(()) => tracing::info!(
                    hash = %pending.shader_hash,
                    path = %path.display(),
                    groups = ?pending.groups,
                    "recorded compute shader replay fixture"
                ),
                Err(e) => tracing::warn!(
                    hash = %pending.shader_hash,
                    error = %e,
                    "failed to save compute shader replay fixture"
                ),
            }
        });
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) use record::{after_dispatch, before_dispatch, recording_active};

// ---------------------------------------------------------------------------
// Tests: codec, comparator, end-to-end GPU + WARP replay, and fixture runner
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_codec_round_trip_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.vreplay");
        let fixture = ReplayFixture {
            shader_hash: "f22a76fcb967ee59".to_owned(),
            console_container: vec![0x44, 0x58, 0x42, 0x43, 1, 2, 3, 4],
            recorded_dxil: vec![9, 8, 7, 6],
            groups: [4, 2, 1],
            user_data: vec![0x1122_3344, 0x5566_7788, 0, 32],
            root_cbvs: vec![RootBufferBinding {
                slot: 0,
                bias: 0,
                bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
            root_srvs: vec![RootBufferBinding {
                slot: 1,
                bias: 4,
                bytes: vec![0xaa; 64],
            }],
            root_uavs: vec![RootUavBinding {
                slot: 2,
                bias: 0,
                before: vec![0x10; 32],
                after: vec![0x20; 32],
            }],
            table_views: vec![
                TableViewBinding {
                    heap_index: 0,
                    kind: TableViewKind::Cbv {
                        bytes: vec![0x33; 16],
                    },
                },
                TableViewBinding {
                    heap_index: 3,
                    kind: TableViewKind::BufferSrv {
                        format: 41,
                        first_element: 0,
                        num_elements: 4,
                        stride: 0,
                        raw: true,
                        bytes: vec![0x44; 16],
                    },
                },
                TableViewBinding {
                    heap_index: 7,
                    kind: TableViewKind::BufferUav {
                        format: 41,
                        first_element: 0,
                        num_elements: 4,
                        stride: 0,
                        raw: true,
                        before: vec![0x55; 16],
                        after: vec![0x66; 16],
                    },
                },
                TableViewBinding {
                    heap_index: 9,
                    kind: TableViewKind::Texture2dSrv {
                        width: 2,
                        height: 2,
                        format: 2,
                        row_pitch: 256,
                        bytes: vec![0x77; 512],
                        extra_mips: vec![(256, vec![0x78; 256])],
                    },
                },
                TableViewBinding {
                    heap_index: 12,
                    kind: TableViewKind::Texture2dUav {
                        width: 2,
                        height: 2,
                        format: 42,
                        row_pitch: 256,
                        before: vec![0x88; 512],
                        after: vec![0x99; 512],
                    },
                },
            ],
            samplers: vec![SamplerBinding {
                heap_index: 1,
                filter: 0x15,
                address: [1, 2, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 4,
                comparison: 1,
                border: [0.0, 0.25, 0.5, 1.0],
                min_lod: 0.0,
                max_lod: 12.0,
            }],
            compare_mode: CompareMode::FloatUlp { max_ulp: 2 },
        };

        fixture.save(&path).unwrap();
        let loaded = ReplayFixture::load(&path).unwrap();
        assert_eq!(loaded, fixture);

        // Corrupt magic and version must fail cleanly.
        let mut bad = fixture.encode().unwrap();
        bad[0] = b'X';
        assert!(ReplayFixture::decode(&bad).is_err());

        let mut bad_ver = fixture.encode().unwrap();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(ReplayFixture::decode(&bad_ver).is_err());

        let trunc = &fixture.encode().unwrap()[..8];
        assert!(ReplayFixture::decode(trunc).is_err());
    }

    #[test]
    fn compare_exact_and_float_ulp_modes() {
        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        };
        let a = to_bytes(&[1.0, -0.0, f32::NAN, 42.0]);
        let b = to_bytes(&[
            f32::from_bits(1.0f32.to_bits() + 2),
            0.0,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(42.0f32.to_bits() - 1),
        ]);

        let exact = compare_bytes(&a, &b, CompareMode::Exact);
        assert!(!exact.matched);
        assert_eq!(exact.mismatched_elements, 4);

        let ulp2 = compare_bytes(&a, &b, CompareMode::FloatUlp { max_ulp: 2 });
        assert!(ulp2.matched, "expected match within 2 ULPs: {ulp2:?}");
        assert_eq!(ulp2.max_ulp_seen, 2);

        let ulp1 = compare_bytes(&a, &b, CompareMode::FloatUlp { max_ulp: 1 });
        assert!(!ulp1.matched);
        assert_eq!(ulp1.mismatched_elements, 1);
        assert_eq!(ulp1.first_mismatches[0].byte_offset, 0);
        assert_eq!(ulp1.first_mismatches[0].ulp_delta, 2);

        // Length mismatch fails cleanly.
        assert!(!compare_bytes(&a, &b[..8], CompareMode::Exact).matched);
    }

    // -----------------------------------------------------------------------
    // Windows GPU + WARP end-to-end replay tests
    // -----------------------------------------------------------------------

    #[cfg(windows)]
    mod gpu_tests {
        use super::*;
        use std::sync::Mutex;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT,
        };

        /// Serializes standalone D3D12 device tests (WARP can crash under
        /// concurrent device teardown).
        static GPU_LOCK: Mutex<()> = Mutex::new(());

        /// Builds a minimal valid Xbox DXBC/XDAT/XBCH/FSSM compute shader
        /// container from raw RDNA2 GFX10 instruction dwords so
        /// `victory_shader::emit::translate` translates it end-to-end.
        fn build_console_cs_container(
            code_words: &[u32],
            threads: [u32; 3],
            user_sgprs: u32,
            layout: &[(u32, u32, u32, u32, u8, u8)],
            used: &[(u8, u8, u32, u32, u32, u8, u8, u8)],
        ) -> Vec<u8> {
            // FSSM payload:
            //   +0x00 u64 graphics_slots = 6
            //   +0x08..0x60 unused slots = 0xDEADBEEF_DEADBEEF
            //   +0x60 u64 cs record offset = 0x80
            let record_off = 0x80usize;
            let record_end = record_off + 0x54;
            let cs_end = record_end + 0x34;
            let layout_off = (cs_end + 15) & !15;
            let used_off = layout_off + layout.len() * 20;
            let code_off = (used_off + used.len() * 20 + 15) & !15;
            let code_bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut payload = vec![0u8; code_off + code_bytes.len()];
            payload[0..8].copy_from_slice(&6u64.to_le_bytes());
            for off in (0x08..0x68).step_by(8) {
                payload[off..off + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
            }
            payload[0x60..0x68].copy_from_slice(&(record_off as u64).to_le_bytes());

            // CS record at `record_off`
            payload[record_off..record_off + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
            payload[record_off + 8..record_off + 16]
                .copy_from_slice(&(code_bytes.len() as u64).to_le_bytes());
            // flags: wave32 (bit 5)
            payload[record_off + 0x14..record_off + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
            payload[record_off + 0x28..record_off + 0x30]
                .copy_from_slice(&(layout_off as u64).to_le_bytes());
            payload[record_off + 0x30..record_off + 0x38]
                .copy_from_slice(&(used_off as u64).to_le_bytes());
            payload[record_off + 0x38..record_off + 0x3c]
                .copy_from_slice(&(layout.len() as u32).to_le_bytes());
            payload[record_off + 0x3c..record_off + 0x40]
                .copy_from_slice(&(used.len() as u32).to_le_bytes());
            // VGPRs = 16, SGPRs = 32
            let rsrc1 = 16u32 | (32u32 << 20);
            payload[record_off + 0x50..record_off + 0x54].copy_from_slice(&rsrc1.to_le_bytes());

            // CS stage data: E+0x24 COMPUTE_PGM_RSRC2, E+0x28 threads [x,y,z]
            let rsrc2 = (user_sgprs & 0x1f) << 1 | (1 << 7); // TGID_X_EN
            payload[record_end + 0x24..record_end + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
            for (i, &t) in threads.iter().enumerate() {
                let at = record_end + 0x28 + i * 4;
                payload[at..at + 4].copy_from_slice(&t.to_le_bytes());
            }

            for (i, &(rtype, toff, usgprs, base, ud, slot)) in layout.iter().enumerate() {
                let at = layout_off + i * 20;
                payload[at..at + 4].copy_from_slice(&rtype.to_le_bytes());
                payload[at + 4..at + 8].copy_from_slice(&toff.to_le_bytes());
                payload[at + 8..at + 12].copy_from_slice(&usgprs.to_le_bytes());
                payload[at + 12..at + 16].copy_from_slice(&base.to_le_bytes());
                payload[at + 16] = ud;
                payload[at + 17] = slot;
            }
            for (i, &(rkind, rtype, toff, lbound, stride, dwords, ud, slot)) in
                used.iter().enumerate()
            {
                let at = used_off + i * 20;
                payload[at] = rkind;
                payload[at + 1] = rtype;
                payload[at + 4..at + 8].copy_from_slice(&toff.to_le_bytes());
                payload[at + 8..at + 12].copy_from_slice(&lbound.to_le_bytes());
                payload[at + 12..at + 16].copy_from_slice(&stride.to_le_bytes());
                payload[at + 16] = dwords;
                payload[at + 17] = ud;
                payload[at + 18] = slot;
            }
            payload[code_off..code_off + code_bytes.len()].copy_from_slice(&code_bytes);

            // Wrap in FSSM header
            let mut fssm = Vec::with_capacity(16 + payload.len());
            fssm.extend_from_slice(b"FSSM");
            fssm.extend_from_slice(&0x101u32.to_le_bytes());
            fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            fssm.extend_from_slice(&payload);

            // Compress into XBCH blob
            let mut packed = vec![0u8; zlib_rs::compress_bound(fssm.len())];
            let (deflated, rc) =
                zlib_rs::compress_slice(&mut packed, &fssm, zlib_rs::DeflateConfig::new(1));
            assert_eq!(rc, zlib_rs::ReturnCode::Ok);
            let mut xbch = Vec::with_capacity(24 + deflated.len());
            xbch.extend_from_slice(b"XBCH");
            xbch.extend_from_slice(&3u32.to_le_bytes());
            xbch.extend_from_slice(&(deflated.len() as u64).to_le_bytes());
            xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
            xbch.extend_from_slice(deflated);

            // Wrap in DXIL part with XDAT table at +0x18
            let xdat_blob_off = 0x18 + 12 + 12; // 0x30
            let mut dxil_part = vec![0u8; xdat_blob_off + xbch.len()];
            // Program version: CS (5 << 16) | 0x60 (SM 6.0)
            dxil_part[0..4].copy_from_slice(&((5u32 << 16) | 0x60).to_le_bytes());
            let dxil_dwords = (dxil_part.len() / 4) as u32;
            dxil_part[4..8].copy_from_slice(&dxil_dwords.to_le_bytes());
            dxil_part[8..12].copy_from_slice(b"DXIL");
            dxil_part[0x18..0x1c].copy_from_slice(b"XDAT");
            dxil_part[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
            dxil_part[0x20..0x24].copy_from_slice(&0x24u32.to_le_bytes());
            // Entry 0: kind=0x0d (native), offset, size
            dxil_part[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
            dxil_part[0x28..0x2c].copy_from_slice(&(xdat_blob_off as u32).to_le_bytes());
            dxil_part[0x2c..0x30].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
            dxil_part[xdat_blob_off..].copy_from_slice(&xbch);

            // Wrap in DXBC container with 1 part ("DXIL")
            let part_off = 32 + 4;
            let total_size = part_off + 8 + dxil_part.len();
            let mut dxbc = vec![0u8; total_size];
            dxbc[0..4].copy_from_slice(b"DXBC");
            dxbc[20..24].copy_from_slice(&1u32.to_le_bytes());
            dxbc[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
            dxbc[28..32].copy_from_slice(&1u32.to_le_bytes());
            dxbc[32..36].copy_from_slice(&(part_off as u32).to_le_bytes());
            dxbc[part_off..part_off + 4].copy_from_slice(b"DXIL");
            dxbc[part_off + 4..part_off + 8]
                .copy_from_slice(&(dxil_part.len() as u32).to_le_bytes());
            dxbc[part_off + 8..].copy_from_slice(&dxil_part);
            dxbc
        }

        const S_ENDPGM: u32 = 0xBF81_0000;
        const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
            0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
        }
        const fn s_load_dwordx4(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
            [
                0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
                125 << 25 | (byte_off & 0x001F_FFFF),
            ]
        }
        const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
            (op as u32 & 0x3F) << 25
                | (vdst as u32) << 17
                | (vsrc1 as u32) << 9
                | (src0 as u32 & 0x1FF)
        }
        const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
                (src0 as u32 & 0x1FF)
                    | (src1 as u32 & 0x1FF) << 9
                    | (src2 as u32 & 0x1FF) << 18,
            ]
        }
        /// MUBUF `buffer_load_dword vdst, vaddr, s[srsrc:srsrc+3], 0 offen`
        const fn buffer_load_dword_offen(vdst: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
            [
                0x38 << 26 | 0x0C << 18 | 1 << 12,
                0x80 << 24
                    | ((srsrc as u32 >> 2) & 0x1F) << 16
                    | (vdst as u32) << 8
                    | vaddr as u32,
            ]
        }
        /// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`
        const fn buffer_store_dword_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
            [
                0x38 << 26 | 0x1C << 18 | 1 << 12,
                0x80 << 24
                    | ((srsrc as u32 >> 2) & 0x1F) << 16
                    | (vdata as u32) << 8
                    | vaddr as u32,
            ]
        }

        #[test]
        fn replay_synthetic_rdna2_compute_int_on_gpu_and_warp() {
            let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // 4-thread compute shader:
            //   s0, s1: 2 root constants (addend, xor_mask) at slot 0
            //   s2: descriptor table at slot 1 (offset 0 = raw SRV, offset 8 dwords = raw UAV)
            //   v0 = thread_id_x (0..3)
            //   v1 = v0 << 2 (byte offset 0, 4, 8, 12)
            //   v2 = SRV[v1]
            //   v3 = (v2 ^ s1) + s0 + v0
            //   UAV[v1] = v3   (leaves dwords 4..7 untouched to test `before` preservation!)
            let mut words = Vec::new();
            words.push(s_mov_b32(3, 0x80)); // high half of table pointer (s2:s3)
            words.extend_from_slice(&s_load_dwordx4(8, 2, 0)); // s8..s11 = SRV @ table+0
            words.extend_from_slice(&s_load_dwordx4(12, 2, 32)); // s12..s15 = UAV @ table+32
            // v1 = v0 << 2 (v_lshlrev_b32 op 0x1A: src0=inline const 2 = 0x82, vsrc1=v0)
            words.push(vop2(0x1A, 1, 0x82, 0));
            words.extend_from_slice(&buffer_load_dword_offen(2, 1, 8));
            // v2 = v2 ^ s1 (v_xor_b32 op 0x1D: src0=s1, vsrc1=v2)
            words.push(vop2(0x1D, 2, 1, 2));
            // v2 = v2 + s0 (v_add_nc_u32 op 0x25: src0=s0, vsrc1=v2)
            words.push(vop2(0x25, 2, 0, 2));
            // v2 = v2 + v0 (v_add_nc_u32: src0=v0(256), vsrc1=v2)
            words.push(vop2(0x25, 2, 256, 2));
            words.extend_from_slice(&buffer_store_dword_offen(2, 1, 12));
            words.push(S_ENDPGM);

            // Root layout: (root_type, table_off, user_sgprs, base_reg, first_ud, slot)
            // root_type: 0=Constants, 3=Table
            let layout = [
                (0u32, 0, 2, 0, 0u8, 0u8),
                (3u32, 0, 1, 2, 2u8, 1u8),
            ];
            // UsedResource: (res_type, root_type, table_off_dwords, lower_bound, stride, dwords, ud, slot)
            // res_type: 0=Srv, 3=Uav; root_type: 3=Table
            let used = [
                (0u8, 3u8, 0u32, 0u32, 0u32, 4u8, 2u8, 1u8),
                (3u8, 3u8, 8u32, 0u32, 0u32, 4u8, 2u8, 1u8),
            ];
            let container = build_console_cs_container(&words, [4, 1, 1], 3, &layout, &used);

            let addend: u32 = 0x1000_0005;
            let xor_mask: u32 = 0xA5A5_5A5A;
            let srv_words: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
            let before_words: [u32; 8] = [
                0xDEAD_0000,
                0xDEAD_0001,
                0xDEAD_0002,
                0xDEAD_0003,
                0xCAFE_BABE,
                0x1234_5678,
                0x9ABC_DEF0,
                0x0BAD_F00D,
            ];
            let mut expected_words = before_words;
            for i in 0..4usize {
                expected_words[i] = (srv_words[i] ^ xor_mask)
                    .wrapping_add(addend)
                    .wrapping_add(i as u32);
            }
            let to_le = |s: &[u32]| -> Vec<u8> { s.iter().flat_map(|w| w.to_le_bytes()).collect() };

            // Place the descriptor table at non-zero heap index 4 (byte offset 128)
            // to verify exact heap-index preservation.
            let fixture = ReplayFixture {
                shader_hash: blake3::hash(&container).to_hex()[..16].to_owned(),
                console_container: container,
                recorded_dxil: Vec::new(),
                groups: [1, 1, 1],
                user_data: vec![addend, xor_mask, 4 * 32],
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                table_views: vec![
                    TableViewBinding {
                        heap_index: 4,
                        kind: TableViewKind::BufferSrv {
                            format: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                            first_element: 0,
                            num_elements: 4,
                            stride: 0,
                            raw: true,
                            bytes: to_le(&srv_words),
                        },
                    },
                    TableViewBinding {
                        heap_index: 5,
                        kind: TableViewKind::BufferUav {
                            format: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                            first_element: 0,
                            num_elements: 8,
                            stride: 0,
                            raw: true,
                            before: to_le(&before_words),
                            after: to_le(&expected_words),
                        },
                    },
                ],
                samplers: Vec::new(),
                compare_mode: CompareMode::Exact,
            };

            // Round-trip through compressed `.vreplay` on disk.
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("int_cs.vreplay");
            fixture.save(&path).unwrap();
            let loaded = ReplayFixture::load(&path).unwrap();

            let mut ran = 0usize;
            for (label, warp) in [("hardware", false), ("WARP", true)] {
                let output = match run_fixture(&loaded, warp) {
                    Ok(o) => o,
                    Err(e) if !warp && e.contains("software adapter") => continue,
                    Err(e) => panic!("{label} replay failed: {e}"),
                };
                ran += 1;
                assert_eq!(output.table_uavs.len(), 1, "{label}");
                assert_eq!(output.table_uavs[0].0, 5, "{label}");
                let report = compare_bytes(
                    &to_le(&expected_words),
                    &output.table_uavs[0].1,
                    loaded.compare_mode,
                );
                assert!(report.matched, "{label} mismatch: {report:?}");

                // Perturb expected output and verify mismatch is caught.
                let mut bad = to_le(&expected_words);
                bad[4] ^= 0xff;
                assert!(!compare_bytes(&bad, &output.table_uavs[0].1, CompareMode::Exact).matched);
            }
            assert!(ran > 0, "neither hardware nor WARP device available");
        }

        #[test]
        fn replay_synthetic_rdna2_compute_float_ulp_on_gpu_and_warp() {
            let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // 4-thread compute shader:
            //   s0 = scale (f32), s1 = bias (f32)
            //   s2 = descriptor table (slot 0: raw SRV of 4 floats, slot 1: raw UAV)
            //   out[i] = fma(in[i], scale, bias)
            let mut words = Vec::new();
            words.push(s_mov_b32(3, 0x80));
            words.extend_from_slice(&s_load_dwordx4(8, 2, 0));
            words.extend_from_slice(&s_load_dwordx4(12, 2, 32));
            words.push(vop2(0x1A, 1, 0x82, 0));
            words.extend_from_slice(&buffer_load_dword_offen(2, 1, 8));
            // VOP3 v_fma_f32 (op 0x14B): v2 = fma(v2, s0, s1)
            words.extend_from_slice(&vop3(0x14B, 2, 258, 0, 1));
            words.extend_from_slice(&buffer_store_dword_offen(2, 1, 12));
            words.push(S_ENDPGM);

            let layout = [
                (0u32, 0, 2, 0, 0u8, 0u8),
                (3u32, 0, 1, 2, 2u8, 1u8),
            ];
            let used = [
                (0u8, 3u8, 0u32, 0u32, 0u32, 4u8, 2u8, 1u8),
                (3u8, 3u8, 8u32, 0u32, 0u32, 4u8, 2u8, 1u8),
            ];
            let container = build_console_cs_container(&words, [4, 1, 1], 3, &layout, &used);

            let scale: f32 = 1.75;
            let bias: f32 = -0.375;
            let inputs: [f32; 4] = [0.0, 1.5, -3.25, 100.125];
            let expected: [f32; 4] = inputs.map(|x| x.mul_add(scale, bias));
            let to_le = |s: &[f32]| -> Vec<u8> {
                s.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            };

            let fixture = ReplayFixture {
                shader_hash: blake3::hash(&container).to_hex()[..16].to_owned(),
                console_container: container,
                recorded_dxil: Vec::new(),
                groups: [1, 1, 1],
                user_data: vec![scale.to_bits(), bias.to_bits(), 0],
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                table_views: vec![
                    TableViewBinding {
                        heap_index: 0,
                        kind: TableViewKind::BufferSrv {
                            format: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                            first_element: 0,
                            num_elements: 4,
                            stride: 0,
                            raw: true,
                            bytes: to_le(&inputs),
                        },
                    },
                    TableViewBinding {
                        heap_index: 1,
                        kind: TableViewKind::BufferUav {
                            format: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                            first_element: 0,
                            num_elements: 4,
                            stride: 0,
                            raw: true,
                            before: vec![0u8; 16],
                            after: to_le(&expected),
                        },
                    },
                ],
                samplers: Vec::new(),
                compare_mode: CompareMode::FloatUlp { max_ulp: 1 },
            };

            let mut ran = 0usize;
            for (label, warp) in [("hardware", false), ("WARP", true)] {
                let output = match run_fixture(&fixture, warp) {
                    Ok(o) => o,
                    Err(e) if !warp && e.contains("software adapter") => continue,
                    Err(e) => panic!("{label} float replay failed: {e}"),
                };
                ran += 1;
                let report = compare_bytes(
                    &to_le(&expected),
                    &output.table_uavs[0].1,
                    fixture.compare_mode,
                );
                assert!(report.matched, "{label} float mismatch: {report:?}");
            }
            assert!(ran > 0);
        }

        #[test]
        fn replay_direct_dxil_root_views_and_texture2d_uav_on_gpu_and_warp() {
            let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // Compile a small SM 6.0 compute shader via DXC that exercises:
            //   - user_data root constants at b0, space0 (USER_DATA_SPACE)
            //   - root CBV at b0, space1 (ROOT_CBV_SPACE)
            //   - root SRV at t0, space1 (ROOT_CBV_SPACE)
            //   - root UAV at u0, space1 (ROOT_CBV_SPACE)
            let hlsl = r#"
cbuffer UserData : register(b0, space0) { uint u_add; };
cbuffer RootCbv  : register(b0, space1) { uint c_mul; };
ByteAddressBuffer RootSrv : register(t0, space1);
RWByteAddressBuffer RootUav : register(u0, space1);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint v = RootSrv.Load(tid.x * 4);
    uint prev = RootUav.Load(tid.x * 4);
    RootUav.Store(tid.x * 4, prev + v * c_mul + u_add);
}
"#;
            let Ok(dxil) = crate::dxc::compile(hlsl, windows::core::s!("main"), windows::core::s!("cs_5_1")) else {
                // Skip if dxcompiler.dll is absent in this environment.
                return;
            };

            let to_le = |s: &[u32]| -> Vec<u8> { s.iter().flat_map(|w| w.to_le_bytes()).collect() };
            let srv = [10u32, 20, 30, 40];
            let before = [1u32, 2, 3, 4, 0xFACE_B00C, 0xDEAD_C0DE];
            let mut expected = before;
            for i in 0..4 {
                expected[i] = before[i] + srv[i] * 3 + 7;
            }
            // Also include a Texture2D SRV and Texture2D UAV in the heap to
            // exercise texture upload + readback creation/transition paths.
            // Only the active 8 bytes (2 pixels * 4 bytes) per 256-byte row
            // are transferred by `CopyTextureRegion`; row padding stays 0.
            let mut tex_row = vec![0u8; 256 * 2];
            tex_row[0..8].fill(0x11);
            tex_row[256..264].fill(0x11);
            let fixture = ReplayFixture {
                shader_hash: "direct_dxil_root".to_owned(),
                console_container: Vec::new(),
                recorded_dxil: dxil,
                groups: [1, 1, 1],
                user_data: vec![7],
                root_cbvs: vec![RootBufferBinding {
                    slot: 0,
                    bias: 0,
                    bytes: to_le(&[3]),
                }],
                root_srvs: vec![RootBufferBinding {
                    slot: 0,
                    bias: 0,
                    bytes: to_le(&srv),
                }],
                root_uavs: vec![RootUavBinding {
                    slot: 0,
                    bias: 0,
                    before: to_le(&before),
                    after: to_le(&expected),
                }],
                table_views: vec![
                    TableViewBinding {
                        heap_index: 0,
                        kind: TableViewKind::Texture2dSrv {
                            width: 2,
                            height: 2,
                            format: DXGI_FORMAT_R32_UINT.0 as u32,
                            row_pitch: 256,
                            bytes: tex_row.clone(),
                            extra_mips: Vec::new(),
                        },
                    },
                    TableViewBinding {
                        heap_index: 1,
                        kind: TableViewKind::Texture2dUav {
                            width: 2,
                            height: 2,
                            format: DXGI_FORMAT_R32_UINT.0 as u32,
                            row_pitch: 256,
                            before: tex_row.clone(),
                            after: tex_row,
                        },
                    },
                ],
                samplers: Vec::new(),
                compare_mode: CompareMode::Exact,
            };

            let mut ran = 0usize;
            for (label, warp) in [("hardware", false), ("WARP", true)] {
                let output = match run_fixture(&fixture, warp) {
                    Ok(o) => o,
                    Err(e) if !warp && e.contains("software adapter") => continue,
                    Err(e) => panic!("{label} direct DXIL replay failed: {e}"),
                };
                ran += 1;
                assert_eq!(output.root_uavs.len(), 1);
                let report = compare_bytes(&to_le(&expected), &output.root_uavs[0].1, CompareMode::Exact);
                assert!(report.matched, "{label} root UAV mismatch: {report:?}");
                assert_eq!(output.table_uavs.len(), 1);
                let mut expected_tex = vec![0u8; 256 * 2];
                expected_tex[0..8].fill(0x11);
                expected_tex[256..264].fill(0x11);
                assert_eq!(output.table_uavs[0].1, expected_tex);
            }
            assert!(ran > 0);
        }

        /// Replays every `*.vreplay` fixture in `VICTORY_REPLAY_DIR` (if set).
        /// Skips cleanly when no recorded fixtures exist.
        #[test]
        fn replay_recorded_fixtures() {
            let Some(dir) = std::env::var_os("VICTORY_REPLAY_DIR").map(std::path::PathBuf::from)
            else {
                return;
            };
            if !dir.is_dir() {
                return;
            }
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .expect("read VICTORY_REPLAY_DIR")
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "vreplay"))
                .collect();
            files.sort();
            if files.is_empty() {
                return;
            }
            let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let warp = std::env::var("VICTORY_WARP").is_ok_and(|v| v == "1");
            let override_ulp = std::env::var("VICTORY_REPLAY_ULP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok());
            let dump = std::env::var("VICTORY_REPLAY_DUMP").is_ok_and(|v| v == "1");
            let mut passed = 0usize;
            let mut failures = Vec::new();
            for path in files {
                let fixture = ReplayFixture::load(&path)
                    .unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
                if dump {
                    eprintln!(
                        "=== {} groups={:?} ud={:?} root_cbvs={} root_srvs={} root_uavs={} views={} samplers={} ===",
                        fixture.shader_hash,
                        fixture.groups,
                        fixture.user_data,
                        fixture.root_cbvs.len(),
                        fixture.root_srvs.len(),
                        fixture.root_uavs.len(),
                        fixture.table_views.len(),
                        fixture.samplers.len(),
                    );
                    for tv in &fixture.table_views {
                        match &tv.kind {
                            TableViewKind::Cbv { bytes } => eprintln!("  [{}] Cbv len={}", tv.heap_index, bytes.len()),
                            TableViewKind::BufferSrv { format, num_elements, stride, raw, bytes, .. } =>
                                eprintln!("  [{}] BufSrv fmt={format} n={num_elements} stride={stride} raw={raw} len={}", tv.heap_index, bytes.len()),
                            TableViewKind::BufferUav { format, num_elements, stride, raw, before, after, .. } =>
                                eprintln!("  [{}] BufUav fmt={format} n={num_elements} stride={stride} raw={raw} len={} diff={}", tv.heap_index, before.len(), before != after),
                            TableViewKind::Texture2dSrv { width, height, format, row_pitch, bytes, extra_mips } =>
                                eprintln!("  [{}] TexSrv {width}x{height} mips={} fmt={format} pitch={row_pitch} len={}", tv.heap_index, 1 + extra_mips.len(), bytes.len()),
                            TableViewKind::Texture2dUav { width, height, format, row_pitch, before, after } =>
                                eprintln!("  [{}] TexUav {width}x{height} fmt={format} pitch={row_pitch} len={} diff={}", tv.heap_index, before.len(), before != after),
                        }
                    }
                }
                let mode = override_ulp
                    .map(|max_ulp| CompareMode::FloatUlp { max_ulp })
                    .unwrap_or(fixture.compare_mode);
                let output = match run_fixture(&fixture, warp) {
                    Ok(o) => o,
                    Err(e) => {
                        failures.push(format!("{} ({}): {e}", fixture.shader_hash, path.display()));
                        continue;
                    }
                };
                let mut ok = true;
                for (slot, actual) in &output.root_uavs {
                    let expected = &fixture
                        .root_uavs
                        .iter()
                        .find(|u| u.slot == *slot)
                        .expect("recorded root UAV")
                        .after;
                    let report = compare_bytes(expected, actual, mode);
                    if !report.matched {
                        ok = false;
                        failures.push(format!(
                            "fixture {} root UAV slot {slot} mismatch: {report:?}",
                            fixture.shader_hash
                        ));
                    }
                }
                for (idx, actual) in &output.table_uavs {
                    let binding = fixture
                        .table_views
                        .iter()
                        .find(|v| v.heap_index == *idx)
                        .expect("recorded table UAV");
                    let report = match &binding.kind {
                        TableViewKind::BufferUav { after, .. } => {
                            compare_bytes(after, actual, mode)
                        }
                        TableViewKind::Texture2dUav {
                            width,
                            height,
                            format,
                            row_pitch,
                            after,
                            ..
                        } => compare_texture2d_bytes(
                            after,
                            actual,
                            *width,
                            *height,
                            *format,
                            *row_pitch,
                            mode,
                        ),
                        _ => panic!("unexpected table view kind at heap slot {idx}"),
                    };
                    if !report.matched {
                        ok = false;
                        let before_nz = match &binding.kind {
                            TableViewKind::BufferUav { before, .. }
                            | TableViewKind::Texture2dUav { before, .. } => {
                                before.iter().filter(|&&b| b != 0).count()
                            }
                            _ => 0,
                        };
                        let after_nz = match &binding.kind {
                            TableViewKind::BufferUav { after, .. }
                            | TableViewKind::Texture2dUav { after, .. } => {
                                after.iter().filter(|&&b| b != 0).count()
                            }
                            _ => 0,
                        };
                        let actual_nz = actual.iter().filter(|&&b| b != 0).count();
                        failures.push(format!(
                            "fixture {} table UAV heap slot {idx} (views={}, samplers={}, before_nz={before_nz}, after_nz={after_nz}, actual_nz={actual_nz}) mismatch: {report:?}",
                            fixture.shader_hash,
                            fixture.table_views.len(),
                            fixture.samplers.len(),
                        ));
                    }
                }
                if ok {
                    passed += 1;
                    eprintln!(
                        "replayed {} ({} root UAVs, {} table UAVs, groups {:?}) in {} us",
                        fixture.shader_hash,
                        output.root_uavs.len(),
                        output.table_uavs.len(),
                        fixture.groups,
                        output.elapsed_us
                    );
                }
            }
            eprintln!("replay summary: {passed} passed, {} failed", failures.len());
            assert!(
                failures.is_empty(),
                "replay fixture failures:\n{}",
                failures.join("\n")
            );
        }
    }
}
