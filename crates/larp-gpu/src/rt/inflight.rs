//! The structure builds of host lists not yet done, for device-removed reports (issue #444: the
//! AMD page fault inside a top-level build). Always kept, whatever the switches: each build call's
//! builds (level, instance count, result and scratch ranges) are noted when recorded, with a token
//! the list holds until it is reset and a mark set when it is submitted. At a removal
//! ([`report`]) the top-level builds of submitted lists not yet reset are listed, each with its
//! instance count, its result and scratch ranges, and what else either range meets: another
//! such build's result or scratch, a ray-tracing buffer of the layer's (a block of the title's
//! structure memory, a prebuilt structures' slab), and the copies of title memory (the scratch is
//! a range of the title's own buffer: any other copy meeting it is memory aliased with it). The
//! host ranges each build reads (instance descriptions, vertices, indices, transforms) are kept
//! too: a copy of title memory let go while such a build reads it is counted and said
//! ([`copy_released`]), and the report says which build's ranges hold the faulting address
//! ([`holding`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

/// A build as recorded.
#[derive(Clone, Debug)]
pub(crate) struct Build {
    pub(crate) top: bool,
    /// Instances (a top level) or geometries (a bottom level).
    pub(crate) count: u32,
    pub(crate) dest: u64,
    pub(crate) size: u64,
    pub(crate) scratch: u64,
    pub(crate) scratch_bytes: u64,
    /// The host ranges the build reads besides its source: a top level's instance descriptions,
    /// a bottom level's vertices, indices and transforms.
    pub(crate) inputs: Vec<(u64, u64)>,
}

impl Build {
    /// The build `desc` of level `top`, its (scratch bytes, structure bytes) `extent`.
    /// Its description's pointers (a bottom level's geometry descriptions) must be alive.
    pub(crate) fn of(top: bool, desc: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, extent: (u64, u64)) -> Build {
        let n = desc.Inputs.NumDescs;
        let mut inputs = Vec::new();
        // SAFETY: the union is the one the type names; an array of `n` geometry descriptions
        // that live through the call (the caller's).
        unsafe {
            if top {
                let at = desc.Inputs.Anonymous.InstanceDescs;
                inputs.push((at, at.saturating_add(u64::from(n) * 64)));
            } else if desc.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY && !desc.Inputs.Anonymous.pGeometryDescs.is_null() {
                for g in std::slice::from_raw_parts(desc.Inputs.Anonymous.pGeometryDescs, n as usize) {
                    if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                        continue;
                    }
                    let t = g.Anonymous.Triangles;
                    let vb = t.VertexBuffer.StartAddress;
                    inputs.push((vb, vb.saturating_add(u64::from(t.VertexCount) * t.VertexBuffer.StrideInBytes)));
                    let size = if t.IndexFormat == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT { 2 } else { 4 };
                    if t.IndexBuffer != 0 {
                        inputs.push((t.IndexBuffer, t.IndexBuffer.saturating_add(u64::from(t.IndexCount) * size)));
                    }
                    if t.Transform3x4 != 0 {
                        inputs.push((t.Transform3x4, t.Transform3x4 + 48));
                    }
                }
            }
        }
        inputs.retain(|r| r.0 != 0 && r.0 < r.1);
        Build {
            top,
            count: n,
            dest: desc.DestAccelerationStructureData,
            size: extent.1,
            scratch: desc.ScratchAccelerationStructureData,
            scratch_bytes: extent.0,
            inputs,
        }
    }

    fn result(&self) -> (u64, u64) {
        (self.dest, self.dest.saturating_add(self.size))
    }

    fn scratch_range(&self) -> (u64, u64) {
        (self.scratch, self.scratch.saturating_add(self.scratch_bytes))
    }
}

/// A list's builds: alive while the list holds its token, `sent` once submitted.
struct Call {
    token: Weak<()>,
    sent: Arc<AtomicBool>,
    builds: Vec<Build>,
}

static CALLS: Mutex<VecDeque<Call>> = Mutex::new(VecDeque::new());
/// The most calls kept (the oldest go first).
const MOST: usize = 4096;

/// The builds `builds` of a call were recorded on `l`.
pub(crate) fn recorded(l: &HostList, builds: Vec<Build>) {
    if builds.is_empty() {
        return;
    }
    let token = Arc::new(());
    l.hold(Box::new(token.clone()));
    let sent = Arc::new(AtomicBool::new(false));
    let mark = sent.clone();
    l.defer_host(move || mark.store(true, Ordering::Release));
    let mut c = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    while c.front().is_some_and(|f| f.token.strong_count() == 0) {
        c.pop_front();
    }
    if c.len() >= MOST {
        c.retain(|f| f.token.strong_count() > 0);
        while c.len() >= MOST {
            c.pop_front();
        }
    }
    c.push_back(Call { token: Arc::downgrade(&token), sent, builds });
}

/// Whether `[a.0, a.1)` and `[b.0, b.1)` meet (empty ranges meet nothing).
fn meet(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

/// What the ranges of build `k` of `flying` meet among the other builds there, said.
fn others(flying: &[(usize, Build)], k: usize) -> Vec<String> {
    let b = &flying[k].1;
    let mut out = Vec::new();
    for (j, (call, o)) in flying.iter().enumerate() {
        if j == k {
            continue;
        }
        let same = if *call == flying[k].0 { "same call" } else { "another call" };
        let level = if o.top { "top" } else { "bottom" };
        let pairs = [
            ("scratch", b.scratch_range(), "scratch", o.scratch_range()),
            ("scratch", b.scratch_range(), "result", o.result()),
            ("result", b.result(), "scratch", o.scratch_range()),
            ("result", b.result(), "result", o.result()),
        ];
        for (mine, a, theirs, r) in pairs {
            if meet(a, r) {
                out.push(format!("its {mine} meets the {theirs} of in-flight {level}-level build {j} ({same})"));
            }
        }
    }
    out
}

/// Copies of title memory let go while a build of a submitted list not yet done reads them, and
/// the first few (host range, the build's level).
static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_FIRST: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());

/// A copy of title memory at host `[gpu, gpu + len)` is let go (`crate::shadow`, its buffer
/// released now unless `LARP_COPY_RETIRE`): counted, and the first 8 said, when a build of a
/// submitted list not yet done reads any of it. Only on AMD cards or with `LARP_RT_TLAS_VALIDATE`
/// or `LARP_COPY_RETIRE` on. Takes this module's lock only when free.
pub(crate) fn copy_released(gpu: u64, len: u64, uploaded: bool) {
    // (on AMD cards, or with `LARP_RT_TLAS_VALIDATE` or `LARP_COPY_RETIRE` on: a look at every
    // copy let go)
    if !(crate::vendor::vendor() == crate::vendor::AMD || super::tlasval::on() || crate::shadow::copy_retire()) {
        return;
    }
    let range = (gpu, gpu.saturating_add(len));
    let hit = {
        let Ok(mut c) = CALLS.try_lock() else { return };
        while c.front().is_some_and(|f| f.token.strong_count() == 0) {
            c.pop_front();
        }
        c.iter()
            .filter(|c| c.token.strong_count() > 0 && c.sent.load(Ordering::Acquire))
            .flat_map(|c| c.builds.iter())
            .find(|b| b.inputs.iter().any(|&r| meet(r, range)))
            .map(|b| b.top)
    };
    let Some(top) = hit else { return };
    RELEASED.fetch_add(1, Ordering::Relaxed);
    {
        let mut f = RELEASED_FIRST.lock().unwrap_or_else(|e| e.into_inner());
        if f.len() < 8 {
            f.push((range.0, range.1, top));
        }
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            at = format_args!("{gpu:#x}"),
            len,
            uploaded,
            level = if top { "top" } else { "bottom" },
            retired = crate::shadow::copy_retire(),
            "host ray tracing: a copy of title memory is let go while a submitted structure build not yet done reads it \
             (#444; LARP_COPY_RETIRE=1 keeps it until the card is done; the first 8 said)"
        );
    }
}

/// For device-removed reports: which in-flight build's result, scratch or inputs hold the faulting
/// address `va`. Takes only locks that are free.
pub(crate) fn holding(va: u64) -> String {
    let Ok(calls) = CALLS.try_lock() else { return String::new() };
    let mut found = Vec::new();
    for c in calls.iter().filter(|c| c.token.strong_count() > 0 && c.sent.load(Ordering::Acquire)) {
        for b in &c.builds {
            let level = if b.top { "top" } else { "bottom" };
            let at = (va, va + 1);
            if meet(b.result(), at) {
                found.push(format!("the result of an in-flight {level}-level build ({} descs)", b.count));
            }
            if meet(b.scratch_range(), at) {
                found.push(format!("the scratch of an in-flight {level}-level build ({} descs)", b.count));
            }
            if b.inputs.iter().any(|&r| meet(r, at)) {
                found.push(format!("an input of an in-flight {level}-level build ({} descs)", b.count));
            }
        }
    }
    if found.is_empty() {
        "; the fault is in no range an in-flight structure build reads or writes".to_owned()
    } else {
        found.truncate(4);
        format!("; the fault is in {}", found.join(", "))
    }
}

/// For device-removed reports: the top-level builds of lists submitted and not yet done, and what
/// their ranges meet. Takes only locks that are free.
pub(crate) fn report() -> String {
    let Ok(calls) = CALLS.try_lock() else { return "; in-flight structure builds: busy".to_owned() };
    let flying: Vec<(usize, Build)> = calls
        .iter()
        .enumerate()
        .filter(|(_, c)| c.token.strong_count() > 0 && c.sent.load(Ordering::Acquire))
        .flat_map(|(i, c)| c.builds.iter().cloned().map(move |b| (i, b)))
        .collect();
    drop(calls);
    let tops: Vec<usize> = (0..flying.len()).filter(|&k| flying[k].1.top).collect();
    let released = RELEASED.load(Ordering::Relaxed);
    let first: Vec<String> = RELEASED_FIRST
        .try_lock()
        .map(|f| f.iter().map(|r| format!("{:#x}..{:#x} ({})", r.0, r.1, if r.2 { "top" } else { "bottom" })).collect())
        .unwrap_or_default();
    let mut text = format!(
        "; copies of title memory let go while an in-flight build read them, since the start: {released} {first:?}; \
         in-flight structure builds (submitted lists not yet done): {} ({} top levels)",
        flying.len(),
        tops.len()
    );
    // (the layer's ray-tracing buffers: base, bytes, what)
    let mut buffers: Vec<(u64, u64, &'static str)> = Vec::new();
    if let Ok(b) = super::BLOCKS.try_lock() {
        buffers.extend(b.by_gpu.iter().map(|(&g, b)| (g, b.width, "block")));
    }
    if let Ok(s) = super::SLABS.try_lock() {
        buffers.extend(s.by_id.values().map(|b| (b.gpu, b.len, "slab")));
    }
    for &k in tops.iter().take(16) {
        let b = &flying[k].1;
        let (r, s) = (b.result(), b.scratch_range());
        let result_in = buffers
            .iter()
            .find(|x| x.0 <= r.0 && r.1 <= x.0.saturating_add(x.1))
            .map_or_else(|| "in no one ray-tracing buffer".to_owned(), |x| format!("inside {} {:#x}+{:#x}", x.2, x.0, x.1));
        let scratch_meets: Vec<String> = buffers
            .iter()
            .filter(|x| meet(s, (x.0, x.0.saturating_add(x.1))))
            .map(|x| format!("{} {:#x}+{:#x}", x.2, x.0, x.1))
            .collect();
        let copies = match crate::shadow::meeting(s.0, s.1, 4) {
            Some((n, first)) => {
                let named: Vec<String> =
                    first.iter().map(|c| format!("title {:#x}+{:#x} at host {:#x}", c.0, c.1, c.2)).collect();
                format!("{n} title memory copies ({})", named.join(", "))
            }
            None => "title memory copies busy".to_owned(),
        };
        let mut line = format!(
            "; top-level build {k}: {} instances, result {:#x}..{:#x} ({result_in}), scratch {:#x}..{:#x} (meets {copies}",
            b.count, r.0, r.1, s.0, s.1
        );
        if !scratch_meets.is_empty() {
            line.push_str(&format!("; ray-tracing buffers {}", scratch_meets.join(", ")));
        }
        line.push(')');
        let o = others(&flying, k);
        if !o.is_empty() {
            line.push_str(&format!("; {}", o.join("; ")));
        }
        text.push_str(&line);
    }
    if tops.len() > 16 {
        text.push_str(&format!("; {} more top-level builds not listed", tops.len() - 16));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(top: bool, dest: u64, size: u64, scratch: u64, bytes: u64) -> Build {
        Build { top, count: 10, dest, size, scratch, scratch_bytes: bytes, inputs: Vec::new() }
    }

    #[test]
    fn a_builds_inputs_are_its_instances_or_its_geometrys_buffers() {
        let mut desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default();
        desc.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        desc.Inputs.NumDescs = 3;
        desc.Inputs.Anonymous.InstanceDescs = 0x1000;
        assert_eq!(Build::of(true, &desc, (0x100, 0x200)).inputs, vec![(0x1000, 0x10C0)]);
        let mut g = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        g.Anonymous.Triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            Transform3x4: 0x9000,
            IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
            IndexCount: 6,
            VertexCount: 4,
            IndexBuffer: 0x5000,
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: 0x6000, StrideInBytes: 12 },
            ..Default::default()
        };
        let geometries = [g];
        let mut desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default();
        desc.Inputs.NumDescs = 1;
        desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        desc.Inputs.Anonymous.pGeometryDescs = geometries.as_ptr();
        let b = Build::of(false, &desc, (0x100, 0x200));
        assert_eq!(b.inputs, vec![(0x6000, 0x6030), (0x5000, 0x500C), (0x9000, 0x9030)]);
    }

    #[test]
    fn ranges_meet_only_where_they_share_bytes() {
        assert!(meet((0, 10), (9, 20)));
        assert!(!meet((0, 10), (10, 20)));
        assert!(!meet((5, 5), (0, 10)));
    }

    #[test]
    fn a_shared_scratch_is_named_and_disjoint_builds_are_not() {
        let flying = vec![
            (0, b(true, 0x1000, 0x100, 0x9000, 0x200)),
            (1, b(true, 0x2000, 0x100, 0x9100, 0x200)),
            (1, b(false, 0x3000, 0x100, 0xA000, 0x100)),
        ];
        let o = others(&flying, 0);
        assert_eq!(o, vec!["its scratch meets the scratch of in-flight top-level build 1 (another call)".to_owned()]);
        assert!(others(&flying, 2).is_empty());
        let over = vec![(0, b(true, 0x1000, 0x100, 0x9000, 0x200)), (0, b(false, 0x1080, 0x100, 0xB000, 0x10))];
        assert_eq!(others(&over, 0), vec!["its result meets the result of in-flight bottom-level build 1 (same call)".to_owned()]);
    }
}
