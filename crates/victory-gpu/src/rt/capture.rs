//! RT-HW-1: the title's ray-tracing structures, seen from the host
//! (docs/rt-hardware-path.md). Everything here runs only with
//! `VICTORY_RT_HW=1` ([`super::requested`]); host structures are built
//! only where the hardware path is on ([`super::enabled`]: tier 1.1).
//!
//! Two parts:
//!
//! 1. **The builder's dispatches** ([`builder_dispatch`]): each dispatch of
//!    a program of the title's structure builder (`XboxBvhBuilder`; its
//!    programs keep their root parameters in a spilled table, which the
//!    title sets as root constants and root views) is recorded with its
//!    group counts and every root argument, whether the builder runs
//!    (`VICTORY_BVH_BUILDER=1`) or its dispatches are dropped (the
//!    default). Which argument is the vertex buffer, the index buffer, a
//!    count, a transform, an instance list or the output structure is the
//!    builder's own layout and not known here; the log and the capture
//!    folder (`VICTORY_RT_CAPTURE_DIR`: per builder program its layout and
//!    code listing, and the dispatches of a few frames with the first
//!    dwords of memory each address argument names) are what identifies
//!    it.
//! 2. **The structures** ([`frame_end`]): every address a builder dispatch
//!    names (its root views, a pair of root constants that is a title
//!    address, a root constant in 256-byte units; as `memory.rs` makes them
//!    ready) is looked at in title memory once, and again now and then:
//!    where a structure in the console's node format lies there
//!    ([`decode::find`], which refuses memory that only
//!    looks like one), its triangles become a host bottom-level structure
//!    (BLAS) and its instance nodes a top-level one (TLAS) over the BLASes
//!    of the structures they name, keyed by the title structure's base
//!    address. With each BLAS: per host primitive the title's node pointer
//!    and the node's id dword (the side table RT-HW-2 maps hits back
//!    with). A structure seen again with other contents is built again
//!    (a refit is a rebuild here), and the top levels over a rebuilt
//!    bottom level with it.
//!
//! What is in title memory: with the builder off, the structures the title
//! loads pre-built (the static world's ship in its data) and whatever the
//! builder made in an earlier run of it; with the builder on, its stores
//! stay in the host's copies by default under the hardware path
//! (`pipeline::builder_quarantined`), so only `VICTORY_BVH_QUARANTINE=0`
//! shows its output here.
//!
//! shortcut: the structures are read on the CPU at a present, while the
//! card may be writing title memory; a torn read fails the walk's checks
//! and is tried again later. Host builds run on a list of their own and
//! are waited for (a capture mode, not a way to play).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use super::decode::{self, Decoded, Found, InstanceNode, Limits};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{AccelerationStructure, Instance, Triangles};
use crate::object::This;

/// A root argument of a builder dispatch, as the title set it.
#[derive(Debug, Clone)]
pub(crate) enum Arg {
    Constants(Vec<u32>),
    /// A root view's address.
    View(u64),
    /// A descriptor table's first descriptor.
    Table(u64),
    /// An indirect execution (its group counts are in title memory): the
    /// record kind, stride, most records, their address and the count's.
    Indirect {
        kind: u32,
        stride: u32,
        max: u32,
        arguments: u64,
        count: Option<u64>,
    },
}

/// One recorded builder dispatch.
struct Dispatch {
    hash: Arc<str>,
    groups: [u32; 3],
    /// Whether it ran on the host (the builder on).
    ran: bool,
    /// (root slot, argument).
    args: Vec<(usize, Arg)>,
}

/// What is known of one builder program.
struct Program {
    hash: Arc<str>,
    logged: u32,
}

/// The kind of a title structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Bottom,
    Top,
}

/// A title structure found in its memory, and its host structure.
struct Title {
    level: Level,
    root: u64,
    hash: u64,
    /// A bottom level's triangles for its next build (taken by the build).
    pending: Option<Decoded>,
    /// A top level's instance nodes (kept: it is built again when a
    /// bottom level under it is).
    nodes: Vec<InstanceNode>,
    /// A top level is due for a build.
    dirty: bool,
    /// The frame it was last read in.
    checked: u64,
    leaves: usize,
    instances: usize,
    host: Option<AccelerationStructure>,
    /// Per host primitive (BLAS) the title's node pointer and id dword.
    primitives: Vec<(u64, u32)>,
    /// Per host instance (TLAS) the title bottom level's base.
    bottoms: Vec<u64>,
}

impl Title {
    fn due(&self) -> bool {
        match self.level {
            Level::Bottom => self.pending.is_some(),
            Level::Top => self.dirty,
        }
    }
}

#[derive(Default)]
struct State {
    programs: HashMap<usize, Program>,
    dispatches: Vec<Dispatch>,
    /// Builder dispatches since the last summary: ran, dropped.
    counts: [u64; 2],
    /// Address looked at -> the frame it was last looked at.
    probed: HashMap<u64, u64>,
    /// Address looked at -> the base of the structure found there.
    at: HashMap<u64, u64>,
    /// By base address.
    titles: HashMap<u64, Title>,
    /// Frames written to the capture folder.
    frames_written: u32,
    host_bytes: u64,
    built: u64,
    found_logged: u32,
    refused: u64,
    /// Host structures replaced or dropped, with the present they were let
    /// go at: retired [`LATE`] presents later (a scene may still name
    /// them in a list not sent yet).
    late: Vec<(u64, ID3D12Resource)>,
    /// The scene the walks search (RT-HW-3), and what it was built from.
    scene: Option<SceneBuilt>,
    /// The (title base, builds) the scene was last tried for: not tried
    /// again until either changes.
    scene_tried: Option<(u64, u64)>,
}

/// The scene put in with [`super::set_scene`] and what holds it.
struct SceneBuilt {
    tlas: AccelerationStructure,
    nodes: ID3D12Resource,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Addresses looked at per present: a builder frame names hundreds.
const PROBES_PER_FRAME: usize = 24;
/// A refused address is looked at again after this many frames (its
/// structure may not have been there yet).
const REPROBE: u64 = 600;
/// A found structure is read again after this many frames.
const RECHECK: u64 = 120;
/// Host builds of each level per present.
const BUILDS_PER_FRAME: usize = 8;
/// The most host structure memory (bytes).
const HOST_BYTES: u64 = 2 << 30;
/// How far past an address a structure may reach (and past the end of a
/// title buffer holding it: no further).
const WINDOW: u64 = 64 << 20;
/// Frames whose builder dispatches go to the capture folder (the first
/// ones with any), then one every [`FRAME_EVERY`].
const FRAMES_WRITTEN: u32 = 3;
const FRAME_EVERY: u64 = 1800;
/// Lines logged per builder program (its first dispatches).
const LOGGED_PER_PROGRAM: u32 = 2;
/// Structures logged at info level as they are found, and builds.
const FOUND_LOGGED: u32 = 200;
/// A summary line every so many frames.
const SUMMARY_EVERY: u64 = 300;
/// Presents a replaced host structure is kept before it is retired.
const LATE: u64 = 4;
/// Most node table entries of a scene (instance ids are 24 bits).
const SCENE_ENTRIES: usize = 1 << 24;

fn capture_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::path::PathBuf::from(std::env::var_os("VICTORY_RT_CAPTURE_DIR")?);
        std::fs::create_dir_all(&dir)
            .inspect_err(|e| tracing::warn!(dir = %dir.display(), error = %e, "no ray-tracing capture folder"))
            .ok()?;
        Some(dir)
    })
    .as_ref()
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// At a dispatch of a builder program (`pipeline`), before it runs or is
/// dropped: records it (see the module). `ran`: the builder runs.
pub(crate) fn builder_dispatch(
    pipeline: This,
    groups: [u32; 3],
    args: Vec<(usize, Arg)>,
    ran: bool,
) {
    let mut guard = state();
    let s = guard.get_or_insert_with(State::default);
    let p = s.programs.entry(pipeline as usize).or_insert_with(|| {
        let (hash, container) =
            crate::pipeline::compute_program(pipeline).unwrap_or_else(|| ("?".into(), Vec::new()));
        if let Some(dir) = capture_dir() {
            let path = dir.join(format!("builder-{hash}.txt"));
            if !path.exists()
                && let Err(e) = std::fs::write(&path, listing(&hash, &container))
            {
                tracing::warn!(path = %path.display(), error = %e, "ray-tracing capture: listing not written");
            }
        }
        Program {
            hash: hash.into(),
            logged: 0,
        }
    });
    s.counts[usize::from(!ran)] += 1;
    if p.logged < LOGGED_PER_PROGRAM {
        p.logged += 1;
        tracing::info!(
            program = %p.hash,
            frame = crate::frame::current(),
            groups = format_args!("{}x{}x{}", groups[0], groups[1], groups[2]),
            ran,
            args = %args_text(&args),
            "ray-tracing builder dispatch (RT-HW-1 capture)"
        );
    }
    let hash = p.hash.clone();
    s.dispatches.push(Dispatch {
        hash,
        groups,
        ran,
        args,
    });
}

fn args_text(args: &[(usize, Arg)]) -> String {
    let mut text = String::new();
    for (slot, a) in args {
        let _ = match a {
            Arg::Constants(v) => write!(text, " {slot}=c{:x?}", &v[..v.len().min(32)]),
            Arg::View(a) => match crate::shadow::extent(*a) {
                Some((start, len)) => {
                    write!(text, " {slot}=view {a:#x} (buffer {start:#x}+{len:#x})")
                }
                None => write!(text, " {slot}=view {a:#x}"),
            },
            Arg::Table(a) => write!(text, " {slot}=table {a:#x}"),
            Arg::Indirect {
                kind,
                stride,
                max,
                arguments,
                count,
            } => write!(
                text,
                " indirect kind {kind} stride {stride} max {max} records {arguments:#x} count {count:x?}"
            ),
        };
    }
    text
}

/// The addresses a dispatch names (as `memory::ready` takes them).
fn addresses(args: &[(usize, Arg)], out: &mut Vec<u64>) {
    for (_, a) in args {
        match a {
            Arg::View(a) if *a != 0 => out.push(*a),
            Arg::Constants(c) => {
                for (i, &v) in c.iter().enumerate() {
                    if let Some(&high) = c.get(i + 1)
                        && (1..=0xFF).contains(&high)
                        && v >= 0x1_0000
                    {
                        out.push(u64::from(v) | u64::from(high) << 32);
                    }
                    if v >= 0x0100_0000 {
                        out.push(u64::from(v) << 8);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Title memory read on demand in 64 KiB pieces, each once a present.
#[derive(Default)]
struct Reader {
    pieces: HashMap<u64, Option<Box<[u8]>>>,
}

const PIECE: u64 = 64 << 10;

impl Reader {
    fn piece(&mut self, n: u64) -> Option<&[u8]> {
        self.pieces
            .entry(n)
            .or_insert_with(|| {
                let mut b = vec![0u8; PIECE as usize].into_boxed_slice();
                crate::host::read_into((n * PIECE) as *const u8, &mut b).then_some(b)
            })
            .as_deref()
    }

    /// Dwords at `address` (false: a page of them is not there).
    fn read(&mut self, address: u64, out: &mut [u32]) -> bool {
        if !address.is_multiple_of(4) || address < PIECE {
            return false;
        }
        let mut at = address;
        for w in out.iter_mut() {
            let (n, o) = (at / PIECE, (at % PIECE) as usize);
            let Some(p) = self.piece(n) else { return false };
            *w = u32::from_le_bytes(p[o..o + 4].try_into().expect("4 bytes"));
            at += 4;
        }
        true
    }
}

/// How far a structure at `address` may reach: to the end of the title
/// buffer holding it, [`WINDOW`] at most.
fn reach(address: u64) -> std::ops::Range<u64> {
    let window = address.saturating_add(WINDOW);
    let end = match crate::shadow::extent(address) {
        Some((start, len)) if start + len > address => (start + len).min(window),
        _ => window,
    };
    address..end
}

/// Looks for a structure at `address` (with the root `root_hint` first, if
/// given); keeps and logs what it finds, and returns its base.
fn probe(
    s: &mut State,
    r: &mut Reader,
    address: u64,
    frame: u64,
    root_hint: Option<u64>,
) -> Option<u64> {
    s.probed.insert(address, frame);
    let range = reach(address);
    let mut read = |a: u64, w: &mut [u32]| r.read(a, w);
    let found = root_hint
        .and_then(|root| {
            let decoded =
                decode::decode(&mut read, address, root, range.clone(), Limits::default()).ok()?;
            (decoded.loose * 100 <= decoded.nodes()).then_some(Found {
                base: address,
                root,
                decoded,
            })
        })
        .or_else(|| decode::find(&mut read, address, range.clone(), Limits::default()));
    let Some(found) = found else {
        s.refused += 1;
        return None;
    };
    let base = found.base;
    s.at.insert(address, base);
    let mut header = [0u32; 8];
    let header = if read(base, &mut header) {
        format!("{header:08x?}")
    } else {
        "unreadable".into()
    };
    keep(s, found, address, frame, &header);
    Some(base)
}

/// Keeps a found structure (new, or changed since it was last read).
fn keep(s: &mut State, found: Found, address: u64, frame: u64, header: &str) {
    let Found {
        base,
        root,
        decoded,
    } = found;
    let hash = decoded.content_hash();
    let level = if decoded.instances.is_empty() {
        Level::Bottom
    } else {
        Level::Top
    };
    let old = s.titles.get(&base).map(|t| t.hash);
    if old == Some(hash) {
        if let Some(t) = s.titles.get_mut(&base) {
            t.checked = frame;
        }
        return;
    }
    let agree = decoded.instances.iter().filter(|i| i.agrees()).count();
    let bounds = decoded.bounds();
    let fmt_box = |b: Option<[f32; 6]>| b.map_or("-".to_owned(), |b| format!("{b:?}"));
    // The leaves' bounds against the root's box: equal for a structure
    // built over exactly these triangles (give or take a 16-bit box's
    // rounding); a root box much bigger says leaves were not reached.
    let spread = match (bounds, decoded.root_box) {
        (Some(b), Some(r)) => (0..6).map(|k| (b[k] - r[k]).abs()).fold(0f32, f32::max),
        _ => f32::NAN,
    };
    if s.found_logged < FOUND_LOGGED {
        s.found_logged += 1;
        tracing::info!(
            address = format_args!("{address:#x}"),
            base = format_args!("{base:#x}"),
            root = format_args!("{root:#x}"),
            level = ?level,
            changed = old.is_some(),
            triangles = decoded.leaves.len(),
            instances = decoded.instances.len(),
            instances_agree = agree,
            procedural = decoded.procedural,
            boxes16 = decoded.boxes16,
            boxes32 = decoded.boxes32,
            depth = decoded.depth,
            loose = decoded.loose,
            bounds = %fmt_box(bounds),
            root_box = %fmt_box(decoded.root_box),
            bounds_vs_root_box = spread,
            header,
            "title ray-tracing structure found in title memory (RT-HW-1)"
        );
    }
    let t = Title {
        level,
        root,
        hash,
        checked: frame,
        leaves: decoded.leaves.len(),
        instances: decoded.instances.len(),
        nodes: decoded.instances.clone(),
        dirty: level == Level::Top,
        pending: (level == Level::Bottom).then_some(decoded),
        host: None,
        primitives: Vec::new(),
        bottoms: Vec::new(),
    };
    if let Some(old) = s.titles.insert(base, t)
        && let Some(h) = old.host
    {
        s.host_bytes = s.host_bytes.saturating_sub(h.size);
        s.late.push((frame, h.result));
        if old.level == Level::Bottom {
            mark_tops_over(s, &[base]);
        }
    }
}

/// The top levels with a host instance of one of `bottoms` are due again.
fn mark_tops_over(s: &mut State, bottoms: &[u64]) {
    for t in s.titles.values_mut() {
        if t.level == Level::Top && t.bottoms.iter().any(|b| bottoms.contains(b)) {
            t.dirty = true;
        }
    }
}

/// At each present (`frame` just presented): what the frame's builder
/// dispatches named is looked at, host structures are built, and now and
/// then a summary is logged (see the module).
pub(crate) fn frame_end(frame: u64) {
    if !super::requested() {
        return;
    }
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let dispatches = std::mem::take(&mut s.dispatches);
    let mut reader = Reader::default();
    let mut named = Vec::new();
    for d in &dispatches {
        addresses(&d.args, &mut named);
    }
    if !dispatches.is_empty()
        && (s.frames_written < FRAMES_WRITTEN || frame.is_multiple_of(FRAME_EVERY))
        && let Some(dir) = capture_dir()
    {
        s.frames_written += 1;
        let path = dir.join(format!("frame-{frame}-builder.txt"));
        if let Err(e) = std::fs::write(&path, frame_text(frame, &dispatches, &mut reader)) {
            tracing::warn!(path = %path.display(), error = %e, "ray-tracing capture: frame not written");
        }
    }
    // New addresses (and ones refused long ago) first, then structures
    // found earlier, read again.
    let seen: HashSet<u64> = named.iter().copied().collect();
    let mut probes = 0;
    let mut asked = HashSet::new();
    for &a in &named {
        if probes >= PROBES_PER_FRAME {
            break;
        }
        if !asked.insert(a)
            || s.at.contains_key(&a)
            || s.probed.get(&a).is_some_and(|&f| frame < f + REPROBE)
        {
            continue;
        }
        probes += 1;
        probe(s, &mut reader, a, frame, None);
    }
    let due: Vec<(u64, u64)> =
        s.at.iter()
            .filter(|(a, base)| {
                seen.contains(*a)
                    && s.probed.get(*a) != Some(&frame)
                    && s.titles
                        .get(*base)
                        .is_some_and(|t| frame >= t.checked + RECHECK)
            })
            .map(|(&a, &b)| (a, b))
            .take(PROBES_PER_FRAME)
            .collect();
    for (a, base) in due {
        s.probed.insert(a, frame);
        let root = s.titles.get(&base).map(|t| t.root);
        let mut read = |x: u64, w: &mut [u32]| reader.read(x, w);
        let again = root.and_then(|root| {
            let d = decode::decode(&mut read, base, root, reach(base), Limits::default()).ok()?;
            (d.loose * 100 <= d.nodes()).then_some((root, d))
        });
        match again {
            Some((root, decoded)) => keep(
                s,
                Found {
                    base,
                    root,
                    decoded,
                },
                a,
                frame,
                "-",
            ),
            // Gone or torn: looked for anew next time.
            None => {
                s.at.remove(&a);
            }
        }
    }
    // The bottom levels the top levels name.
    let wanted: Vec<(u64, u64)> = s
        .titles
        .values()
        .filter(|t| t.dirty)
        .flat_map(|t| t.nodes.iter().map(|i| (i.structure(), i.root())))
        .collect();
    for (bottom, root) in wanted {
        if probes >= 4 * PROBES_PER_FRAME {
            break;
        }
        if bottom == 0
            || s.at.contains_key(&bottom)
            || s.titles.contains_key(&bottom)
            || s.probed.get(&bottom).is_some_and(|&f| frame < f + REPROBE)
        {
            continue;
        }
        probes += 1;
        probe(s, &mut reader, bottom, frame, Some(root));
    }
    drop(reader);
    let jobs = if super::enabled() {
        jobs(s)
    } else {
        Jobs::default()
    };
    if !jobs.is_empty() {
        // Built without the lock: title threads record builder dispatches
        // meanwhile.
        drop(guard);
        let made = build(jobs);
        guard = state();
        let Some(s) = guard.as_mut() else { return };
        install(s, made, frame);
    }
    let Some(s) = guard.as_mut() else { return };
    // What was let go of LATE presents ago is retired.
    let (old, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut s.late)
        .into_iter()
        .partition(|(at, _)| frame >= at + LATE);
    s.late = keep;
    for (_, r) in old {
        crate::host::retire(r);
    }
    // The scene the walks search, again when what it is built from was.
    if super::enabled()
        && let Some(plan) = scene_plan(s)
    {
        drop(guard);
        let made = build_scene(&plan);
        guard = state();
        let Some(s) = guard.as_mut() else { return };
        install_scene(s, &plan, made, frame);
    }
    let Some(s) = guard.as_mut() else { return };
    if frame.is_multiple_of(SUMMARY_EVERY) {
        let (bottoms, tops) = s.titles.values().fold((0, 0), |(b, t), x| match x.level {
            Level::Bottom => (b + 1, t),
            Level::Top => (b, t + 1),
        });
        let triangles: usize = s.titles.values().map(|t| t.leaves).sum();
        let hosted = s.titles.values().filter(|t| t.host.is_some()).count();
        tracing::info!(
            frame,
            ran = s.counts[0],
            dropped = s.counts[1],
            programs = s.programs.len(),
            addresses = s.probed.len(),
            refused = s.refused,
            bottoms,
            tops,
            triangles,
            hosted,
            host_bytes = s.host_bytes,
            built = s.built,
            "ray-tracing capture (RT-HW-1): builder dispatches since the last line, title structures found, host structures"
        );
        s.counts = [0, 0];
    }
}

/// Host builds due at a present.
#[derive(Default)]
struct Jobs {
    /// (base, triangles).
    bottoms: Vec<(u64, Decoded)>,
    /// (base, per instance node: the node and its bottom level's base).
    tops: Vec<(u64, Vec<(InstanceNode, u64)>)>,
    /// Host addresses of bottom levels built before, by base.
    hosted: HashMap<u64, u64>,
}

impl Jobs {
    fn is_empty(&self) -> bool {
        self.bottoms.is_empty() && self.tops.is_empty()
    }
}

/// What was built: (base, structure, for a BLAS its side table, for a
/// TLAS the bottom levels of its host instances).
type Made = Vec<(u64, AccelerationStructure, Vec<(u64, u32)>, Vec<u64>)>;

/// Takes the builds that are due (see [`build`]).
fn jobs(s: &mut State) -> Jobs {
    let mut j = Jobs::default();
    if s.host_bytes >= HOST_BYTES {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                HOST_BYTES,
                "ray-tracing capture: host structures at their limit; no more are built"
            )
        });
        return j;
    }
    let mut bottoms: Vec<u64> = s
        .titles
        .iter()
        .filter(|(_, t)| t.level == Level::Bottom && t.due())
        .map(|(&b, _)| b)
        .collect();
    bottoms.sort_unstable();
    bottoms.truncate(BUILDS_PER_FRAME);
    for base in &bottoms {
        if let Some(d) = s.titles.get_mut(base).and_then(|t| t.pending.take()) {
            j.bottoms.push((*base, d));
        }
    }
    j.hosted = s
        .titles
        .iter()
        .filter_map(|(&b, t)| Some((b, t.host.as_ref()?.address())))
        .collect();
    let resolve = |a: u64| s.at.get(&a).copied().unwrap_or(a);
    let mut tops: Vec<u64> = s
        .titles
        .iter()
        .filter(|(_, t)| t.level == Level::Top && t.due())
        // Only once a bottom level under it has (or is getting) a host
        // structure.
        .filter(|(_, t)| {
            t.nodes.iter().any(|i| {
                let b = resolve(i.structure());
                j.hosted.contains_key(&b) || bottoms.contains(&b)
            })
        })
        .map(|(&b, _)| b)
        .collect();
    tops.sort_unstable();
    tops.truncate(BUILDS_PER_FRAME);
    for base in tops {
        let Some(t) = s.titles.get(&base) else {
            continue;
        };
        let nodes = t
            .nodes
            .iter()
            .map(|i| (*i, resolve(i.structure())))
            .collect();
        j.tops.push((base, nodes));
    }
    j
}

/// Builds `jobs`: bottom levels first, then the top levels over them, on a
/// list of their own, waited for.
fn build(jobs: Jobs) -> Made {
    let mut made: Made = Vec::new();
    let Some(host) = crate::host::host() else {
        return made;
    };
    let Ok(device) = host.device.cast::<ID3D12Device5>() else {
        return made;
    };
    let Ok(list) = host.new_list() else {
        return made;
    };
    let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return made;
    };
    let mut uploads = Vec::new();
    let mut addresses = jobs.hosted;
    for (base, d) in jobs.bottoms {
        let n = d.leaves.len();
        let bytes = (n * 36) as u64;
        let Some((buffer, data)) = host.upload_buffer(bytes) else {
            continue;
        };
        let floats: Vec<f32> = d
            .leaves
            .iter()
            .flat_map(|l| l.vertices.iter().flatten().copied())
            .collect();
        // SAFETY: a mapped upload buffer of `bytes`, written once.
        unsafe { std::ptr::copy_nonoverlapping(floats.as_ptr(), data.cast::<f32>(), floats.len()) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        uploads.push(buffer);
        match super::build_bottom(&device, &list4, &[Triangles::float3(gpu, 3 * n as u32, 12)]) {
            Ok(a) => {
                addresses.insert(base, a.address());
                let side = d.leaves.iter().map(|l| (l.pointer, l.id)).collect();
                made.push((base, a, side, Vec::new()));
            }
            Err(e) => tracing::warn!(
                base = format_args!("{base:#x}"),
                triangles = n,
                error = %e,
                "ray-tracing capture: host BLAS not built"
            ),
        }
    }
    for (base, nodes) in jobs.tops {
        let mut instances = Vec::new();
        let mut bottoms = Vec::new();
        for (i, bottom) in &nodes {
            let Some(&structure) = addresses.get(bottom) else {
                continue;
            };
            instances.push(Instance {
                transform: i.object_to_world(),
                id: i.instance_id(),
                mask: i.mask(),
                hit_group: i.hit_group(),
                // shortcut: the node's flags taken for D3D12's (culling,
                // front face, opaque); unchecked.
                flags: i.flags() & 0xf,
                structure,
            });
            bottoms.push(*bottom);
        }
        if instances.is_empty() {
            continue;
        }
        match super::build_top(&device, &list4, &instances) {
            Ok(a) => made.push((base, a, Vec::new(), bottoms)),
            Err(e) => {
                tracing::warn!(base = format_args!("{base:#x}"), error = %e, "ray-tracing capture: host TLAS not built")
            }
        }
    }
    list.close();
    host.execute(&[&list]);
    drop(uploads);
    for (_, a, _, _) in &mut made {
        a.release_build_buffers();
    }
    made
}

/// Keeps what [`build`] made; a top level over a bottom level built again
/// is due again (its instance named the old one).
fn install(s: &mut State, made: Made, frame: u64) {
    let mut rebuilt = Vec::new();
    for (base, a, side, bottoms) in made {
        // Read again and replaced while it was built: the new one builds.
        let Some(t) = s
            .titles
            .get_mut(&base)
            .filter(|t| t.host.is_some() || !t.due() || t.level == Level::Top)
        else {
            crate::host::retire(a.result);
            continue;
        };
        s.host_bytes += a.size;
        s.built += 1;
        if s.built <= u64::from(FOUND_LOGGED) {
            tracing::info!(
                base = format_args!("{base:#x}"),
                level = ?t.level,
                triangles = t.leaves,
                instances = t.instances,
                hosted_instances = bottoms.len(),
                bytes = a.size,
                host_bytes = s.host_bytes,
                "host ray-tracing structure built (RT-HW-1)"
            );
        }
        match t.level {
            Level::Bottom => t.primitives = side,
            Level::Top => {
                t.bottoms = bottoms;
                t.dirty = false;
            }
        }
        if let Some(old) = t.host.replace(a) {
            s.host_bytes = s.host_bytes.saturating_sub(old.size);
            s.late.push((frame, old.result));
            if t.level == Level::Bottom {
                rebuilt.push(base);
            }
        }
    }
    mark_tops_over(s, &rebuilt);
}

/// What the next scene is built from (RT-HW-3): the instances of its
/// TLAS and its node table (two dwords an entry, see
/// `victory_shader::emit::SLOT_SCENE_NODES`).
struct ScenePlan {
    base: u64,
    level: Level,
    instances: Vec<Instance>,
    table: Vec<u32>,
    zero_masks: usize,
}

/// `VICTORY_RT_SCENE`: which title structure the walks search. Unset or
/// `auto`: the top level with the most host instances, else the bottom
/// level with the most triangles; a hex base address (as the
/// `title ray-tracing structure found` lines give it): that one; `off`:
/// none (the empty scene, every ray misses: RT-HW-2 alone).
fn scene_choice() -> Option<Option<u64>> {
    static CHOICE: std::sync::OnceLock<Option<Option<u64>>> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| parse_scene_choice(&std::env::var("VICTORY_RT_SCENE").unwrap_or_default()))
}

/// See [`scene_choice`]: `None` off, `Some(None)` auto, `Some(Some(base))`.
fn parse_scene_choice(v: &str) -> Option<Option<u64>> {
    let v = v.trim();
    match v {
        "" | "auto" => Some(None),
        "off" | "0" => None,
        _ => match u64::from_str_radix(v.trim_start_matches("0x"), 16) {
            Ok(base) => Some(Some(base)),
            Err(_) => {
                tracing::warn!(value = v, "VICTORY_RT_SCENE is not auto, off or a hex address: auto");
                Some(None)
            }
        },
    }
}

/// The node table entries of a BLAS's side table: per primitive the
/// pointer as a box node names it (its low dword), then a zero dword.
fn table_entries(side: &[(u64, u32)]) -> impl Iterator<Item = u32> + '_ {
    side.iter().flat_map(|&(pointer, _)| [pointer as u32, 0])
}

/// The scene due, if the title structure it is chosen from, or any host
/// structure, was built since it was last tried (see [`scene_choice`]).
fn scene_plan(s: &mut State) -> Option<ScenePlan> {
    let choice = scene_choice()?;
    let hosted = |t: &Title, level| t.level == level && t.host.is_some();
    let base = match choice {
        Some(b) => s.at.get(&b).copied().unwrap_or(b),
        None => s
            .titles
            .iter()
            .filter(|(_, t)| hosted(t, Level::Top) && !t.bottoms.is_empty())
            .max_by_key(|&(&b, t)| (t.bottoms.len(), b))
            .or_else(|| {
                s.titles
                    .iter()
                    .filter(|(_, t)| hosted(t, Level::Bottom))
                    .max_by_key(|&(&b, t)| (t.leaves, b))
            })
            .map(|(&b, _)| b)?,
    };
    let key = (base, s.built);
    if s.scene_tried == Some(key) {
        return None;
    }
    s.scene_tried = Some(key);
    let t = s.titles.get(&base).filter(|t| t.host.is_some())?;
    let mut table = Vec::new();
    let mut instances = Vec::new();
    let mut zero_masks = 0;
    match t.level {
        Level::Bottom => {
            let host = t.host.as_ref()?;
            if t.primitives.len() > SCENE_ENTRIES {
                return None;
            }
            table.extend(table_entries(&t.primitives));
            instances.push(Instance::new(host.address(), 0));
        }
        Level::Top => {
            let mut offsets: HashMap<u64, u32> = HashMap::new();
            for node in &t.nodes {
                let bottom = s.at.get(&node.structure()).copied().unwrap_or(node.structure());
                let Some(b) = s.titles.get(&bottom).filter(|b| b.level == Level::Bottom) else {
                    continue;
                };
                let Some(host) = b.host.as_ref() else {
                    continue;
                };
                let id = match offsets.get(&bottom) {
                    Some(&id) => id,
                    None => {
                        if table.len() / 2 + b.primitives.len() > SCENE_ENTRIES {
                            continue;
                        }
                        let id = (table.len() / 2) as u32;
                        table.extend(table_entries(&b.primitives));
                        offsets.insert(bottom, id);
                        id
                    }
                };
                zero_masks += usize::from(node.mask() == 0);
                instances.push(Instance {
                    transform: node.object_to_world(),
                    // The node table entry of the BLAS's primitive 0: the
                    // walks read entry instance id + primitive index.
                    id,
                    // The title's mask: the walks ask with 0xff.
                    mask: node.mask(),
                    hit_group: 0,
                    // No flags: the node test's face is the winding as the
                    // ray sees it, D3D12's default; the title's own
                    // culling is its loop's, on the results.
                    flags: 0,
                    structure: host.address(),
                });
            }
        }
    }
    if instances.is_empty() {
        return None;
    }
    Some(ScenePlan {
        base,
        level: t.level,
        instances,
        table,
        zero_masks,
    })
}

/// Builds `plan`'s TLAS over the host BLASes it names, and its node table,
/// on a list of our own, waited for.
fn build_scene(plan: &ScenePlan) -> Option<SceneBuilt> {
    let host = crate::host::host()?;
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let bytes = plan.table.len().max(2) * 4;
    let nodes = super::buffer(
        &device,
        (bytes as u64).next_multiple_of(256),
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )
    .inspect_err(|e| tracing::warn!(error = %e, "ray-tracing scene: no node table"))
    .ok()?;
    let mut at = std::ptr::null_mut();
    // SAFETY: a mapped upload buffer of at least `bytes`, written once
    // before any list names it.
    unsafe {
        nodes.Map(0, None, Some(&mut at)).ok()?;
        std::ptr::write_bytes(at.cast::<u8>(), 0, bytes);
        std::ptr::copy_nonoverlapping(plan.table.as_ptr(), at.cast::<u32>(), plan.table.len());
        nodes.Unmap(0, None);
    }
    let list = host.new_list().ok()?;
    let list4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
    let tlas = super::build_top(&device, &list4, &plan.instances);
    list.close();
    host.execute(&[&list]);
    match tlas {
        Ok(mut tlas) => {
            tlas.release_build_buffers();
            Some(SceneBuilt { tlas, nodes })
        }
        Err(e) => {
            tracing::warn!(base = format_args!("{:#x}", plan.base), error = %e, "ray-tracing scene: TLAS not built");
            None
        }
    }
}

/// Puts `made` in as the scene the walks search; the one before is
/// retired [`LATE`] presents from now.
fn install_scene(s: &mut State, plan: &ScenePlan, made: Option<SceneBuilt>, frame: u64) {
    let Some(made) = made else { return };
    // SAFETY: a plain query on a live buffer.
    let nodes = unsafe { made.nodes.GetGPUVirtualAddress() };
    super::set_scene(Some(super::Scene {
        tlas: made.tlas.address(),
        nodes,
    }));
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < FOUND_LOGGED {
        tracing::info!(
            frame,
            base = format_args!("{:#x}", plan.base),
            level = ?plan.level,
            instances = plan.instances.len(),
            zero_masks = plan.zero_masks,
            entries = plan.table.len() / 2,
            bytes = made.tlas.size,
            "ray-tracing scene on the RT cores (RT-HW-3): the walks search this title structure from now on"
        );
    }
    if let Some(old) = s.scene.replace(made) {
        s.late.push((frame, old.tlas.result));
        s.late.push((frame, old.nodes));
    }
}

/// The host structure built for the title structure at `address` (its
/// base, or an address the builder was handed for it): its GPU address,
/// and for a BLAS the side table (title node pointer, id dword) per
/// primitive.
#[allow(dead_code)]
pub(crate) fn host_structure(address: u64) -> Option<(u64, Vec<(u64, u32)>)> {
    let guard = state();
    let s = guard.as_ref()?;
    let base = s.at.get(&address).copied().unwrap_or(address);
    let t = s.titles.get(&base)?;
    Some((t.host.as_ref()?.address(), t.primitives.clone()))
}

/// The capture folder's text for one frame's builder dispatches.
fn frame_text(frame: u64, dispatches: &[Dispatch], r: &mut Reader) -> String {
    let mut text = format!("frame {frame}: {} builder dispatches\n", dispatches.len());
    let mut named = Vec::new();
    for (n, d) in dispatches.iter().enumerate() {
        let [x, y, z] = d.groups;
        let _ = writeln!(
            text,
            "{n}: {} {x}x{y}x{z} ran={}{}",
            d.hash,
            d.ran,
            args_text(&d.args)
        );
        named.clear();
        addresses(&d.args, &mut named);
        // An indirect execution's first records (its group counts).
        named.extend(d.args.iter().filter_map(|(_, a)| match a {
            Arg::Indirect { arguments, .. } => Some(*arguments),
            _ => None,
        }));
        for &a in &named {
            let mut w = [0u32; 16];
            if r.read(a & !3, &mut w) {
                let _ = writeln!(text, "    {a:#x}: {w:08x?}");
            } else {
                let _ = writeln!(text, "    {a:#x}: unreadable");
            }
        }
    }
    text
}

/// A builder program's layout (where its root parameters arrive) and code.
fn listing(hash: &str, container: &[u8]) -> String {
    use victory_shader::{Container, FourCC};
    let mut text = format!("builder program {hash}\n");
    let Ok(c) = Container::parse(container) else {
        text.push_str("container does not parse\n");
        return text;
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        text.push_str("no DXIL part\n");
        return text;
    };
    let programs = match victory_shader::native_programs(part.data) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(text, "no native program: {e}");
            return text;
        }
    };
    for p in &programs {
        let _ = writeln!(
            text,
            "program {:?} wave64={} vgprs={} spilled={}",
            p.stage,
            p.wave64,
            p.vgprs,
            victory_shader::spill::is_spilled(p)
        );
        for e in &p.layout {
            let _ = writeln!(
                text,
                "  root slot {} {:?} user_data {} sgprs {} table_offset {} register {}",
                e.slot, e.root, e.user_data, e.sgprs, e.table_offset_dwords, e.base_register
            );
        }
        for u in &p.used {
            let _ = writeln!(text, "  uses {u:?}");
        }
        match victory_shader::gfx10::decode(&p.code) {
            Ok(code) => {
                for i in &code {
                    let words: Vec<_> = i.words().iter().map(|w| format!("{w:08X}")).collect();
                    let t = match i.name() {
                        Some(_) => i.text(p.wave64),
                        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
                    };
                    let _ = writeln!(text, "    {:06x}: {:<44} {t}", i.offset, words.join(" "));
                }
            }
            Err(e) => {
                let _ = writeln!(text, "  code does not decode: {e}");
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_taken_as_the_host_makes_them_ready() {
        let mut out = Vec::new();
        addresses(
            &[
                (0, Arg::View(0x12_3456_7800)),
                (1, Arg::View(0)),
                // A pair (low, then bits 32-39), and one in 256-byte units.
                (2, Arg::Constants(vec![0x4567_8000, 0x12, 7, 0x0123_4567])),
                (3, Arg::Table(0x99)),
            ],
            &mut out,
        );
        assert_eq!(
            out,
            [
                0x12_3456_7800,
                0x12_4567_8000,
                0x45_6780_0000,
                0x1_2345_6700
            ]
        );
    }

    #[test]
    fn the_capture_reader_refuses_what_it_cannot_read() {
        let mut r = Reader::default();
        let mut w = [0u32; 4];
        // Unaligned, and the first 64 KiB (never title memory).
        assert!(!r.read(0x1_0002, &mut w));
        assert!(!r.read(0x100, &mut w));
        // Our own memory reads as it is (a whole piece of it, inside it).
        let data: Vec<u32> = (0..(3 * PIECE / 4) as u32).collect();
        let at = data.as_ptr() as u64;
        let start = (at + 1).next_multiple_of(PIECE);
        assert!(start + PIECE <= at + 3 * PIECE);
        assert!(r.read(start, &mut w));
        let first = ((start - at) / 4) as u32;
        assert_eq!(w, [first, first + 1, first + 2, first + 3]);
    }

    #[test]
    fn the_scene_choice_reads_auto_off_and_a_base() {
        assert_eq!(parse_scene_choice(""), Some(None));
        assert_eq!(parse_scene_choice(" auto "), Some(None));
        assert_eq!(parse_scene_choice("off"), None);
        assert_eq!(parse_scene_choice("0"), None);
        assert_eq!(parse_scene_choice("0x12345000"), Some(Some(0x1234_5000)));
        assert_eq!(parse_scene_choice("abc000"), Some(Some(0xabc000)));
        assert_eq!(parse_scene_choice("nonsense"), Some(None));
    }

    #[test]
    fn the_node_table_holds_each_pointers_low_dword_then_zero() {
        // As the walks read it (walk_tests' table): entry n at byte 8n,
        // dword 0 the pointer as a box node names it.
        let side = [(0x1_0000_0105u64, 7u32), (0x2c, 9)];
        let t: Vec<u32> = table_entries(&side).collect();
        assert_eq!(t, [0x0000_0105, 0, 0x2c, 0]);
    }
}
