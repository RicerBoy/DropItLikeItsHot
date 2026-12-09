//! `larp precompile`: the title's pipelines made outside the game, before
//! play, as DILIH's `translate --cache --pipelines` did. Every pipeline of
//! the list earlier runs wrote (`super::created`) is translated and created
//! on every processor, its blob kept where the game loads it
//! (`super::blobs`, the host's own folder), the ones runs drew with
//! (`used-pipelines.txt`) first. What is cached already is passed over, so
//! a precompile cut short (Ctrl+C: entries are written whole or not at
//! all) goes on where it stopped. The game then holds at its menu only for
//! what is still missing (`super::make::listed`).
//!
//! The translations are those of the switches this process runs with: a
//! precompile with other `LARP_*` translator switches than the game's fills
//! a cache the game never reads (DILIH: AO180). The key it filled is said,
//! and kept in [`STAMP`] with larp's own build, the game's shader files
//! (their sizes and times), the blob folder (named by the adapter and the
//! driver's version) and the list's length, so `--if-needed` returns at
//! once when nothing changed, and goes through the list alone, without the
//! game's files, when only the list grew ([`need`]).
//!
//! A first install has no list, so only translations are made then: a
//! graphics pipeline needs the state a run lists. Compute pipelines from the
//! game's files were tried (a compute pipeline is its shader alone): of the
//! 52 compute programs `larp precompile` finds in shaders.rpf, the exe and
//! the DLLs, none is one of the 2,682 the title creates, so they were
//! compiled for nothing (up to 9 s each) and are not made.

use std::collections::HashSet;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::make::Pending;

/// Beside the list: what the last whole precompile was made for.
const STAMP: &str = "precompiled.txt";

/// Progress as lines on stdout (`progress <done>/<total> <phase> <seconds left>`)
/// in place of the console bar: for the launcher's window (`--progress`).
pub static PROGRESS_LINES: AtomicBool = AtomicBool::new(false);

/// Whether the last whole precompile made every listed pipeline's blob
/// (its stamp's `mode all`), not the used ones' alone. Read once.
pub(crate) fn covers_all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| {
        super::blobs::dir()
            .and_then(|dir| std::fs::read_to_string(dir.join(STAMP)).ok())
            .is_some_and(|stamp| stamp.lines().any(|l| l.trim() == "mode all"))
    })
}

/// What a precompile has to do, by the stamp of the last whole one.
#[derive(Debug, PartialEq, Eq)]
enum Need {
    Nothing,
    /// Only the list changed: its pipelines, without the game's files.
    Pipelines,
    /// The game's files translated, then the pipelines.
    All,
}

/// The stamp a precompile of these inputs writes when it ends: `counts` of
/// the listed, the used and the quad list's keys.
fn stamp(key: &str, larp: &str, files: &str, folder: &str, counts: [usize; 3], used_only: bool) -> String {
    let [listed, used, quad] = counts;
    format!(
        "translation {key}\nlarp {larp}\nfiles {files}\nblobs {folder}\nlisted {listed}\nused {used}\nquad {quad}\nmode {}\n",
        if used_only { "used" } else { "all" }
    )
}

/// What a pipeline draws to, for its quad mask variant ([`variant_targets`]):
/// whether it has a mesh stage, and its render targets' formats.
type Targets = (bool, Vec<i32>);

fn targets_of(shaders: &[(&'static str, String)], g: &super::host::GraphicsState) -> Targets {
    let n = (g.targets.NumRenderTargets as usize).min(8);
    (shaders.iter().any(|(stage, _)| *stage == "mesh"), g.targets.RTFormats[..n].iter().map(|f| f.0).collect())
}

/// The targets whose every pipeline gets its quad mask variant made, of the
/// listed pipelines' (`None`: compute) and whether a draw asked for a
/// variant of each: those of [`VARIANT_TARGETS_MIN`] or more asked-for
/// pipelines, and of one in a hundred of theirs or more. The title asks for
/// variants for the dithered fades of its world's materials: 359 of the 393
/// asked for so far draw to the G-buffer's six targets, 5 % of the 6,881
/// listed mesh pipelines that do; 18 to depth alone, 0.1 % of 16,470.
/// Of 154 variants new in three sessions, these and the used pipelines'
/// covered 151 (the used alone 68).
fn variant_targets<'a>(pipelines: impl Iterator<Item = (Option<&'a Targets>, bool)>) -> HashSet<Targets> {
    let mut seen: std::collections::HashMap<&Targets, [usize; 2]> = std::collections::HashMap::new();
    for (targets, asked) in pipelines {
        if let Some(t) = targets {
            let n = seen.entry(t).or_default();
            n[0] += 1;
            n[1] += usize::from(asked);
        }
    }
    seen.into_iter()
        .filter(|&(_, [all, asked])| asked >= VARIANT_TARGETS_MIN && asked * 100 >= all)
        .map(|(t, _)| t.clone())
        .collect()
}

const VARIANT_TARGETS_MIN: usize = 10;

/// What to do for stamp `new`, the last whole precompile's being `old`
/// (`None`: none yet, a first install). Without `if_needed`, everything.
/// One for every pipeline stands for one of the used ones and the compute.
fn need(old: Option<&str>, new: &str, if_needed: bool) -> Need {
    let Some(old) = old.filter(|_| if_needed) else { return Need::All };
    if old == new || old.replace("mode all", "mode used") == new {
        return Need::Nothing;
    }
    let inputs = |s: &str| -> Vec<String> {
        s.lines().filter(|l| !["listed ", "used ", "quad ", "mode "].iter().any(|p| l.starts_with(p))).map(str::to_owned).collect()
    };
    if inputs(old) == inputs(new) { Need::Pipelines } else { Need::All }
}

/// This larp.exe: its size and time (a larp update changes how pipelines
/// are made even where the translator's key stays).
fn larp_build() -> String {
    let m = std::env::current_exe().and_then(std::fs::metadata);
    m.map_or_else(
        |_| "unknown".to_owned(),
        |m| {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            format!("{} {t}", m.len())
        },
    )
}

/// How a precompile ended.
pub struct Done {
    /// Pipelines it went through; those compiled, and those passed over or
    /// loaded because their blob was there.
    pub pipelines: usize,
    pub compiled: u64,
    pub cached: u64,
    pub seconds: f64,
    /// Nothing to do (`--if-needed` and the stamp matched).
    pub up_to_date: bool,
}

/// The translator's key and the host's blob folder (made with the host
/// device, which both depend on); `None` without a host device or cache.
pub fn key() -> Option<(String, String)> {
    crate::host::host()?;
    let folder = super::blobs::folder()?;
    Some((crate::shader_cache::key_hex(), folder.file_name()?.to_string_lossy().into_owned()))
}

/// Translates the shader containers `containers` into the cache on `jobs`
/// threads, with a bar; how many translated.
pub fn translate(containers: &[Vec<u8>], jobs: usize) -> usize {
    let next = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let finished = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| bar("shaders", containers.len(), || next.load(Relaxed).min(containers.len()), &finished, String::new));
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    while let Some(c) = containers.get(next.fetch_add(1, Relaxed)) {
                        if crate::shader_cache::translate_into_cache(c) {
                            ok.fetch_add(1, Relaxed);
                        }
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| drop(w.join()));
        finished.store(true, Relaxed);
    });
    ok.into_inner()
}

/// Makes the listed pipelines on `jobs` threads: the used ones first
/// (compute before graphics, the slowest), then the rest, or with
/// `used_only` the used ones and every compute pipeline (what the game's
/// start holds for). With `if_needed`, nothing when the stamp says this
/// translator, larp, game files (`files`, their stamp), host folder and list
/// were done already. `containers` gives the game's shader containers, read
/// only when the translator, larp, the files or the host folder changed (or
/// without `if_needed`), are translated.
pub fn pipelines(
    used_only: bool,
    if_needed: bool,
    jobs: usize,
    files: &str,
    containers: impl FnOnce() -> Vec<Vec<u8>>,
) -> Result<Done, String> {
    let began = Instant::now();
    // Every entry written: a full writer queue (`LARP_BLOB_QUEUE_MB`) is waited on, not passed over.
    super::blobs::wait_for_room();
    let (key, folder) = key().ok_or("no host device or no cache folder")?;
    let dir = super::blobs::dir().ok_or("no cache folder")?;
    progress("list", 0, 0, 0.0);
    let list = super::created::list();
    let used = super::created::keys(super::created::USED);
    let with_variant = super::created::keys(super::created::QUAD);
    let stamp = stamp(&key, &larp_build(), files, &folder, [list.len(), used.len(), with_variant.len()], used_only);
    eprintln!("precompile: translation key {key}\nprecompile: blobs into {}", dir.join(&folder).display());
    let need = need(std::fs::read_to_string(dir.join(STAMP)).ok().as_deref(), &stamp, if_needed);
    if need == Need::Nothing {
        return Ok(Done { pipelines: 0, compiled: 0, cached: 0, seconds: 0.0, up_to_date: true });
    }
    if need == Need::All {
        let containers = containers();
        if !containers.is_empty() {
            eprintln!("precompile: {} shader containers in the game's files", containers.len());
            let ok = translate(&containers, jobs);
            eprintln!("precompile: {ok} of them translate");
        }
    } else {
        eprintln!("precompile: only the list grew; the game's files are as at the last precompile");
    }
    if list.is_empty() {
        eprintln!("precompile: no pipeline list yet (written by the first run of the game); only translations were made");
    }
    let order = ordered(&list, &used, used_only);
    let bytes = super::created::container_bytes();
    let mut stored = super::created::ListedShaders::new(&bytes);
    // The quad mask variants: every used graphics pipeline's (as the game's
    // start makes them), and those of the pipelines that draw to the targets
    // variants are asked for on ([`variant_targets`]). Only the variants a
    // draw of some run asked for had a blob before: in play the others were
    // compiled from scratch at their first ask, a mesh variant up to 14 s in
    // the driver, other pipelines' loads stalled behind it (2026-12-08).
    let keys: Vec<String> = list.iter().map(super::created::Listed::key).collect();
    let targets: Vec<Option<Targets>> = list.iter().map(|l| l.graphics().map(|g| targets_of(&l.shaders, &g))).collect();
    let wanted = variant_targets(targets.iter().zip(&keys).map(|(t, k)| (t.as_ref(), with_variant.contains(k))));
    let mut todo: Vec<Arc<Pending>> = Vec::new();
    let mut variants = 0usize;
    for &i in &order {
        let l = &list[i];
        let shaders: Option<Vec<_>> = l.shaders.iter().map(|(stage, hash)| stored.resolve(stage, hash)).collect();
        let Some(shaders) = shaders else { continue };
        let p = Arc::new(Pending::new(shaders, l.graphics()));
        let key = &keys[i];
        if p.graphics.is_some()
            && (used.contains(key) || with_variant.contains(key) || targets[i].as_ref().is_some_and(|t| wanted.contains(t)))
        {
            todo.push(Arc::new(Pending::quad_of(&p)));
            variants += 1;
        }
        todo.push(p);
    }
    eprintln!("precompile: {variants} of them quad mask variants ({} asked for in runs so far)", with_variant.len());
    drop(stored);
    drop(bytes);
    let [made0, loaded0, passed0] = counts();
    let next = AtomicUsize::new(0);
    let finished = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            bar("pipelines", todo.len(), || next.load(Relaxed).min(todo.len()), &finished, || {
                let [m, l, p] = counts();
                format!("  compiled {}, from cache {}", m - made0, l - loaded0 + p - passed0)
            })
        });
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    while let Some(p) = todo.get(next.fetch_add(1, Relaxed)) {
                        p.make();
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| drop(w.join()));
        finished.store(true, Relaxed);
    });
    super::blobs::flush();
    let [made, loaded, passed] = counts();
    if let Err(e) = std::fs::write(dir.join(STAMP), stamp) {
        eprintln!("precompile: {STAMP} not written: {e}");
    }
    Ok(Done {
        pipelines: todo.len(),
        compiled: made - made0,
        cached: loaded - loaded0 + passed - passed0,
        seconds: began.elapsed().as_secs_f64(),
        up_to_date: false,
    })
}

/// Compiled, loaded from a blob, and passed over for a blob on disk.
fn counts() -> [u64; 3] {
    use super::blobs::{LOADED, MADE, PASSED_OVER};
    [MADE.load(Relaxed), LOADED.load(Relaxed), PASSED_OVER.load(Relaxed)]
}

/// The order the list is made in: the used ones (compute first), then the
/// other compute pipelines, then the other graphics pipelines; with
/// `used_only` the used ones and every compute pipeline.
fn ordered(list: &[super::created::Listed], used: &HashSet<String>, used_only: bool) -> Vec<usize> {
    let rank = |i: usize| {
        let compute = list[i].shaders.iter().all(|(stage, _)| *stage == "compute");
        match (used.contains(&list[i].key()), compute) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    };
    let mut order: Vec<(u8, usize)> = (0..list.len()).map(|i| (rank(i), i)).filter(|&(r, _)| !used_only || r < 3).collect();
    order.sort_by_key(|&(r, i)| (r, i));
    order.into_iter().map(|(_, i)| i).collect()
}

/// A bar on the console, every half second until `finished`: `what`,
/// done of `total`, the rate, the time left at that rate, and `extra`; or
/// with [`PROGRESS_LINES`] a progress line.
fn bar(what: &str, total: usize, done: impl Fn() -> usize, finished: &AtomicBool, extra: impl Fn() -> String) {
    let began = Instant::now();
    let lines = PROGRESS_LINES.load(Relaxed);
    loop {
        let end = finished.load(Relaxed);
        let n = if end { total } else { done() };
        let secs = began.elapsed().as_secs_f64().max(0.001);
        let rate = n as f64 / secs;
        let left = if rate > 0.0 { (total - n) as f64 / rate } else { 0.0 };
        if lines {
            progress(what, n, total, left);
        } else {
            eprint!("\r{}", line(what, n, total, rate, left, &extra()));
            let _ = std::io::stderr().flush();
        }
        if end {
            if !lines {
                eprintln!();
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// A progress line on stdout, with [`PROGRESS_LINES`].
fn progress(what: &str, n: usize, total: usize, left: f64) {
    if PROGRESS_LINES.load(Relaxed) {
        println!("{}", progress_line(what, n, total, left));
    }
}

/// `progress <done>/<total> <phase> <whole seconds left>`: the phase is
/// `list` (reading the list, no count yet), `shaders` or `pipelines`.
fn progress_line(what: &str, n: usize, total: usize, left: f64) -> String {
    format!("progress {n}/{total} {what} {}", left.max(0.0).round() as u64)
}

fn line(what: &str, n: usize, total: usize, rate: f64, left: f64, extra: &str) -> String {
    const WIDTH: usize = 30;
    let filled = (n * WIDTH).checked_div(total).unwrap_or(WIDTH);
    let left = left as u64;
    format!(
        "{what:<9} [{}{}] {n}/{total}  {rate:.0}/s  ETA {}:{:02}:{:02}{extra}   ",
        "#".repeat(filled),
        ".".repeat(WIDTH - filled),
        left / 3600,
        left / 60 % 60,
        left % 60
    )
}

#[cfg(test)]
mod tests {
    use super::{Need, Targets, line, need, progress_line, stamp, variant_targets};

    #[test]
    fn the_progress_line_reads() {
        assert_eq!(progress_line("pipelines", 50, 200, 3725.4), "progress 50/200 pipelines 3725");
        assert_eq!(progress_line("list", 0, 0, -1.0), "progress 0/0 list 0");
    }

    #[test]
    fn the_stamp_says_what_is_stale() {
        let s = |k, l, f, b, listed, used, used_only| stamp(k, l, f, b, [listed, used, 5], used_only);
        let now = s("k1", "9 1", "f1", "blobs-windows-v1-a-d1", 100, 10, false);
        // First install: no stamp yet.
        assert_eq!(need(None, &now, true), Need::All);
        assert_eq!(need(Some(now.as_str()), &now, true), Need::Nothing);
        // The button (no --if-needed) does all.
        assert_eq!(need(Some(now.as_str()), &now, false), Need::All);
        // A larp update (the key, or larp.exe), a game update, other switches, a driver update.
        for other in [
            s("k2", "9 1", "f1", "blobs-windows-v1-a-d1", 100, 10, false),
            s("k1", "9 2", "f1", "blobs-windows-v1-a-d1", 100, 10, false),
            s("k1", "9 1", "f2", "blobs-windows-v1-a-d1", 100, 10, false),
            s("k1", "9 1", "f1", "blobs-windows-v1-a-d2", 100, 10, false),
        ] {
            assert_eq!(need(Some(now.as_str()), &other, true), Need::All, "{other}");
        }
        // New pipelines the last session listed or drew with: the list alone.
        assert_eq!(need(Some(now.as_str()), &s("k1", "9 1", "f1", "blobs-windows-v1-a-d1", 120, 10, false), true), Need::Pipelines);
        assert_eq!(need(Some(now.as_str()), &s("k1", "9 1", "f1", "blobs-windows-v1-a-d1", 100, 12, false), true), Need::Pipelines);
        // New quad mask variants asked for: the list alone; a stamp from before the variants were
        // widened (no quad line) too, once.
        assert_eq!(
            need(Some(now.as_str()), &stamp("k1", "9 1", "f1", "blobs-windows-v1-a-d1", [100, 10, 6], false), true),
            Need::Pipelines
        );
        assert_eq!(need(Some(now.replace("quad 5\n", "").as_str()), &now, true), Need::Pipelines);
        // All made stands for the used ones; not the other way.
        let used = s("k1", "9 1", "f1", "blobs-windows-v1-a-d1", 100, 10, true);
        assert_eq!(need(Some(now.as_str()), &used, true), Need::Nothing);
        assert_eq!(need(Some(used.as_str()), &now, true), Need::Pipelines);
        // A stamp of the earlier format (no larp, no files line).
        assert_eq!(need(Some("translation k1\nblobs blobs-windows-v1-a-d1\nlisted 100\nused 10\nmode all\n"), &now, true), Need::All);
    }

    #[test]
    fn variants_go_to_the_targets_they_are_asked_on() {
        let gbuffer = (true, vec![29, 28, 28, 28, 34, 28]);
        let depth = (true, vec![]);
        let menu = (false, vec![28]);
        // 12 of 200 G-buffer pipelines asked for (6 %); 12 of 2,000 depth-only ones (0.6 %); 3 of 3 menu ones (under 10).
        let mut all: Vec<(Option<&Targets>, bool)> = Vec::new();
        all.extend((0..200).map(|i| (Some(&gbuffer), i < 12)));
        all.extend((0..2000).map(|i| (Some(&depth), i < 12)));
        all.extend((0..3).map(|_| (Some(&menu), true)));
        all.extend((0..50).map(|_| (None, false)));
        let wanted = variant_targets(all.into_iter());
        assert_eq!(wanted.len(), 1);
        assert!(wanted.contains(&gbuffer));
    }

    #[test]
    fn the_bar_reads() {
        assert_eq!(
            line("pipelines", 50, 200, 12.4, 3725.0, ", x"),
            "pipelines [#######.......................] 50/200  12/s  ETA 1:02:05, x   "
        );
        assert!(line("shaders", 0, 0, 0.0, 0.0, "").contains("[##############################] 0/0"));
    }
}
