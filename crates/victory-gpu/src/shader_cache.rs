//! Offline warm-up and title execution share the same shader cache. A key
//! includes the console container, translator sources and configuration,
//! and the host wave width and descriptor-heap limit used by the emitter.
//! Translated DXIL and deterministic unsupported results are persisted.
//! The key also holds the switches that change the translation (including
//! `VICTORY_DXIL_VALIDATE`) and `CACHE_SCHEMA_VERSION`; the container is
//! the DXBC's declared extent, without the title's allocation padding.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and the schema version bumped.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType, ShaderError};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) -> bool {
    match Cache::open(dir) {
        Ok(cache) => CACHE.set(cache).is_ok(),
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            false
        }
    }
}

/// Select the same hardware and shader capabilities that a title run uses.
pub fn prepare_host() -> bool {
    if crate::host::host().is_none() {
        return false;
    }
    crate::descriptor::host::probe_view_limit();
    true
}

/// The result of looking up or translating one console shader.
pub enum PrecompileOutcome {
    Cached,
    Translated,
    CachedRefusal,
    Refused,
}

/// Fills the runtime shader cache and reports whether the entry was already there.
pub fn precompile_shader(container: &[u8]) -> Result<PrecompileOutcome, String> {
    let cache = CACHE.get().ok_or("no shader cache")?;
    let (result, status) = lookup(cache, container);
    log_walks(container);
    match (result, status) {
        (_, CacheStatus::Failed(error)) => Err(error),
        (Ok(_), CacheStatus::Hit) => Ok(PrecompileOutcome::Cached),
        (Ok(_), CacheStatus::Stored) => Ok(PrecompileOutcome::Translated),
        (Err(_), CacheStatus::Hit) => Ok(PrecompileOutcome::CachedRefusal),
        (Err(_), _) => Ok(PrecompileOutcome::Refused),
        (Ok(_), CacheStatus::Unstored) => Err("translation was not stored".into()),
    }
}

/// Successful shader translations found on disk and generated since startup.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation besides the container and the host limits: the translator
/// that made it and the settings it ran with. The translator is named by the BLAKE3 of the
/// sources and build inputs of `victory-shader` (`victory_shader::SOURCE_HASH`, made by its
/// `build.rs`) and by [`CACHE_SCHEMA_VERSION`], not by the whole executable: a rebuild that
/// leaves the translator alone serves the translations an earlier build (or the offline
/// warm-up) cached, and one that changes it translates again. Run with
/// `VICTORY_SHADER_CACHE_KEY=exe` for the BLAKE3 of the executable instead.
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let translator = if std::env::var_os("VICTORY_SHADER_CACHE_KEY").is_some_and(|v| v == "exe")
        {
            std::env::current_exe().and_then(std::fs::read)
        } else {
            Ok([
                &CACHE_SCHEMA_VERSION.to_le_bytes()[..],
                victory_shader::SOURCE_HASH.as_bytes(),
            ]
            .concat())
        };
        match translator {
            Ok(translator) => {
                let switches = [
                    "VICTORY_WAVE_WIDE",
                    "VICTORY_WAVE_DEEP_SKIPS",
                    "VICTORY_WAVE_OWN_BITS",
                    "VICTORY_F16_NEAREST",
                    "VICTORY_RT_EMULATE",
                    // Stores mark their pages (`victory_shader::emit::dirty_marks`).
                    "VICTORY_DIRTY_BITMAP",
                    "VICTORY_RT_HW",
                ]
                .map(|name| (name, std::env::var_os(name)));
                key(
                    &translator,
                    limit,
                    victory_shader::emit::group_sync(),
                    &switches,
                    victory_shader::emit::shader_opt(),
                    victory_shader::emit::portable_heap(),
                )
            }
            Err(e) => {
                // Without it no entry can be trusted: a fresh key per run.
                tracing::warn!(error = %e, "cannot read our executable; shader cache unused");
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                *blake3::hash(&now.as_nanos().to_le_bytes()).as_bytes()
            }
        }
    })
}

/// Serialization schema version of [`encode`] / [`decode`]: bump it whenever [`HostShader`]'s
/// on-disk format changes (the sources hash covers the translator, not this file).
const CACHE_SCHEMA_VERSION: u32 = 1;

/// The key of a translation's context: the translator's identity and the settings that
/// change what it makes.
fn key(
    translator: &[u8],
    limit: u32,
    group_sync: u8,
    switches: &[(&str, Option<std::ffi::OsString>)],
    shader_opt: u32,
    portable_heap: bool,
) -> [u8; 32] {
    let mut bytes = translator.to_vec();
    bytes.extend_from_slice(&limit.to_le_bytes());
    bytes.push(group_sync);
    for (name, value) in switches {
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(b'=');
        if let Some(value) = value {
            bytes.extend_from_slice(value.as_encoded_bytes());
        }
        bytes.push(0);
    }
    bytes.extend_from_slice(&shader_opt.to_le_bytes());
    if portable_heap {
        bytes.extend_from_slice(b"portable-heap");
    }
    *blake3::hash(&bytes).as_bytes()
}

/// The switches read per translation that change what it makes or whether
/// it is accepted (`VICTORY_DXIL_VALIDATE` refuses what the validator rejects).
fn options() -> Vec<(&'static str, Option<String>)> {
    [
        "VICTORY_WAVE_LOCAL",
        "VICTORY_STRICT_JOINS",
        "VICTORY_MESH_OUTPUT_STRICT",
        "VICTORY_REF_VS",
        "VICTORY_REF_PS",
        "VICTORY_DXIL_VALIDATE",
        // (Not here: the forms ported from ScarlettPort, `VICTORY_SCARLETT_FORMS`
        // and its `_NOT`/`_ONLY` lists (#33), and the deep-skips lists: each
        // program's own decisions are in its key, [`current_key`].)
    ]
    .into_iter()
    .map(|name| (name, std::env::var(name).ok()))
    .collect()
}

/// Full cache key of a translation context for these host limits ([`lookup`], [`is_cached`]),
/// for the program being translated on this thread ([`as_program`]): with its own
/// decisions (`victory_shader::emit::program_choices`: deep skips, the ScarlettPort
/// families), so that a per-program list translates again only the programs it changes.
fn current_key(limits: [u32; 2]) -> [u8; 32] {
    let context = target_key(build(), limits, &options());
    let choices = victory_shader::emit::program_choices();
    *blake3::Hasher::new()
        .update(&context)
        .update(b"program-choices")
        .update(&choices)
        .finalize()
        .as_bytes()
}

/// Runs `f` as the translation of `container` (as the title passes it, or as the
/// warm-up finds it): named by the hash the log names it by for the per-program
/// switches, unless the caller named it already (`victory_shader::emit::for_program`).
fn as_program<T>(container: &[u8], f: impl FnOnce() -> T) -> T {
    if victory_shader::emit::current_program().is_some() {
        return f();
    }
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    victory_shader::emit::for_program(&hash, f)
}

/// Whether the translation of `container` (or its refusal) is in the cache already
/// (nothing is read or translated: the entry's file is looked for).
pub(crate) fn is_cached(container: &[u8]) -> bool {
    CACHE.get().is_some_and(|cache| {
        as_program(container, || {
            has_entry(
                cache,
                &current_key(victory_shader::emit::translation_limits()),
                canonical_container(container),
            )
        })
    })
}

/// Whether `cache` holds the result for `container` made in context `key`.
fn has_entry(cache: &Cache, key: &[u8; 32], container: &[u8]) -> bool {
    cache.path_for(&shader_key(key, container)).exists()
}

/// Uses an in-memory translation when the disk cache cannot be written, also
/// returning the disk cache key when the entry is stored in [`CACHE`] (so the
/// caller can evict `dxil` after PSO creation and reload it via [`load_dxil`]
/// if another pipeline later shares the shader).
pub(crate) fn host_shader_cached(container: &[u8]) -> Result<(HostShader, Option<CacheKey>), String> {
    if let Some(shader) = stand_in(container) {
        return Ok((shader, None));
    }
    let (result, status, cache_key) = match CACHE.get() {
        Some(cache) => lookup_with_key(cache, container),
        None => (
            translate(canonical_container(container)).map_err(|e| e.to_string()),
            CacheStatus::Unstored,
            None,
        ),
    };
    log_walks(container);
    if let CacheStatus::Failed(error) = &status {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| tracing::warn!(%error, "shader cache unavailable for an entry"));
    }
    if result.is_ok() {
        let counter = if status == CacheStatus::Hit {
            &HITS
        } else {
            &MISSES
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    result.map(|shader| (shader, cache_key))
}

/// Reloads translated DXIL bytecode from the on-disk shader cache for `key`.
pub(crate) fn load_dxil(key: &CacheKey) -> Option<Vec<u8>> {
    load_dxil_from(CACHE.get()?, key)
}

fn load_dxil_from(cache: &Cache, key: &CacheKey) -> Option<Vec<u8>> {
    let bytes = std::fs::read(cache.path_for(key)).ok()?;
    match decode_record(&bytes)? {
        Ok(shader) => Some(shader.dxil),
        Err(_) => None,
    }
}

/// With `VICTORY_RT_HW=1`: what the translation just made of `container`'s
/// ray-tracing node tests (RT-HW-2), one line per test, by the container's
/// hash as the pipeline log names it: the traversal loop answered on the
/// RT cores, or why the test stays ray tracing off. Only translations log
/// (a cached entry was logged when it was made: precompile to see them all).
fn log_walks(container: &[u8]) {
    let notes = victory_shader::emit::take_walk_notes();
    if notes.is_empty() {
        return;
    }
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    for (offset, walk) in notes {
        let offset = format_args!("{offset:#x}");
        match walk {
            Ok(walk) => tracing::info!(%hash, %offset, %walk, "ray-tracing walk on the RT cores"),
            Err(why) => tracing::info!(%hash, %offset, why, "ray-tracing walk not recognised: RT off"),
        }
    }
}

/// The stand-ins of `victory_shader::emit::stand_in` (#30), each on by
/// default (`=0` turns it off; off with ray tracing running unless `=1`;
/// see [`stand_in_on`]):
/// `VICTORY_AMBIENT_STUB` (the diffuse illumination's last pass writes
/// `VICTORY_AMBIENT_STUB_VALUE`, 0.1 grey by default) and
/// `VICTORY_SHADOWMASK_STUB` (the ray-traced distant shadows write
/// `VICTORY_SHADOWMASK_STUB_VALUE`, 1 = lit); each output in its own
/// encoding by slot (`VICTORY_AMBIENT_STUB_SLOTS="152=rgb9e5,208=mask,*=f"`
/// adds to the measured layout), for the containers in
/// `VICTORY_AMBIENT_STUB_HASHES` / `VICTORY_SHADOWMASK_STUB_HASHES` (the
/// title's by default, by the hash the pipeline log names). With ray
/// tracing off (#27) what those passes read never comes. Not cached: the
/// cache keys by container. From ScarlettPort (runtime/victory, GPL-3.0).
fn stand_in(container: &[u8]) -> Option<HostShader> {
    use victory_shader::emit::stand_in as s;
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    let kinds = [
        ("VICTORY_AMBIENT_STUB", s::AMBIENT_HASHES, s::AMBIENT_VALUE, s::ambient_slots(&hash)),
        ("VICTORY_SHADOWMASK_STUB", s::SHADOWMASK_HASHES, s::SHADOWMASK_VALUE, s::SHADOWMASK_SLOTS),
    ];
    for (name, hashes, value, defaults) in kinds {
        let rt_emulate = std::env::var("VICTORY_RT_EMULATE").ok();
        let rt_hw = victory_shader::emit::ray_queries();
        if !stand_in_on(std::env::var(name).ok().as_deref(), rt_emulate.as_deref(), rt_hw) {
            continue;
        }
        let listed = match std::env::var(format!("{name}_HASHES")) {
            Ok(v) => v
                .split(|c: char| c == ',' || c.is_whitespace())
                .any(|h| h.eq_ignore_ascii_case(&hash)),
            Err(_) => hashes.contains(&hash.as_str()),
        };
        if !listed {
            continue;
        }
        let value = std::env::var(format!("{name}_VALUE"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(value);
        let slots = std::env::var(format!("{name}_SLOTS")).unwrap_or_default();
        let plan = s::Plan::new(value).with_overrides(defaults).with_overrides(&slots);
        let made = s::storing_plan(canonical_container(container), plan)
            .map_err(|e| e.to_string())
            .and_then(|(mut shader, plan)| {
                validate_translation(&mut shader)?;
                Ok((shader, plan))
            });
        match made {
            Ok((shader, plan)) => {
                tracing::warn!(
                    %hash,
                    stand_in = name,
                    value,
                    outputs = ?plan.seen,
                    "pass replaced by a stand-in writing each output in its own encoding"
                );
                return Some(shader);
            }
            Err(error) => tracing::warn!(%hash, stand_in = name, %error, "stand-in does not translate"),
        }
    }
    None
}

/// Whether a stand-in switch is on: `1` turns it on, `0` (or anything else
/// set) off; unset, it is on unless ray tracing runs: emulated
/// (`VICTORY_RT_EMULATE=1`, #30) or on the RT cores (`rt_hw`:
/// `VICTORY_RT_HW=1` on a tier 1.1 GPU, #4), where what those passes read
/// does come and the stand-in would hide it.
fn stand_in_on(switch: Option<&str>, rt_emulate: Option<&str>, rt_hw: bool) -> bool {
    match switch.map(str::trim) {
        Some(v) => v == "1",
        None => rt_emulate.map(str::trim) != Some("1") && !rt_hw,
    }
}

/// Why a translation failed: the translator's refusal (an unsupported construct is
/// deterministic for the key, so it is cached) or the validator's (not cached: the
/// validator DLL found can differ between runs).
#[derive(Debug)]
enum Failure {
    Shader(ShaderError),
    Validation(String),
}

impl From<ShaderError> for Failure {
    fn from(e: ShaderError) -> Self {
        Failure::Shader(e)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::Shader(e) => e.fmt(f),
            Failure::Validation(e) => f.write_str(e),
        }
    }
}

impl Failure {
    fn persists(&self) -> bool {
        matches!(self, Failure::Shader(ShaderError::Unsupported { .. }))
    }
}

/// Translates and validates a container; `VICTORY_SHADER_FAILURE_DIR` keeps the
/// containers that fail.
fn translate(c: &[u8]) -> Result<HostShader, Failure> {
    let result = (|| {
        let mut shader = victory_shader::emit::translate(c)?;
        validate_translation(&mut shader).map_err(Failure::Validation)?;
        Ok(shader)
    })();
    if result.is_err() && let Some(dir) = std::env::var_os("VICTORY_SHADER_FAILURE_DIR") {
        let dir = std::path::PathBuf::from(dir);
        if std::fs::create_dir_all(&dir).is_ok() {
            let hash = blake3::hash(c).to_hex();
            let _ = std::fs::write(dir.join(format!("{}.cdxil", &hash[..16])), c);
        }
    }
    result
}

/// [`host_shader`] for a pipeline whose mesh and pixel shaders are
/// translated together with `link`: an entry of its own, keyed by the
/// link too.
pub(crate) fn host_shader_linked(
    container: &[u8],
    link: &victory_shader::emit::Link,
) -> Result<HostShader, String> {
    let translate_linked = |c: &[u8]| -> Result<HostShader, Failure> {
        let mut shader = victory_shader::emit::translate_linked(c, link)?;
        validate_translation(&mut shader).map_err(Failure::Validation)?;
        Ok(shader)
    };
    let container = canonical_container(container);
    let Some(cache) = CACHE.get() else {
        return translate_linked(container).map_err(|e| e.to_string());
    };
    let linked_build = *blake3::hash(&[&build()[..], b"link", &link.key()].concat()).as_bytes();
    let limits = victory_shader::emit::translation_limits;
    let opts = options();
    let mut last = None;
    for _ in 0..2 {
        let expected = limits();
        let ctx_key = target_key(&linked_build, expected, &opts);
        let translated = cached(cache, &ctx_key, container, translate_linked, || {
            limits() == expected
        });
        if limits() == expected {
            last = Some(translated);
            break;
        }
    }
    let (result, status) = last.unwrap_or_else(|| {
        let error = "host shader capabilities changed during translation".to_owned();
        (Err(error.clone()), CacheStatus::Failed(error))
    });
    if result.is_ok() {
        let counter = if status == CacheStatus::Hit { &HITS } else { &MISSES };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    result
}

/// The cache key: the build, the host limits that change the generated
/// code (wave width, view heap size: NVIDIA, AMD and software adapters
/// translate differently) and the switches that do.
fn target_key(build: &[u8; 32], limits: [u32; 2], options: &[(&str, Option<String>)]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(build);
    for limit in limits {
        hash.update(&limit.to_le_bytes());
    }
    for (name, value) in options {
        hash.update(name.as_bytes());
        hash.update(&[0]);
        if let Some(value) = value {
            hash.update(&[1]);
            hash.update(value.as_bytes());
        }
        hash.update(&[0]);
    }
    *hash.finalize().as_bytes()
}

/// Validates newly emitted DXIL before it reaches the host driver (not
/// translations served from the cache). The validator is kept per worker:
/// COM objects are not shared between pipeline threads.
fn validate_translation(shader: &mut HostShader) -> Result<(), String> {
    use std::cell::RefCell;
    use victory_shader::emit::validator::Validator;
    thread_local! {
        static VALIDATOR: RefCell<Option<Validator>> = RefCell::new(
            match Validator::load(Validator::default_path().as_deref()) {
                Ok(v) => Some(v),
                Err(e) => {
                    tracing::warn!(error = %e, "DXIL validator unavailable; using driver validation");
                    None
                }
            }
        );
    }
    // Older validator DLLs can read past a truncated container header.
    if shader.dxil.len() < 32 {
        return Err("translated DXIL has a truncated container header".into());
    }
    // Off by default, as before (the emitter signs its own containers and the
    // driver compiles them). `VICTORY_DXIL_VALIDATE=1` refuses a module the
    // validator objects to, with its diagnostics; `VICTORY_DXIL_VALIDATE=warn`
    // logs the objection and hands the shader to the driver as emitted. The
    // validator is stricter than the driver (packed rows with mixed
    // interpolation, mesh output signatures): MACCA CL saw refusals drop
    // scene draws that render otherwise.
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let Some(strict) = *MODE.get_or_init(|| match std::env::var("VICTORY_DXIL_VALIDATE").ok().as_deref() {
        Some("1") => Some(true),
        Some("warn") => Some(false),
        _ => None,
    }) else {
        return Ok(());
    };
    VALIDATOR.with(|v| match v.borrow_mut().as_mut() {
        Some(v) => {
            let mut checked = shader.dxil.clone();
            match v.validate(&mut checked) {
                Ok(()) => {
                    shader.dxil = checked;
                    Ok(())
                }
                Err(e) if strict => Err(format!("translated DXIL rejected: {e}")),
                Err(e) => {
                    tracing::warn!(error = %e, "DXIL validator objects (VICTORY_DXIL_VALIDATE=warn); the driver compiles the shader as emitted");
                    Ok(())
                }
            }
        }
        None => Ok(()),
    })
}

/// DXBC's declared size excludes trailing allocation padding. Keep the title's
/// original bytes for pipeline identity, but use this slice for translation.
fn canonical_container(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(b"DXBC")
        && let Some(size) = bytes.get(0x18..0x1c)
    {
        let size = u32::from_le_bytes(size.try_into().expect("four bytes")) as usize;
        if size >= 0x20
            && let Some(container) = bytes.get(..size)
        {
            return container;
        }
    }
    bytes
}

#[derive(Debug, PartialEq, Eq)]
enum CacheStatus {
    Hit,
    Stored,
    Unstored,
    Failed(String),
}

type Translation = Result<HostShader, String>;

/// The cached result for `container` under this host's current limits, translating
/// (and storing) it on a miss. The limits are read again after translating: an
/// adapter probe that changes them meanwhile keys the entry anew.
fn lookup(cache: &Cache, container: &[u8]) -> (Translation, CacheStatus) {
    let (result, status, _) = lookup_with_key(cache, container);
    (result, status)
}

fn lookup_with_key(cache: &Cache, container: &[u8]) -> (Translation, CacheStatus, Option<CacheKey>) {
    as_program(container, || {
        lookup_program_with_key(cache, canonical_container(container))
    })
}

/// [`lookup_with_key`] of the canonical `container`, inside its program ([`as_program`]).
fn lookup_program_with_key(
    cache: &Cache,
    container: &[u8],
) -> (Translation, CacheStatus, Option<CacheKey>) {
    let limits = victory_shader::emit::translation_limits;
    for _ in 0..2 {
        let expected = limits();
        let (result, status, key) = cached_with_key(
            cache,
            &current_key(expected),
            container,
            translate,
            || limits() == expected,
        );
        if limits() == expected {
            return (result, status, key);
        }
    }
    let error = "host shader capabilities changed during translation".to_owned();
    (Err(error.clone()), CacheStatus::Failed(error), None)
}

/// The entry of `container` in context `key` (translator, settings, host limits:
/// [`target_key`]).
fn shader_key(key: &[u8; 32], container: &[u8]) -> CacheKey {
    // Bump the format version if the serialized HostShader or refusal changes.
    CacheKey::from_parts("shader.dxil", 2, &[key, container])
}

#[cfg_attr(not(test), allow(dead_code))]
fn cached(
    cache: &Cache,
    key: &[u8; 32],
    container: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<HostShader, Failure>,
    still_current: impl FnOnce() -> bool,
) -> (Translation, CacheStatus) {
    let (result, status, _) = cached_with_key(cache, key, container, translate, still_current);
    (result, status)
}

fn cached_with_key(
    cache: &Cache,
    key: &[u8; 32],
    container: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<HostShader, Failure>,
    still_current: impl FnOnce() -> bool,
) -> (Translation, CacheStatus, Option<CacheKey>) {
    let key = shader_key(key, container);
    let path = cache.path_for(&key);
    let read = || {
        std::fs::read(&path)
            .ok()
            .and_then(|bytes| decode_record(&bytes))
    };
    if let Some(entry) = read() {
        tracing::trace!(path = %path.display(), "shader from the cache");
        return (entry, CacheStatus::Hit, Some(key));
    }
    let translated = translate(container);
    let persist = translated.as_ref().map_or_else(Failure::persists, |_| true);
    let result = translated.map_err(|e| e.to_string());
    if !persist || !still_current() {
        return (result, CacheStatus::Unstored, None);
    }
    let status = match cache.write(&key, &encode_record(&result)) {
        Ok(()) => CacheStatus::Stored,
        Err(_) if read().is_some() => CacheStatus::Hit,
        Err(e) => CacheStatus::Failed(format!("{}: {e:#}", path.display())),
    };
    let stored = matches!(status, CacheStatus::Hit | CacheStatus::Stored).then_some(key);
    (result, status, stored)
}

const REFUSED: &[u8; 4] = b"VSHE";

fn encode_record(result: &Translation) -> Vec<u8> {
    let payload = match result {
        Ok(shader) => encode(shader),
        Err(reason) => [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let digest = blake3::hash(&payload);
    let mut record = Vec::with_capacity(digest.as_bytes().len() + payload.len());
    record.extend_from_slice(digest.as_bytes());
    record.extend_from_slice(&payload);
    record
}

fn decode_record(bytes: &[u8]) -> Option<Translation> {
    let (digest, payload) = bytes.split_at_checked(32)?;
    if blake3::hash(payload).as_bytes() != digest {
        return None;
    }
    if let Some(reason) = payload.strip_prefix(REFUSED) {
        return Some(Err(std::str::from_utf8(reason).ok()?.to_owned()));
    }
    decode(payload).map(Ok)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stand_ins_are_on_by_default_and_off_with_ray_tracing_emulated() {
        assert!(stand_in_on(None, None, false));
        assert!(stand_in_on(Some("1"), None, false));
        assert!(!stand_in_on(Some("0"), None, false));
        assert!(!stand_in_on(None, Some("1"), false));
        assert!(stand_in_on(None, Some("0"), false));
        assert!(stand_in_on(Some(" 1 "), Some("1"), false));
    }

    #[test]
    fn stand_ins_are_off_with_ray_tracing_on_the_rt_cores_unless_asked_for() {
        assert!(!stand_in_on(None, None, true));
        assert!(stand_in_on(Some("1"), None, true));
        assert!(!stand_in_on(Some("0"), None, true));
    }

    #[test]
    fn cache_separates_nvidia_amd_and_software_translation_limits() {
        let build = [1; 32];
        let nvidia = target_key(&build, [32, 999_999], &[]);
        assert_ne!(nvidia, target_key(&build, [64, 0], &[]));
        assert_ne!(nvidia, target_key(&build, [32, 0], &[]));
        assert_ne!(nvidia, target_key(&build, [32, 999_999], &[("VICTORY_WAVE_LOCAL", Some("idiom".into()))]));
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    /// A context key for a build and host limits, with no switches set.
    fn ctx(build: [u8; 32], limits: [u32; 2]) -> [u8; 32] {
        target_key(&build, limits, &[])
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let target = [32, 999_999];
        let container = b"a console container".as_slice();
        let translate = |_: &[u8]| Ok(shader());
        let key = ctx(build, target);
        let entry = || cached(&cache, &key, container, translate, || true);
        assert_eq!(entry(), (Ok(shader()), CacheStatus::Stored));
        assert_eq!(entry(), (Ok(shader()), CacheStatus::Hit));
        for other_target in [[64, target[1]], [target[0], 0]] {
            assert_eq!(
                cached(&cache, &ctx(build, other_target), container, translate, || true),
                (Ok(shader()), CacheStatus::Stored)
            );
        }
        assert_eq!(
            cached(&cache, &ctx([8; 32], target), container, translate, || true),
            (Ok(shader()), CacheStatus::Stored)
        );

        let path = cache.path_for(&shader_key(&key, container));
        let mut damaged = std::fs::read(&path).unwrap();
        damaged[40] ^= 1;
        std::fs::write(&path, damaged).unwrap();
        assert_eq!(entry(), (Ok(shader()), CacheStatus::Stored));
        assert_eq!(entry(), (Ok(shader()), CacheStatus::Hit));
    }

    #[test]
    fn an_entry_is_found_for_the_translator_that_stored_it_only() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let (container, mine, other) = (b"a container".as_slice(), [1; 32], [2; 32]);
        assert!(!has_entry(&cache, &mine, container));
        let translate = |_: &[u8]| Ok(shader());
        assert_eq!(cached(&cache, &mine, container, translate, || true).1, CacheStatus::Stored);
        assert!(has_entry(&cache, &mine, container));
        assert!(!has_entry(&cache, &other, container));
        assert!(!has_entry(&cache, &mine, b"another container"));
    }

    #[test]
    fn the_key_follows_the_translator_and_its_settings_and_nothing_else() {
        let k = |translator: &[u8], limit: u32, wide: Option<&str>| {
            key(
                translator,
                limit,
                1,
                &[("VICTORY_WAVE_WIDE", wide.map(Into::into))],
                3,
                true,
            )
        };
        let base = k(b"fingerprint A", 4096, None);
        assert_eq!(base, k(b"fingerprint A", 4096, None));
        assert_ne!(base, k(b"fingerprint B", 4096, None));
        assert_ne!(base, k(b"fingerprint A", 16, None));
        assert_ne!(base, k(b"fingerprint A", 4096, Some("1")));
        assert_eq!(k(b"x", 1, None), k(b"x", 1, Some("")));
    }

    #[test]
    fn the_translator_of_this_build_is_named_by_a_fingerprint_not_the_executable() {
        assert_eq!(victory_shader::SOURCE_HASH.len(), 64);
        assert!(victory_shader::SOURCE_HASH.bytes().all(|b| b.is_ascii_hexdigit()));
        if std::env::var_os("VICTORY_SHADER_CACHE_KEY").is_none() {
            let expected = key(
                &[
                    &CACHE_SCHEMA_VERSION.to_le_bytes()[..],
                    victory_shader::SOURCE_HASH.as_bytes(),
                ]
                .concat(),
                victory_shader::emit::loop_limit(),
                victory_shader::emit::group_sync(),
                &[
                    "VICTORY_WAVE_WIDE",
                    "VICTORY_WAVE_DEEP_SKIPS",
                    "VICTORY_WAVE_OWN_BITS",
                    "VICTORY_F16_NEAREST",
                    "VICTORY_RT_EMULATE",
                    // Stores mark their pages (`victory_shader::emit::dirty_marks`).
                    "VICTORY_DIRTY_BITMAP",
                    "VICTORY_RT_HW",
                ]
                .map(|name| (name, std::env::var_os(name))),
                victory_shader::emit::shader_opt(),
                victory_shader::emit::portable_heap(),
            );
            assert_eq!(build(), &expected);
        }
    }

    #[test]
    fn keeps_unsupported_results_but_not_invalid_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = ctx([7u8; 32], [32, 999_999]);
        let error = || ShaderError::Unsupported {
            offset: 4,
            what: "test opcode",
        };
        let first = cached(&cache, &key, b"unsupported", |_| Err(error().into()), || true);
        assert_eq!(first, (Err(error().to_string()), CacheStatus::Stored));
        let second = cached(&cache, &key, b"unsupported", |_| panic!("cache miss"), || true);
        assert_eq!(second, (Err(error().to_string()), CacheStatus::Hit));
        let invalid = cached(
            &cache,
            &key,
            b"invalid",
            |_| Err(ShaderError::NotDxbc.into()),
            || true,
        );
        assert_eq!(invalid.1, CacheStatus::Unstored);
        assert!(!has_entry(&cache, &key, b"invalid"));
        // A validator's refusal depends on the DLL found: translated again next time.
        let rejected = cached(
            &cache,
            &key,
            b"rejected",
            |_| Err(Failure::Validation("translated DXIL rejected".into())),
            || true,
        );
        assert_eq!(rejected.1, CacheStatus::Unstored);
        assert!(!has_entry(&cache, &key, b"rejected"));
    }

    #[test]
    fn a_limit_change_during_translation_is_not_stored() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = ctx([7u8; 32], [32, 999_999]);
        let (translated, status) = cached(&cache, &key, b"shader", |_| Ok(shader()), || false);
        assert_eq!((translated, status), (Ok(shader()), CacheStatus::Unstored));
        assert!(!has_entry(&cache, &key, b"shader"));
    }

    #[test]
    fn cache_write_failure_keeps_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = ctx([7u8; 32], [32, 999_999]);
        let container = b"shader";
        std::fs::create_dir_all(cache.path_for(&shader_key(&key, container))).unwrap();
        let (translated, status) = cached(&cache, &key, container, |_| Ok(shader()), || true);
        assert_eq!(translated, Ok(shader()));
        assert!(matches!(status, CacheStatus::Failed(_)));
    }

    #[test]
    fn canonical_container_ignores_padding_only_for_valid_header_lengths() {
        let mut bytes = [0; 40];
        bytes[..4].copy_from_slice(b"DXBC");
        bytes[0x18..0x1c].copy_from_slice(&32u32.to_le_bytes());
        assert_eq!(canonical_container(&bytes), &bytes[..32]);
        bytes[0x18..0x1c].copy_from_slice(&41u32.to_le_bytes());
        assert_eq!(canonical_container(&bytes), &bytes);
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    #[test]
    fn load_dxil_from_reads_evicted_bytecode_back() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let ctx_key = ctx([9u8; 32], [32, 999_999]);
        let (result, status, cache_key) = cached_with_key(&cache, &ctx_key, b"shader-dxil", |_| Ok(shader()), || true);
        assert!(result.is_ok());
        assert_eq!(status, CacheStatus::Stored);
        let cache_key = cache_key.expect("stored entry must return cache key");
        assert_eq!(load_dxil_from(&cache, &cache_key), Some(shader().dxil));
        // Refused entries return None from load_dxil_from.
        let err = ShaderError::Unsupported {
            offset: 0,
            what: "test",
        };
        let (_, _, err_key) = cached_with_key(&cache, &ctx_key, b"shader-refused", |_| Err(err.into()), || true);
        assert_eq!(load_dxil_from(&cache, &err_key.unwrap()), None);
    }
}
