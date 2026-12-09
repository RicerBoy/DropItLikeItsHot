//! The guard around the driver's pipeline compiler (`LARP_COMPILER_GUARD=1`, off by default) and
//! the compile log (`LARP_LOG_PIPELINE_COMPILE`), from larp-amd 4.6.1 (iceboerg00,
//! GPL-3.0-or-later), via larp-frontier v2026.12.08-exp2 (`d3d12ma/seh_guard.cpp`, built as C).
//!
//! With the guard, a fault in the driver's shader compiler while a host pipeline is created (an
//! access violation, an illegal instruction, a C++ exception leaving the driver: Intel Arc's
//! `igc-default64.dll`, AMD's `amdxc64`) ends that creation with `E_FAIL` instead of the game;
//! the pipeline is then left out as any the host refuses. What the fault leaves of the driver's
//! state is not known: it is said, with the pipeline, so a crash that follows can be put down
//! to it. A compiler that ends the process itself (a fail-fast) is not caught, and neither is a
//! fault the driver catches itself and answers with a removed device.

use std::io::Write;
use std::sync::{Mutex, OnceLock};

#[repr(C)]
#[derive(Default)]
struct SehFault {
    code: u32,
    access_kind: u32,
    address: u64,
    access_address: u64,
}

unsafe extern "C" {
    fn larp_seh_call(
        f: unsafe extern "C-unwind" fn(*mut std::ffi::c_void),
        ctx: *mut std::ffi::c_void,
        fault: *mut SehFault,
    ) -> i32;
}

fn guard_of(value: Option<&str>) -> bool {
    value.is_some_and(|v| ["1", "on"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// `LARP_COMPILER_GUARD=1` (read once, said once).
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = guard_of(std::env::var("LARP_COMPILER_GUARD").ok().as_deref());
        if on {
            tracing::info!("pipelines: driver compiler faults caught around the host's pipeline creation (LARP_COMPILER_GUARD)");
        }
        on
    })
}

enum CompileLog {
    Off,
    Stderr,
    File(Mutex<std::fs::File>),
}

/// `LARP_LOG_PIPELINE_COMPILE`: `1`/`stderr` or a file's path: a line with the pipeline's
/// blob name and shaders written and flushed before every host pipeline creation, so that a
/// crash the guard does not catch still names the pipeline it was compiling.
fn compile_log() -> &'static CompileLog {
    static LOG: OnceLock<CompileLog> = OnceLock::new();
    LOG.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_LOG_PIPELINE_COMPILE") else {
            return CompileLog::Off;
        };
        let v = raw.trim();
        if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
            return CompileLog::Off;
        }
        if v == "1" || v.eq_ignore_ascii_case("stderr") {
            tracing::info!("pipelines: each creation said before it is made, on stderr (LARP_LOG_PIPELINE_COMPILE)");
            return CompileLog::Stderr;
        }
        match std::fs::OpenOptions::new().create(true).append(true).open(v) {
            Ok(f) => {
                tracing::info!(path = v, "pipelines: each creation said before it is made (LARP_LOG_PIPELINE_COMPILE)");
                CompileLog::File(Mutex::new(f))
            }
            Err(e) => {
                tracing::warn!(path = v, error = %e, "pipelines: LARP_LOG_PIPELINE_COMPILE not opened, on stderr");
                CompileLog::Stderr
            }
        }
    })
}

fn flush_line(line: &str) {
    match compile_log() {
        CompileLog::Off => {}
        CompileLog::Stderr => {
            let mut err = std::io::stderr().lock();
            let _ = writeln!(err, "{line}");
            let _ = err.flush();
        }
        CompileLog::File(file) => {
            let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
}

/// `module+offset` of a code address, or the address alone.
fn located(address: usize) -> String {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module holding `address`, its count unchanged.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: a loaded module and the buffer's length.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    format!("{name}+{:#x}", address.saturating_sub(module as usize))
}

/// Runs `create` (a host `Create*PipelineState` for the blob `name`, of `kind`, `mode` "load"
/// or "make"), said first with `LARP_LOG_PIPELINE_COMPILE` and guarded with
/// `LARP_COMPILER_GUARD=1`; `shaders` names its shaders for those lines.
pub(super) fn create<T, F: FnOnce() -> windows::core::Result<T>>(
    name: &str,
    kind: &str,
    mode: &str,
    shaders: impl Fn() -> String,
    create: F,
) -> windows::core::Result<T> {
    let logging = !matches!(compile_log(), CompileLog::Off);
    if logging {
        flush_line(&format!(
            "pipeline-compile tid={} mode={mode} kind={kind} blob={name} shaders={}",
            crate::host::thread_id(),
            shaders()
        ));
    }
    if !guard_on() {
        return create();
    }
    struct Ctx<F, T> {
        func: Option<F>,
        result: Option<windows::core::Result<T>>,
    }
    // "C-unwind": the guard's handler unwinds through this frame; a plain "C" one would
    // abort the process there instead.
    unsafe extern "C-unwind" fn trampoline<F: FnOnce() -> windows::core::Result<T>, T>(raw: *mut std::ffi::c_void) {
        // SAFETY: `raw` is the `Ctx<F, T>` on `create`'s stack.
        let ctx = unsafe { &mut *raw.cast::<Ctx<F, T>>() };
        if let Some(func) = ctx.func.take() {
            ctx.result = Some(func());
        }
    }
    let mut ctx = Ctx { func: Some(create), result: None };
    let mut fault = SehFault::default();
    // SAFETY: `trampoline` runs at once inside `larp_seh_call`'s `__try`, with a pointer to
    // `ctx`, which outlives the call.
    let ok = unsafe { larp_seh_call(trampoline::<F, T>, (&raw mut ctx).cast(), &raw mut fault) };
    if ok != 0 {
        return ctx.result.unwrap_or_else(|| Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL)));
    }
    // The closure's result was never made: forget what is left of it (the driver's, mid-call).
    std::mem::forget(ctx);
    let at = located(fault.address as usize);
    let access = if fault.code == 0xC000_0005 {
        let op = match fault.access_kind {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({op} {:#x})", fault.access_address)
    } else {
        String::new()
    };
    tracing::error!(
        thread = crate::host::thread_id(),
        mode,
        kind,
        blob = name,
        shaders = %shaders(),
        exception = %format_args!("{:#010x}", fault.code),
        at = %format!("{at}{access}"),
        "host pipeline: the driver's shader compiler faulted, caught (LARP_COMPILER_GUARD): this pipeline is left out; \
         if the game ends soon after, the fault may have left the driver broken"
    );
    if logging {
        flush_line(&format!(
            "pipeline-compile-CRASH tid={} mode={mode} kind={kind} blob={name} shaders={} code={:#010x} at={at}{access}",
            crate::host::thread_id(),
            shaders(),
            fault.code
        ));
    }
    Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_only_when_asked() {
        assert!(!guard_of(None));
        assert!(!guard_of(Some("0")));
        assert!(guard_of(Some(" 1 ")));
        assert!(guard_of(Some("ON")));
    }

    /// A fault inside the guard becomes `E_FAIL` and the call returns; a normal call passes its
    /// result through. (The guard reads `LARP_COMPILER_GUARD` once: this calls the C side
    /// directly.)
    #[test]
    fn a_fault_is_caught_and_a_result_passes() {
        unsafe extern "C-unwind" fn faults(_: *mut std::ffi::c_void) {
            // SAFETY: not safe: reads address 8 on purpose, for the guard to catch.
            unsafe { std::ptr::read_volatile(std::ptr::without_provenance::<u32>(8)) };
        }
        unsafe extern "C-unwind" fn sets(raw: *mut std::ffi::c_void) {
            // SAFETY: a `u32` on the test's stack.
            unsafe { *raw.cast::<u32>() = 7 };
        }
        let mut fault = SehFault::default();
        // SAFETY: the fault is caught by the guard.
        let ok = unsafe { larp_seh_call(faults, std::ptr::null_mut(), &raw mut fault) };
        assert_eq!((ok, fault.code, fault.access_kind, fault.access_address), (0, 0xC000_0005, 0, 8));
        let mut v = 0u32;
        // SAFETY: as above, with no fault.
        let ok = unsafe { larp_seh_call(sets, (&raw mut v).cast(), &raw mut fault) };
        assert_eq!((ok, v), (1, 7));
    }
}
