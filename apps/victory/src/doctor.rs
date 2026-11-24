//! `victory doctor`: report whether this machine can run the title's world,
//! and what is missing. Needs no game data, so it can be run on any PC.

use std::ptr;

use anyhow::Result;
use victory_gpu::gpu_info;
use victory_shader::emit::validator::Validator;

/// Pure verdict from the facts we gathered, so it can be unit-tested.
pub fn verdict(mesh: bool, ram_gb: f64, vram_gb: f64, dxc: bool) -> &'static str {
    if !mesh {
        return "NOT READY: host lacks mesh shaders / shader model 6.6";
    }
    if ram_gb < 24.0 {
        return "MENUS ONLY: world needs ~24 GB of working set (upgrade RAM)";
    }
    if vram_gb < 8.0 {
        return "MENUS ONLY: world needs >= 8 GB of VRAM";
    }
    if !dxc {
        return "MENUS ONLY: dxil.dll not found (install the Windows SDK)";
    }
    "READY: menus + world possible (expect 2-4 fps on reference hardware)"
}

pub fn run() -> Result<()> {
    println!("victory doctor");
    println!();

    // OS
    let build = reg_string(
        r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
        "CurrentBuild",
    )
    .unwrap_or_else(|| "?".to_owned());
    let ubr = reg_u32(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "UBR")
        .map(|n| n.to_string())
        .unwrap_or_else(|| "0".to_owned());
    println!("OS build     : {build}.{ubr}");

    // CPU
    let cpu = reg_string(
        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        "ProcessorNameString",
    )
    .unwrap_or_else(|| "unknown".to_owned());
    println!("CPU          : {}", cpu.trim());

    // Memory
    let (total, avail, commit_total, commit_avail) = memory_status();
    println!(
        "RAM          : {:.1} GB total, {:.1} GB available",
        total as f64 / 1e9,
        avail as f64 / 1e9
    );
    println!(
        "Commit       : {:.1} / {:.1} GB",
        (commit_total as f64 - commit_avail as f64) / 1e9,
        commit_total as f64 / 1e9
    );

    // GPU
    let mut name = String::from("unknown");
    let mut vram_gb = 0.0_f64;
    if let Some((n, bytes)) = primary_adapter() {
        name = n;
        vram_gb = bytes as f64 / 1e9;
    }
    println!("GPU          : {name}");
    println!("VRAM         : {vram_gb:.1} GB");

    let info = gpu_info();
    let mesh = info.as_ref().map(|i| i.mesh_shaders).unwrap_or(false);
    println!("Mesh shaders : {}", if mesh { "yes" } else { "no" });

    // dxc
    let dxc_path = Validator::default_path();
    println!(
        "dxc.exe      : {}",
        dxc_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not found".to_owned())
    );

    println!();
    println!(
        "{}",
        verdict(mesh, total as f64 / 1e9, vram_gb, dxc_path.is_some())
    );
    Ok(())
}

fn memory_status() -> (u64, u64, u64, u64) {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut ms = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a valid, sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut ms) }.is_ok() {
        (
            ms.ullTotalPhys,
            ms.ullAvailPhys,
            ms.ullTotalPageFile,
            ms.ullAvailPageFile,
        )
    } else {
        (0, 0, 0, 0)
    }
}

fn primary_adapter() -> Option<(String, usize)> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIFactory4};
    // SAFETY: plain DXGI factory creation.
    use windows::Win32::Graphics::Dxgi::DXGI_CREATE_FACTORY_FLAGS;
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()? };
    let mut best: Option<(String, usize)> = None;
    let mut i = 0u32;
    loop {
        // SAFETY: enumerated adapter; released when dropped.
        let adapter = match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => a,
            Err(_) => break,
        };
        let desc = match unsafe { adapter.GetDesc1() } {
            Ok(d) => d,
            Err(_) => {
                i += 1;
                continue;
            }
        };
        // Skip software adapters (DXGI_ADAPTER_FLAG_SOFTWARE = 0x2).
        if desc.Flags & 0x2 != 0 {
            i += 1;
            continue;
        }
        let bytes = desc.DedicatedVideoMemory;
        let name = String::from_utf16_lossy(&desc.Description)
            .trim_end_matches('\0')
            .to_owned();
        if best.as_ref().map(|b| bytes > b.1).unwrap_or(true) {
            best = Some((name, bytes));
        }
        i += 1;
    }
    best
}

fn reg_string(key: &str, value: &str) -> Option<String> {
    use windows::Win32::System::Registry::*;
    use windows::core::PCWSTR;
    unsafe {
        let mut hkey = HKEY(ptr::null_mut());
        let key_w: Vec<u16> = key.encode_utf16().chain(std::iter::once(0)).collect();
        if RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(key_w.as_ptr()),
            None,
            KEY_READ,
            &mut hkey,
        ) != windows::Win32::Foundation::ERROR_SUCCESS
        {
            return None;
        }
        let value_w: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
        let mut buf = vec![0u8; 512];
        let mut len = buf.len() as u32;
        let r = RegQueryValueExW(
            hkey,
            PCWSTR(value_w.as_ptr()),
            None,
            None,
            Some(buf.as_mut_ptr()),
            Some(&mut len),
        );
        let _ = RegCloseKey(hkey);
        if r != windows::Win32::Foundation::ERROR_SUCCESS {
            return None;
        }
        let u16s: Vec<u16> = buf[..len as usize]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Some(String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_owned())
    }
}

fn reg_u32(key: &str, value: &str) -> Option<u32> {
    use windows::Win32::System::Registry::*;
    use windows::core::PCWSTR;
    unsafe {
        let mut hkey = HKEY(ptr::null_mut());
        let key_w: Vec<u16> = key.encode_utf16().chain(std::iter::once(0)).collect();
        if RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(key_w.as_ptr()),
            None,
            KEY_READ,
            &mut hkey,
        ) != windows::Win32::Foundation::ERROR_SUCCESS
        {
            return None;
        }
        let value_w: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
        let mut v: u32 = 0;
        let mut len = std::mem::size_of::<u32>() as u32;
        let r = RegQueryValueExW(
            hkey,
            PCWSTR(value_w.as_ptr()),
            None,
            None,
            Some(&mut v as *mut u32 as *mut u8),
            Some(&mut len),
        );
        let _ = RegCloseKey(hkey);
        if r != windows::Win32::Foundation::ERROR_SUCCESS {
            None
        } else {
            Some(v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_reports_missing_mesh() {
        assert!(verdict(false, 32.0, 12.0, true).contains("NOT READY"));
    }

    #[test]
    fn verdict_reports_low_ram() {
        assert!(verdict(true, 16.0, 12.0, true).contains("MENUS ONLY"));
        assert!(verdict(true, 16.0, 12.0, true).contains("RAM"));
    }

    #[test]
    fn verdict_reports_low_vram() {
        assert!(verdict(true, 32.0, 4.0, true).contains("VRAM"));
    }

    #[test]
    fn verdict_reports_missing_dxc() {
        assert!(verdict(true, 32.0, 12.0, false).contains("dxil.dll"));
    }

    #[test]
    fn verdict_reports_ready() {
        assert!(verdict(true, 32.0, 12.0, true).starts_with("READY"));
    }
}
