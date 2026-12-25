//! One "feature probe" line at the start, once the host device is made: the D3D12 runtime
//! actually loaded (the Agility SDK version the device reports, the loaded `D3D12Core.dll`'s
//! file version and folder), Windows Developer Mode, the experimental features enabled, the
//! highest shader model (asked up to 6.10) and the device's answers for the features of newer
//! runtimes the layer may use one day: UAVs of depth/stencil, enhanced barriers, ray tracing
//! tier 1.2 (opacity micromaps, shader execution reordering), fence barriers, batched
//! asynchronous commands, native 16-bit ops, wave ops, extended command info, tight alignment.
//!
//! Information only: nothing here changes what the layer does. A query the runtime does not
//! know (an older runtime, `LARP_AGILITY=0`) or the driver refuses is said as "unknown". The
//! structures are laid out as `d3d12.h` of Agility SDK 1.621.0 has them (every field 4 bytes);
//! the `windows` crate has none past `D3D12_OPTIONS21`.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// `D3D12_FEATURE_*` values of `d3d12.h` 1.621.0.
const SHADER_MODEL: i32 = 7;
const OPTIONS1: i32 = 8;
const OPTIONS4: i32 = 23;
const OPTIONS5: i32 = 27;
const OPTIONS12: i32 = 41;
const OPTIONS14: i32 = 43;
const OPTIONS21: i32 = 53;
const TIGHT_ALIGNMENT: i32 = 54;
const BYTECODE_BYPASS_HASH_SUPPORTED: i32 = 57;
const FENCE_BARRIERS: i32 = 59;
const ASYNC_COMMANDS: i32 = 63;
const OPTIONS22: i32 = 65;
const VARIABLE_GROUPSHARED_LIMITS: i32 = 72;
const UAV_OF_DEPTH_STENCIL: i32 = 81;

/// `D3D_SHADER_MODEL_6_10`, the highest `d3d12.h` 1.621.0 knows.
const SM_6_10: u32 = 0x6a;
/// `D3D12_COMMAND_LIST_TYPE`: direct, compute, copy.
const LIST_TYPES: [(u32, &str); 3] = [(0, "direct"), (2, "compute"), (3, "copy")];

/// One feature structure of `N` four-byte fields, `init` in (the `_In_` fields); `None` where
/// the runtime or the driver refuses the query.
fn ask<const N: usize>(device: &ID3D12Device, feature: i32, init: [u32; N]) -> Option<[u32; N]> {
    let mut data = init;
    // SAFETY: a structure of the asked kind's size (every field of these is 4 bytes), into a local.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE(feature), data.as_mut_ptr().cast(), size_of_val(&data) as u32) };
    asked.is_ok().then_some(data)
}

fn yes_no(b: u32) -> &'static str {
    if b != 0 { "yes" } else { "no" }
}

/// A field of an answer, said by `say`, or "unknown" where there was none.
fn field<const N: usize>(answer: Option<[u32; N]>, at: usize, say: impl Fn(u32) -> String) -> String {
    answer.map_or_else(|| "unknown".to_owned(), |a| say(a[at]))
}

fn flag<const N: usize>(answer: Option<[u32; N]>, at: usize) -> String {
    field(answer, at, |v| yes_no(v).to_owned())
}

/// `0x6a` as "6.10".
fn shader_model_text(sm: u32) -> String {
    format!("{}.{}", sm >> 4, sm & 0xf)
}

/// The highest shader model the device reports, asked from 6.10 down (a runtime that does not
/// know the model asked refuses the query); `None` where every ask was refused.
fn highest_shader_model(device: &ID3D12Device) -> Option<u32> {
    (0x60..=SM_6_10).rev().find_map(|m| ask(device, SHADER_MODEL, [m]).map(|[got]| got))
}

/// `D3D12_RAYTRACING_TIER` (10, 11, 12) as "1.1"; 0 as "none".
fn rt_tier_text(t: u32) -> String {
    if t == 0 { "none".to_owned() } else { format!("{}.{}", t / 10, t % 10) }
}

/// The file version (`VS_FIXEDFILEINFO`) of a module's bytes, as "1.621.0.0".
fn file_version(dll: &[u8]) -> Option<String> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let word = |o: usize| Some(u32::from_le_bytes(dll.get(at + o..at + o + 4)?.try_into().ok()?));
    let (ms, ls) = (word(8)?, word(12)?);
    Some(format!("{}.{}.{}.{}", ms >> 16, ms & 0xffff, ls >> 16, ls & 0xffff))
}

/// The loaded `D3D12Core.dll`: its file version and the name of its folder ("D3D12" for the
/// Agility SDK's beside the program, "System32" for Windows' own); no full path (it can hold
/// the user's name).
fn loaded_core() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let name: Vec<u16> = "D3D12Core.dll".encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(name.as_ptr()) };
    if handle.is_null() {
        return "D3D12Core.dll not loaded".to_owned();
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        return "D3D12Core.dll path unknown".to_owned();
    };
    let path = std::path::PathBuf::from(std::ffi::OsString::from_wide(path));
    let folder = path.parent().and_then(|d| d.file_name()).map_or_else(|| "?".into(), |f| f.to_string_lossy().into_owned());
    let version = std::fs::read(&path).ok().as_deref().and_then(file_version).unwrap_or_else(|| "unknown".to_owned());
    format!("D3D12Core.dll {version} from {folder}\\")
}

/// Says the probe line (once, for the host device).
pub(crate) fn say(device: &ID3D12Device) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!("feature probe: {}", line(device)));
}

fn line(device: &ID3D12Device) -> String {
    // SAFETY: a plain query of the device's configuration.
    let config = device.cast::<ID3D12DeviceConfiguration>().ok().map(|c| unsafe { c.GetDesc() });
    let sdk = config.as_ref().map_or_else(|| "unknown".to_owned(), |c| c.SDKVersion.to_string());
    let experimental = config.as_ref().map_or_else(|| "unknown".to_owned(), |c| c.NumEnabledExperimentalFeatures.to_string());
    let developer = match crate::background::developer_mode() {
        Some(true) => "on",
        Some(false) => "off",
        None => "unknown",
    };
    let sm = highest_shader_model(device);
    let o1 = ask(device, OPTIONS1, [0u32; 6]);
    let o4 = ask(device, OPTIONS4, [0u32; 3]);
    let o5 = ask(device, OPTIONS5, [0u32; 3]);
    let o12 = ask(device, OPTIONS12, [0u32; 3]);
    let o14 = ask(device, OPTIONS14, [0u32; 3]);
    let o21 = ask(device, OPTIONS21, [0u32; 4]);
    let o22 = ask(device, OPTIONS22, [0u32; 4]);
    let uav_depth = ask(device, UAV_OF_DEPTH_STENCIL, [0u32; 2]);
    let tight = ask(device, TIGHT_ALIGNMENT, [0u32; 1]);
    let bypass = ask(device, BYTECODE_BYPASS_HASH_SUPPORTED, [0u32; 1]);
    let asynchronous = ask(device, ASYNC_COMMANDS, [0u32; 1]);
    let groupshared = ask(device, VARIABLE_GROUPSHARED_LIMITS, [0u32; 3]);
    // NodeIndex, CommandListType (in), FenceBarriersTier, SupportFlags.
    let fences = LIST_TYPES
        .iter()
        .map(|&(ty, name)| {
            let tier = field(ask(device, FENCE_BARRIERS, [0, ty, 0, 0]), 2, |t| match t {
                0 => "none".to_owned(),
                t => format!("tier {t}"),
            });
            format!("{name} {tier}")
        })
        .collect::<Vec<_>>()
        .join("/");
    let rt = field(o5, 2, rt_tier_text);
    let rt12 = o5.map(|o| o[2] >= 12);
    let sm610 = sm.map(|m| m >= SM_6_10);
    [
        format!("runtime SDK {sdk} ({})", loaded_core()),
        format!("Developer Mode {developer}"),
        format!(
            "experimental features enabled {experimental} (D3D12EnableExperimentalFeatures needs Developer Mode: {})",
            match developer {
                "on" => "available",
                "off" => "not available",
                _ => "unknown",
            }
        ),
        format!("shader model {}", sm.map_or_else(|| "unknown".to_owned(), shader_model_text)),
        format!("wave ops {} ({}-{} lanes)", flag(o1, 0), field(o1, 1, |v| v.to_string()), field(o1, 2, |v| v.to_string())),
        format!("native 16-bit ops {}", flag(o4, 2)),
        format!("enhanced barriers {} (relaxed format casting {})", flag(o12, 1), flag(o12, 2)),
        format!("UAV of depth/stencil {} (D32S8 interleaved {})", flag(uav_depth, 0), flag(uav_depth, 1)),
        format!("ray tracing tier {rt}"),
        format!(
            "opacity micromaps + SER (tier 1.2) {} (SER reorders {})",
            rt12.map_or("unknown", |b| if b { "yes" } else { "no" }),
            flag(o22, 0)
        ),
        "partitioned TLAS unknown (preview runtime only)".to_owned(),
        format!(
            "TriangleObjectPositions unknown (no cap bit; needs SM 6.10: {})",
            sm610.map_or("unknown", |b| if b { "yes" } else { "no" })
        ),
        format!("fence barriers {fences}"),
        format!(
            "batched async commands {}",
            field(asynchronous, 0, |v| match v {
                0 => "no".to_owned(),
                1 => "fallback".to_owned(),
                2 => "native".to_owned(),
                v => format!("impl {v}"),
            })
        ),
        format!("ExtendedCommandInfo {} (SampleCmpGrad/Bias {})", flag(o21, 3), flag(o21, 2)),
        format!(
            "ExecuteIndirect tier {}, work graphs tier {}",
            field(o21, 1, rt_tier_text),
            field(o21, 0, |v| if v == 0 { "none".to_owned() } else { format!("{}.{}", v / 10, v % 10) })
        ),
        format!("advanced texture ops {}", flag(o14, 0)),
        format!("byte-offset views {}", flag(o22, 1)),
        format!("tight alignment {}", field(tight, 0, |v| if v == 0 { "none".to_owned() } else { format!("tier {v}") })),
        format!("shader hash bypass {}", flag(bypass, 0)),
        format!(
            "groupshared max CS/AS/MS {}",
            groupshared.map_or_else(|| "unknown".to_owned(), |g| format!("{}/{}/{} bytes", g[0], g[1], g[2]))
        ),
    ]
    .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_models_and_tiers_read_as_text() {
        assert_eq!(shader_model_text(0x6a), "6.10");
        assert_eq!(shader_model_text(0x68), "6.8");
        assert_eq!(rt_tier_text(12), "1.2");
        assert_eq!(rt_tier_text(0), "none");
    }

    #[test]
    fn an_unanswered_query_is_unknown() {
        assert_eq!(flag::<2>(None, 1), "unknown");
        assert_eq!(flag(Some([0, 1]), 1), "yes");
        assert_eq!(flag(Some([0, 1]), 0), "no");
    }

    #[test]
    fn file_versions_from_fixed_info() {
        let mut bytes = vec![0u8; 16];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((1u32 << 16) | 621).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(file_version(&bytes).as_deref(), Some("1.621.0.0"));
        assert_eq!(file_version(b"none"), None);
    }
}
