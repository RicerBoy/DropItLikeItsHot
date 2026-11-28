//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[cfg(windows)]
mod agility;
mod census;
mod doctor;
mod inspect;
#[cfg(windows)]
mod prebuild;
mod rt_off;
mod run;
mod shader;
#[cfg(windows)]
mod translate;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "VItoriaBr",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Show the effects, techniques, and passes in shader databases.
        #[arg(long)]
        effects: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader
        /// (translated for this host's wave sizes unless --host-lanes says);
        /// with --cache, prebuild the shader pack's pipelines instead.
        #[arg(long)]
        pipelines: bool,
        /// Translate for a host whose waves are MIN-MAX lanes (32-32 for
        /// NVIDIA, 32-64 for AMD RDNA): shaders that need another wave size
        /// are listed as failures. Default: any wave size.
        #[arg(long, value_name = "MIN-MAX", value_parser = parse_lanes)]
        host_lanes: Option<(u32, u32)>,
        /// Prebuild only shader-pack pipelines requested by earlier runs in this cache.
        #[arg(long, requires_all = ["cache", "pipelines"])]
        used_pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Fill the shader cache that `run` reads.
        /// (Translates for this host's adapter, so not with --host-lanes.)
        #[arg(long, conflicts_with_all = ["validate", "list", "host_lanes"])]
        cache: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
    /// Report whether this machine can run the title's world.
    Doctor,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    // DILIH's names for the switches: `DILIH_X` sets `VICTORY_X` (before any
    // thread starts or any switch is read).
    for (k, v) in victory_core::config::dilih_aliases(std::env::vars_os()) {
        // SAFETY: first thing in main, while this is the process's only thread.
        unsafe { std::env::set_var(k, v) };
    }
    // Diagnostics: `VICTORY_DIAG_PORT` adds the PalmVI dashboard's stream.
    #[cfg(all(windows, feature = "diagnostics"))]
    victory_core::logging::init_with("info", victory_gpu::diagstream::layer());
    #[cfg(not(all(windows, feature = "diagnostics")))]
    victory_core::logging::init("info");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            effects,
        } => shader::run(paths, verbose || disasm, disasm, effects),
        #[cfg(windows)]
        Command::Translate {
            paths,
            jobs,
            pipelines,
            used_pipelines,
            cache: true,
            ..
        } => translate::warm(paths, jobs, pipelines, used_pipelines),
        #[cfg(windows)]
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            host_lanes,
            cache: false,
            ..
        } => {
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `--host-lanes MIN-MAX`, else `VICTORY_HOST_WAVE=32`: translate as for a GPU
            // whose waves are at most that many lanes
            if let Some((_, max)) = host_lanes {
                victory_shader::emit::set_host_max_wave(max);
            } else if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_host_max_wave(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        // Emitting DXIL ends in the host's D3D compiler and validator.
        #[cfg(not(windows))]
        Command::Translate { .. } => anyhow::bail!("shader translation requires Windows"),
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => {
            // Saves and caches from before the DILIH rename move to
            // %LOCALAPPDATA%\dilih, once (only when a title runs: tools and
            // tests that start this executable never move anything).
            victory_core::config::move_victory_folder();
            let result = run::run(&exe, unimplemented, strict, execute, console);
            // The process's own end, as `main`'s Result maps it: Ok is 0,
            // Err is 1. A title that ends the process itself logs its own
            // line and never returns here.
            let code = if result.is_ok() { 0 } else { 1 };
            tracing::info!("runtime exit: code {code}");
            result
        }
        Command::Config => show_config(),
        Command::Doctor => doctor::run(),
    }
}

/// `MIN-MAX` lanes per wave, or one size `N`.
fn parse_lanes(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s.split_once('-').unwrap_or((s, s));
    let n = |x: &str| {
        x.trim()
            .parse::<u32>()
            .ok()
            .filter(|n| n.is_power_of_two() && (4..=128).contains(n))
            .ok_or_else(|| format!("{x:?} is not a wave size (4 to 128, a power of two)"))
    };
    let (a, b) = (n(a)?, n(b)?);
    if a > b {
        return Err(format!("{a} is more than {b}"));
    }
    Ok((a, b))
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    #[cfg(windows)]
    match agility::runtime_dir().map(|d| d.join("D3D12Core.dll")) {
        Some(dll) if dll.exists() => println!(
            "d3d12 sdk   : {} (version {})",
            dll.display(),
            agility::D3D12SDKVersion
        ),
        _ => println!(
            "d3d12 sdk   : not beside the executable (needed on Windows 10: `cargo xtask agility`)"
        ),
    }
    println!("data_dir    : {}", cfg.data_dir.display());
    if let Some(v) = victory_core::platform::wine_version() {
        println!("host        : Wine {v} (see docs/proton.md)");
    }
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see dilih.example.toml)"
    );
    Ok(all)
}
