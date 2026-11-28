//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`DILIH_CONFIG`, else `./dilih.toml`, else an older `./victory.toml`), then the default.
//! See `dilih.example.toml` at the repository root.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
}

/// `./dilih.toml`, or an older `./victory.toml` while there is no `dilih.toml`.
fn default_file() -> PathBuf {
    let new = PathBuf::from("dilih.toml");
    let old = PathBuf::from("victory.toml");
    if !new.is_file() && old.is_file() {
        old
    } else {
        new
    }
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = std::env::var_os("VICTORY_CONFIG").map(PathBuf::from);
        let path = explicit.clone().unwrap_or_else(default_file);
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "VICTORY_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        Self::resolve(parsed.paths, source, |k| std::env::var_os(k))
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env("VICTORY_TEST_TITLES") {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.test_titles,
        };
        let cache_dir = env_path("VICTORY_CACHE_DIR")
            .or(file.cache_dir)
            .map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path("VICTORY_DATA_DIR")
            .or(file.data_dir)
            .map_or_else(|| default_dir("data"), Ok)?;
        Ok(Config {
            game_dir: env_path("VICTORY_GAME_DIR").or(file.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            source,
        })
    }

    /// The game directory, or a helpful error if it is not configured.
    pub fn require_game_dir(&self) -> Result<&Path> {
        self.game_dir.as_deref().context(
            "no game directory configured: set VICTORY_GAME_DIR or [paths].game_dir in \
             dilih.toml (see dilih.example.toml)",
        )
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `%LOCALAPPDATA%/dilih/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("cannot determine a user directory; set VICTORY_CACHE_DIR and VICTORY_DATA_DIR")?;
    Ok(product_dir(&base).join(name))
}

/// DILIH's folder under the user directory: `dilih`, or a `victory` folder
/// from before the rename while it has not been moved
/// ([`move_victory_folder`] does that, once, at startup). No side effects:
/// tests and tools that only ask where the folder is never move anything.
fn product_dir(base: &Path) -> PathBuf {
    let new = base.join("dilih");
    let old = base.join("victory");
    if !new.exists() && old.is_dir() {
        old
    } else {
        new
    }
}

/// Moves `%LOCALAPPDATA%/victory` (saves, shader cache, pipeline library)
/// to `%LOCALAPPDATA%/dilih` if only the old one exists. Called by the
/// executable at startup; left where it is if it cannot be moved (in use).
pub fn move_victory_folder() {
    if let Some(base) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        move_folder_in(&base);
    }
}

fn move_folder_in(base: &Path) {
    let (old, new) = (base.join("victory"), base.join("dilih"));
    if !new.exists() && old.is_dir() {
        let _ = std::fs::rename(old, new);
    }
}

/// The `VICTORY_*` settings that `DILIH_*` variables stand for: DILIH's
/// names for the same switches (`DILIH_X=1` sets `VICTORY_X=1`, and wins
/// over it). The code reads the `VICTORY_*` names, as upstream does.
pub fn dilih_aliases(
    vars: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
    vars.into_iter()
        .filter_map(|(k, v)| {
            let rest = k.to_str()?.strip_prefix("DILIH_")?;
            (!rest.is_empty()).then(|| (format!("VICTORY_{rest}").into(), v))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn dilih_names_stand_for_victory_switches() {
        let vars = [
            (OsString::from("DILIH_PRESS_FILE"), OsString::from("a.txt")),
            (OsString::from("VICTORY_LOG"), OsString::from("info")),
            (OsString::from("DILIH_"), OsString::from("x")),
            (OsString::from("PATH"), OsString::from("p")),
        ];
        assert_eq!(
            dilih_aliases(vars),
            vec![(
                OsString::from("VICTORY_PRESS_FILE"),
                OsString::from("a.txt")
            )]
        );
    }

    #[test]
    fn the_old_folder_moves_only_when_asked() {
        let base = std::env::temp_dir().join(format!("dilih-product-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("victory").join("data")).unwrap();
        std::fs::write(base.join("victory").join("data").join("save"), b"s").unwrap();
        // asking where the folder is moves nothing
        assert_eq!(product_dir(&base), base.join("victory"));
        assert!(base.join("victory").is_dir());
        move_folder_in(&base);
        assert!(base.join("dilih").join("data").join("save").is_file());
        assert!(!base.join("victory").exists());
        assert_eq!(product_dir(&base), base.join("dilih"));
        move_folder_in(&base);
        assert!(base.join("dilih").is_dir());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn environment_overrides_file() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FilePaths::default();
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(|| value.clone());
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../dilih.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }
}
