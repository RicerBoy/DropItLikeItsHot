//! One allowlist for the launcher and F10. Never extends the title's accepted choices.
use std::sync::OnceLock;

use super::{Pick, State};
use larp_game::settings::{GRAPHICS_FIELDS, SETTINGS, Setting};

pub(super) fn definitions(extended: bool) -> impl Iterator<Item = &'static Setting> {
    SETTINGS.iter().chain(if extended { GRAPHICS_FIELDS } else { &[] })
}

pub(super) fn extra(key: &str) -> bool {
    GRAPHICS_FIELDS.iter().any(|s| s.key == key)
}

pub(super) fn starting_view() -> Option<bool> {
    larp_core::switch::on("LARP_GRAPHICS_CONTROLS").then(|| {
        let advanced = std::env::var("LARP_GRAPHICS_VIEW").is_ok_and(|v| v.trim().eq_ignore_ascii_case("advanced"));
        tracing::info!("graphics controls: starting in {}", if advanced { "Advanced" } else { "Simple" });
        advanced
    })
}

pub(super) struct Row {
    pub key: &'static str,
    pub label: &'static str,
    pub about: &'static str,
    pub simple: bool,
}

pub(super) const MEMBERS: [&str; 5] = ["rt_directional_shadows", "rt_local_shadows", "bvh_quality", "rt_dynamic_shadows", "rt_lod_light_shadows"];

pub(super) struct Preset {
    pub name: &'static str,
    pub values: [&'static str; 5],
}

#[derive(Default)]
struct Catalog {
    rows: Vec<Row>,
    presets: Vec<Preset>,
    notes: Vec<(&'static str, &'static str)>,
}

const SOURCE: &str = include_str!("graphics.txt");

fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut data = Catalog::default();
        for line in SOURCE.lines().filter(|s| !s.starts_with('#') && !s.is_empty()) {
            let fields: Vec<_> = line.split('|').collect();
            match fields.as_slice() {
                ["note", key, note] => data.notes.push((key, note)),
                ["preset", name, values] => {
                    let values = values.split_whitespace().collect::<Vec<_>>().try_into().expect("five RT values");
                    data.presets.push(Preset { name, values });
                }
                [mode, key, label, _, _, about] => data.rows.push(Row { key, label, about, simple: *mode == "simple" }),
                _ => unreachable!("invalid graphics row"),
            }
        }
        data
    })
}

pub(super) fn row(key: &str) -> Option<&'static Row> {
    catalog().rows.iter().find(|r| r.key == key)
}

pub(super) fn note(key: &str) -> Option<&'static str> {
    catalog().notes.iter().find_map(|&(k, text)| (k == key).then_some(text))
}

pub(super) fn presets() -> &'static [Preset] {
    &catalog().presets
}

pub(super) fn current(s: &State) -> Option<usize> {
    let current = MEMBERS.map(|k| {
        let opt = s.opts.iter().find(|o| o.def.key == k)?;
        Some(opt.wanted.map_or("default", |i| opt.def.choices[i].text))
    });
    presets().iter().position(|p| p.values.map(Some) == current)
}

impl Preset {
    pub fn preview(&self) -> String {
        let [sun, lamps, geometry, moving, distant] = self.values;
        format!("Sun {sun}, lamps {lamps}, geometry {geometry}, moving shadows {moving}, distant lights {distant}. GI and reflections stay as set.")
    }

    // Resolve the entire group before changing any setting. No partial presets.
    pub fn changes(&self, s: &State) -> Option<Vec<(usize, Pick)>> {
        MEMBERS
            .into_iter()
            .zip(self.values)
            .map(|(key, value)| {
                let (o, opt) = s.opts.iter().enumerate().find(|(_, opt)| opt.def.key == key)?;
                if opt.env.is_some() {
                    return None;
                }
                let to = if value == "default" { None } else { Some(opt.def.choices.iter().position(|c| c.text == value)?) };
                Some((o, to))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_game::settings::When;

    #[test]
    fn four_native_controls_are_advanced_experiments() {
        for (key, choices) in [
            ("ambient_lighting_quality", "low medium high ultra"),
            ("particle_lighting_quality", "low medium high ultra"),
            ("volumetrics_raymarch_quality", "low medium high ultra"),
            ("sharpen_enabled", "off on"),
        ] {
            assert!(!SETTINGS.iter().any(|s| s.key == key), "legacy options changed for {key}");
            assert!(SOURCE.lines().any(|l| l.starts_with(&format!("experimental|{key}|")) && l.split('|').nth(4) == Some(choices)), "{key}");
            assert!(!row(key).unwrap().simple);
        }
    }

    #[test]
    fn opt_in_fields_have_disjoint_storage_and_reject_values_outside_the_native_menu() {
        use larp_game::settings::{BLOCK_SIZE, Kind, Target};
        use super::super::{Opt, get, put};
        let all = definitions(true).collect::<Vec<_>>();
        assert_eq!(definitions(false).count(), SETTINGS.len());
        assert_eq!(all.len(), SETTINGS.len() + 4);
        for d in &all[SETTINGS.len()..] {
            let Target::Field { at, kind } = d.target else { panic!("{}", d.key) };
            let width = |k| if k == Kind::Bool { 1 } else { 4 };
            let end = at + width(kind);
            assert!(end <= BLOCK_SIZE);
            for other in &all {
                if other.key != d.key && let Target::Field { at: start, kind: k } = other.target {
                    assert!(start >= end || start + width(k) <= at, "{} overlaps {}", d.key, other.key);
                }
            }
            let mut data = [0x55u8; BLOCK_SIZE];
            let mut opt = Opt { def: d, wanted: Some(0), running: Some(0), queued: Some(Some(0)), title: None, env: None, refused: false };
            for c in d.choices {
                // SAFETY: a full block, and checked field bounds above.
                unsafe {
                    put(data.as_mut_ptr(), d.target, c.value);
                    assert!(opt.accepts(get(data.as_ptr(), d.target).unwrap()));
                }
            }
            assert!(data[..at].iter().chain(&data[end..]).all(|&b| b == 0x55));
            assert!(!opt.accepts(d.choices.len() as f64));
            assert!(opt.refused && opt.running.is_none() && opt.queued.is_none());
            assert_eq!(opt.wanted, Some(0));
            assert!(!opt.accepts(0.0), "refused until restart");
        }
    }

    #[test]
    fn guidance_does_not_unlock_developer_settings() {
        let mut seen = std::collections::HashSet::new();
        for line in SOURCE.lines().filter(|s| s.starts_with("note|")) {
            let fields: Vec<_> = line.split('|').collect();
            assert_eq!(fields.len(), 3);
            let key = fields[1];
            assert!(seen.insert(key), "{key}");
            assert!(SETTINGS.iter().any(|s| s.key == key && s.experimental()), "{key}");
            assert!(row(key).is_none() && !fields[2].is_empty(), "{key}");
            assert_eq!(note(key), Some(fields[2]));
        }
        assert_eq!(seen.len(), 16);
    }

    #[test]
    fn shared_rows_match_the_title_settings_and_holdbacks() {
        let mut seen = std::collections::HashSet::new();
        for spec in SOURCE.lines().filter(|s| !s.starts_with('#') && !s.is_empty() && !s.starts_with("preset|") && !s.starts_with("note|")) {
            let fields: Vec<_> = spec.split('|').collect();
            let key = fields[1];
            let def = definitions(true).find(|d| d.key == key).unwrap();
            assert!(seen.insert(key), "{key}");
            assert!(matches!(fields[0], "simple" | "advanced" | "experimental"));
            assert_eq!(def.experimental(), fields[0] == "experimental", "{key}");
            assert_eq!(def.choices, def.all_choices(), "{key} is restricted");
            let timing = match def.when {
                When::Now => "now",
                When::Reset => "reset",
                When::Restart(_) => "restart",
                When::Start(_) => panic!("launch-only row {key}"),
            };
            assert_eq!(fields[3], timing, "{key}");
            assert_eq!(fields[4].split_whitespace().collect::<Vec<_>>(), def.choices.iter().map(|c| c.text).collect::<Vec<_>>(), "{key}");
            // The launcher also accepts numeric ini choices. Only the denoiser is out of order.
            for (i, c) in def.choices.iter().enumerate() {
                let n = if key == "rt_clarity" { [0, 1, 3, 4, 2, 5][i] } else { i };
                assert_eq!(c.value, n as f64, "{key} {}", c.text);
            }
            assert!(!row(key).unwrap().about.is_empty());
        }
        assert_eq!(presets().iter().map(|p| p.name).collect::<Vec<_>>(), ["auto", "ultra", "high", "medium", "low"]);
        for p in presets() {
            for (key, value) in MEMBERS.into_iter().zip(p.values) {
                let def = SETTINGS.iter().find(|d| d.key == key).unwrap();
                assert!(value == "default" || def.choices.iter().any(|c| c.text == value), "{} {key}", p.name);
            }
        }
    }
}
