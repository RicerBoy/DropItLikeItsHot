//! The settings menu over the game: toggled with F10, driven by a pad's
//! d-pad or left stick, A, B, Y and the shoulders, or by the keyboard's
//! arrows, Enter, Escape, Delete, Tab and the page keys
//! (`crate::modules::gameinput` gives the buttons held at each of its
//! polls). While it is open, and until everything is let go after it
//! closes, the title is given no pad or keyboard input. Drawn by
//! `larp_gpu::overlay` (its `menu`): pages by topic in a rail, the page's
//! rows, the selected row's description and the pad's prompts.
//!
//! Up and down move between rows; left and right (or A) start choosing the
//! row's value and step it, A sets it, B cancels; Y sets the default; the
//! shoulders change the page; B closes.

use std::time::{Duration, Instant};

use larp_game::settings::{Page, TOPICS, Target, Topic, When, World};
use larp_gpu::overlay::{self, Menu as View, MenuRow, Pad, Tag, VISIBLE_ROWS};

use super::{Pick, QUEUED, State, file, save, state};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// Not the menu's: F7 (`LARP_FIRST_PERSON_KEY`) switches the `first_person` option, menu open or not.
pub const FIRST_PERSON: u32 = 0x200;
/// The selected option back to its default (Y, Delete, Backspace).
pub const DEFAULT: u32 = 0x400;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

/// The pages: one for each topic, then About.
const PAGES: usize = TOPICS.len() + 1;

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    page: usize,
    /// Per page: the row the cursor is on and the first one shown.
    cursor: [usize; PAGES],
    top: [usize; PAGES],
    /// While a value is being chosen: its index in the option's picks
    /// (0 the default).
    edit: Option<usize>,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    /// Closed, and the title gets nothing until all is let go.
    swallow: bool,
    /// A line for the next panel (a refused change, the log folder opened), and whether it warns.
    note: Option<(String, bool)>,
    /// The prompts' pad, found as the menu opens.
    playstation: bool,
}

/// A row of a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Item {
    /// An option, by index into the state's.
    Opt(usize),
    OpenLog,
    /// The add-ons the game asked about and those granted (read only; the
    /// launcher's Owned add-ons row or settings.ini's `owned_addons` sets them).
    OwnedAddons,
    Version,
    /// The World page's Clear weather (Skodar's): the weather back to the game's own cycle now.
    ClearWeather,
}

/// The rows of page `page`: a topic's options (not one given at the launch
/// alone), in the table's order; About's two.
fn items(s: &State, page: usize) -> Vec<Item> {
    match TOPICS.get(page) {
        Some(&topic) => {
            let mut list: Vec<Item> =
                (0..s.opts.len()).filter(|&i| s.opts[i].def.topic() == topic && !s.opts[i].def.at_launch()).map(Item::Opt).collect();
            // Clear weather under Weather lasts.
            if let Some(at) = list.iter().position(|&i| matches!(i, Item::Opt(o) if s.opts[o].def.target == Target::World(World::WeatherHold))) {
                list.insert(at + 1, Item::ClearWeather);
            }
            list
        }
        None => vec![Item::OpenLog, Item::OwnedAddons, Item::Version],
    }
}

fn page_name(page: usize) -> &'static str {
    TOPICS.get(page).map_or("About", |t| t.name())
}

/// The Owned add-ons row's text: each add-on the game asked about, granted
/// or not, and where the owned ones are set.
fn owned_addons_about(asked: &[(String, bool)]) -> String {
    let each: Vec<String> = asked.iter().map(|(id, owned)| format!("{id} {}", if *owned { "granted" } else { "not owned" })).collect();
    format!(
        "{} Add-ons you own on your Xbox account go in the launcher's Owned add-ons row (store ids, commas between; settings.ini's owned_addons), taken at the next start.",
        if each.is_empty() { "The game has asked about no add-on yet.".to_owned() } else { format!("Asked: {}.", each.join(", ")) }
    )
}

/// larp-dilih's version, as the launcher gives it (`LARP_VERSION`), else this build's own (the
/// workspace's crate version, started without the launcher).
fn version() -> String {
    std::env::var("LARP_VERSION").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned())
}

/// The header's version: [`version`], and in a developer's run (`LARP_DEV=1`, every settings guard
/// off) that it is one.
fn header_version(version: &str, dev: bool) -> String {
    if dev { format!("{version} (dev mode: settings unlocked)") } else { version.to_owned() }
}

/// Where the open-the-log-folder row points: the launcher's log folder
/// (`LARP_LOG_DIR`), else the settings file's.
fn log_folder(s: &State) -> std::path::PathBuf {
    std::env::var_os("LARP_LOG_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| s.path.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_default()
}

/// Where `pick` stands in an option's picks: the default first.
fn index(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

fn pick(index: usize) -> Pick {
    index.checked_sub(1)
}

/// Whether the prompts are PlayStation's: the `button_prompts` option (or
/// `LARP_PROMPTS`) as the run took it, else a PlayStation pad connected now.
fn playstation(s: &State) -> bool {
    let chosen = s.opts.iter().find(|o| o.def.target == Target::Pad(larp_game::settings::PadPart::Prompts)).and_then(|o| {
        o.env.as_ref().map(|e| e.0.to_ascii_lowercase()).or_else(|| o.running.map(|i| o.def.choices[i].text.to_owned()))
    });
    match chosen.as_deref() {
        Some("playstation" | "ps" | "dualsense") => true,
        Some("xbox" | "keys" | "keycaps" | "keyboard" | "kb") => false,
        _ => crate::modules::gameinput::playstation_pad_present(),
    }
}

/// The menu's share of a poll of the input: `held`, the actions held now,
/// and whether anything at all is pressed. True if the title is to get no
/// input from this poll.
pub fn input(held: u32, anything: bool) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & FIRST_PERSON != 0
        && let Some(o) = s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
    {
        // Its choices are off, on.
        change(s, o, Some(usize::from(!crate::firstperson::on())), true);
        if s.menu.open {
            show(s);
        }
    }
    // LARP_OVERLAY=0: no menu is drawn, so none opens (an unseen one would take the input).
    if pressed & TOGGLE != 0 && overlay::enabled() {
        if s.menu.open {
            close(s);
        } else {
            s.menu.open = true;
            s.menu.swallow = false;
            s.menu.playstation = playstation(s);
            show(s);
        }
        return true;
    }
    if !s.menu.open {
        if s.menu.swallow && anything {
            return true;
        }
        s.menu.swallow = false;
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    if act != 0 {
        act_on(s, act);
        if s.menu.open {
            show(s);
        }
    }
    true
}

fn close(s: &mut State) {
    s.menu.open = false;
    s.menu.edit = None;
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.swallow = true;
    overlay::hide();
}

/// The number option `key` asks for as it stands: the environment's, else the file's, else the
/// title's own as the layer lets it run (`super::floor`; `None`: the default where the title's is
/// not known), for [`super::coherent::idle`].
fn asked(s: &State, key: &str) -> Option<f64> {
    let o = s.opts.iter().find(|o| o.def.key == key)?;
    if let Some((_, v)) = &o.env {
        return Some(*v);
    }
    let wanted = o.wanted.map(|i| o.def.choices[i].value);
    match o.title {
        Some(title) => super::floor(key, wanted, title).or(wanted).or(Some(title)),
        None => wanted,
    }
}

/// Why option `o` can do nothing as the other options stand ([`super::coherent::idle`]): its row is
/// greyed out and its value is left alone.
fn idle(s: &State, o: usize) -> Option<super::coherent::Idle> {
    super::coherent::idle(s.opts[o].def.key, &|k| asked(s, k))
}

/// Whether option `o` is fixed by the environment (then not changed here).
fn fixed(s: &State, o: usize) -> Option<&'static str> {
    s.opts[o].def.env.filter(|_| s.opts[o].env.is_some())
}

fn act_on(s: &mut State, act: u32) {
    let page = s.menu.page;
    let list = items(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let Some(&item) = list.get(at) else { return };
    s.menu.note = None;
    if let (Some(e), Item::Opt(o)) = (s.menu.edit, item) {
        let n = s.opts[o].def.choices.len() + 1;
        if act & LEFT != 0 {
            s.menu.edit = Some(step(s, o, e, n - 1));
            return;
        } else if act & RIGHT != 0 {
            s.menu.edit = Some(step(s, o, e, 1));
            return;
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            change(s, o, pick(e), true);
            return;
        } else if act & BACK != 0 {
            s.menu.edit = None;
            return;
        }
        // Anything else lets the choice go and does what it does.
        s.menu.edit = None;
    }
    if act & UP != 0 {
        s.menu.cursor[page] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[page] = (at + 1) % list.len();
    } else if act & PREV_PAGE != 0 {
        s.menu.page = (page + PAGES - 1) % PAGES;
    } else if act & NEXT_PAGE != 0 {
        s.menu.page = (page + 1) % PAGES;
    } else if act & (LEFT | RIGHT | CONFIRM | DEFAULT) != 0 {
        match item {
            Item::Opt(o) => match fixed(s, o) {
                // A greyed-out row: nothing changes, and no frame reset is asked for.
                _ if let Some(i) = idle(s, o) => {
                    s.menu.note = Some((format!("{} Kept as {} for when it applies.", i.why, s.opts[o].text(s.opts[o].wanted)), false));
                }
                Some(var) => s.menu.note = Some((format!("Fixed by {var} in the environment: not changed here."), true)),
                None if act & DEFAULT != 0 => change(s, o, None, true),
                None => {
                    let n = s.opts[o].def.choices.len() + 1;
                    let e = index(s.opts[o].wanted);
                    s.menu.edit = Some(match act {
                        a if a & LEFT != 0 => step(s, o, e, n - 1),
                        a if a & RIGHT != 0 => step(s, o, e, 1),
                        _ => e,
                    });
                }
            },
            Item::OpenLog if act & CONFIRM != 0 => {
                let dir = log_folder(s);
                s.menu.note = Some(match std::process::Command::new("explorer.exe").arg(&dir).spawn() {
                    Ok(_) => (format!("Opened {} in Explorer.", dir.display()), false),
                    Err(e) => (format!("{} could not be opened ({e}).", dir.display()), true),
                });
            }
            Item::ClearWeather if act & CONFIRM != 0 => clear_weather(s),
            Item::OpenLog | Item::OwnedAddons | Item::Version | Item::ClearWeather => {}
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    // The cursor's row stays in view.
    let page = s.menu.page;
    let at = s.menu.cursor[page];
    s.menu.top[page] = in_view(s.menu.top[page], at);
}

/// The next place from `e` by `by` (1 right, the list's length less one left) in option `o`'s list
/// (0: default) that the menu offers: not what the card cannot run (`super::coherent::offered`).
fn step(s: &State, o: usize, e: usize, by: usize) -> usize {
    let def = s.opts[o].def;
    let n = def.choices.len() + 1;
    let card = super::coherent::Card {
        nvidia: larp_gpu::vendor::nvidia_features(),
        dlss: larp_gpu::vendor::dlss_card(),
        dlss_fg: larp_gpu::vendor::dlss_fg_card(),
    };
    let mut at = e;
    for _ in 0..n {
        at = (at + by) % n;
        if at == 0 || super::coherent::offered(def.key, def.choices[at - 1].value, card) {
            return at;
        }
    }
    e
}

/// Clear weather: Weather back to the game's (written to the file) unless the environment fixes
/// it; either way the weather held now goes back to the game's own cycle.
fn clear_weather(s: &mut State) {
    let fixed = match s.opts.iter().position(|o| o.def.target == Target::World(World::Weather)) {
        Some(w) if s.opts[w].env.is_none() => {
            change(s, w, None, true);
            None
        }
        Some(w) => s.opts[w].def.env,
        None => None,
    };
    crate::world::release();
    println!("settings       menu: clear_weather: the weather back to the game's own cycle");
    s.menu.note = Some((
        match fixed {
            None => "Weather given back to the game's own cycle.".to_owned(),
            Some(var) => format!("Weather given back to the game's own cycle ({var} sets it again at the next start)."),
        },
        false,
    ));
}

/// The first row shown so that row `at` is in view, from `top`.
fn in_view(top: usize, at: usize) -> usize {
    if at < top {
        at
    } else if at >= top + VISIBLE_ROWS {
        at + 1 - VISIBLE_ROWS
    } else {
        top
    }
}

/// The file's value of option `o` becomes `to`: written to the file at
/// once (unless not `write`, the settings script's), and given to the title at once or at the next start.
pub(super) fn change(s: &mut State, o: usize, to: Pick, write: bool) {
    let opt = &mut s.opts[o];
    if opt.wanted == to {
        return;
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    opt.wanted = to;
    let text = to.map_or("default", |i| def.choices[i].text);
    s.file.set(def.key, text, def.page);
    let saved = match write.then(|| save(&s.path, &s.file.text())) {
        None => "not written (LARP_SETTINGS_SCRIPT)".to_owned(),
        Some(Ok(())) => format!("written to {}", s.path.display()),
        Some(Err(e)) => format!("not written to {} ({e})", s.path.display()),
    };
    let opt = &mut s.opts[o];
    let when = match opt.when(s.live) {
        w @ (When::Now | When::Reset) if !def.target.in_block() => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
            if w == When::Now { "at once, by the layer" } else { "at the title's frame reset, which the layer asks for" }
                .to_owned()
        }
        w @ (When::Now | When::Reset) => {
            opt.queued = Some(to);
            QUEUED.store(true, std::sync::atomic::Ordering::Release);
            if w == When::Now { "at once" } else { "at once, by the title's frame reset" }.to_owned()
        }
        When::Start(why) | When::Restart(why) => format!("at the next start ({why})"),
    };
    println!("settings       menu: {} {} -> {}, {when}; {saved}", def.key, was, opt.text(to));
    if matches!(def.target, Target::Upscaler | Target::UpscalerScale | Target::FrameGeneration | Target::FrameGenerator) {
        super::cohere(&mut s.opts, true);
    }
    super::fingerprint(&s.opts);
}

/// The menu as it stands, shown from the next present.
fn show(s: &State) {
    let page = s.menu.page;
    let list = items(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let ps = s.menu.playstation;
    let rows = list
        .iter()
        .enumerate()
        .map(|(i, &item)| match item {
            Item::Opt(o) => {
                let opt = &s.opts[o];
                let mut tags = Vec::new();
                if matches!(opt.when(s.live), When::Start(_) | When::Restart(_)) {
                    tags.push(Tag::Restart);
                }
                if opt.def.page == Page::Untested {
                    tags.push(Tag::Untested);
                }
                if opt.env.is_some() {
                    tags.push(Tag::Env);
                }
                let value = match (&opt.env, s.menu.edit.filter(|_| i == at)) {
                    (Some((text, _)), _) => text.clone(),
                    (None, Some(e)) => opt.text(pick(e)),
                    (None, None) => opt.text(opt.wanted),
                };
                let idle = idle(s, o).map(|i| i.short.to_owned());
                MenuRow { label: opt.def.label.to_owned(), tags, arrows: opt.env.is_none() && idle.is_none(), value, idle }
            }
            Item::OpenLog => MenuRow {
                label: "Open the log folder".into(),
                tags: Vec::new(),
                value: if ps { "press \u{2715}" } else { "press A" }.into(),
                arrows: false,
                idle: None,
            },
            Item::OwnedAddons => {
                let asked = crate::modules::xstore::asked();
                let granted = asked.iter().filter(|(_, owned)| *owned).count();
                MenuRow { label: "Owned add-ons".into(), tags: Vec::new(), value: format!("{granted} of {} asked", asked.len()), arrows: false, idle: None }
            }
            Item::Version => MenuRow { label: "Version".into(), tags: Vec::new(), value: version(), arrows: false, idle: None },
            Item::ClearWeather => MenuRow {
                label: "Clear weather".into(),
                tags: Vec::new(),
                value: if ps { "press \u{2715}" } else { "press A" }.into(),
                arrows: false,
                idle: None,
            },
        })
        .collect();
    let (about_title, about, mut status, mut warn) = match list.get(at) {
        Some(&Item::Opt(o)) => {
            let opt = &s.opts[o];
            let (status, warn) = match (&opt.env, opt.def.env) {
                _ if let Some(i) = idle(s, o) => (i.why.to_owned(), false),
                (Some((text, _)), Some(var)) => (format!("Fixed by {var}={text} in the environment; the file's value is not used."), false),
                _ if s.manager.is_none() && opt.def.target.in_block() => {
                    ("No hooks for this build: the title's settings are not changed.".to_owned(), true)
                }
                _ => {
                    let when = opt.when(s.live);
                    let running = if opt.wanted != opt.running && !matches!(when, When::Now | When::Reset) {
                        format!("This run: {}.", opt.text(opt.running))
                    } else {
                        super::ours_status(opt.def.target)
                    };
                    (format!("{} {running}", file::when(when)).trim_end().to_owned(), false)
                }
            };
            let about = match s.menu.edit {
                Some(_) => format!("{} Now: {}.", opt.def.about, opt.text(opt.wanted)),
                None => opt.def.about.to_owned(),
            };
            (opt.def.label.to_owned(), about, status, warn)
        }
        Some(Item::OpenLog) => (
            "Open the log folder".to_owned(),
            format!("Opens {} in Explorer: one log a run, for bug reports.", log_folder(s).display()),
            String::new(),
            false,
        ),
        Some(Item::OwnedAddons) => (
            "Owned add-ons".to_owned(),
            owned_addons_about(&crate::modules::xstore::asked()),
            String::new(),
            false,
        ),
        Some(Item::Version) => (
            "Version".to_owned(),
            "larp-dilih: CNF's larp, DropItLikeItsHot's work and the community's fixes. GPL-3.0-or-later.".to_owned(),
            String::new(),
            false,
        ),
        Some(Item::ClearWeather) => (
            "Clear weather".to_owned(),
            "The weather goes back to the game's own cycle now, and Weather to the game's.".to_owned(),
            crate::world::status(crate::world::Line::Weather),
            false,
        ),
        None => (String::new(), String::new(), String::new(), false),
    };
    if let Some((note, w)) = &s.menu.note {
        (status, warn) = (note.clone(), *w);
    }
    let topic = TOPICS.get(page).copied();
    overlay::show_menu(View {
        version: header_version(&version(), larp_core::sense::dev()),
        pages: (0..PAGES).map(|p| page_name(p).to_owned()).collect(),
        page,
        title: page_name(page).to_owned(),
        hint: match topic {
            None => format!("larp-dilih {}", version()),
            // A developer's run offers the values that break shadows too.
            Some(Topic::RayTracing) if larp_core::sense::dev() => "Dev mode: every value is offered, the ones that break shadows too".to_owned(),
            Some(t) => t.hint().to_owned(),
        },
        rows,
        selected: at,
        top: s.menu.top[page].min(at),
        editing: s.menu.edit.is_some(),
        about_title,
        about,
        status,
        warn,
        pad: if ps { Pad::PlayStation } else { Pad::Xbox },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cursor_stays_in_view() {
        assert_eq!(in_view(0, 0), 0);
        assert_eq!(in_view(0, VISIBLE_ROWS - 1), 0);
        assert_eq!(in_view(0, VISIBLE_ROWS), 1);
        assert_eq!(in_view(5, 2), 2);
        assert_eq!(in_view(3, 20), 21 - VISIBLE_ROWS);
    }

    #[test]
    fn every_option_of_the_file_is_on_exactly_one_page() {
        use larp_game::settings::SETTINGS;
        let menu: Vec<&str> = SETTINGS.iter().filter(|s| !s.at_launch()).map(|s| s.key).collect();
        let mut on_pages = Vec::new();
        for t in TOPICS {
            on_pages.extend(SETTINGS.iter().filter(|s| !s.at_launch() && s.topic() == t).map(|s| s.key));
        }
        on_pages.sort_unstable();
        let mut want = menu.clone();
        want.sort_unstable();
        assert_eq!(on_pages, want);
        assert_eq!(PAGES, 10);
        assert_eq!(page_name(PAGES - 1), "About");
    }

    /// The menu's state over the table's options, at their defaults but for `wanted`.
    fn state_with(wanted: &[(&str, &str)]) -> State {
        state_of(wanted, |def| def)
    }

    /// [`state_with`] over the table's options as `of` makes them.
    fn state_of(wanted: &[(&str, &str)], of: impl Fn(&'static larp_game::settings::Setting) -> &'static larp_game::settings::Setting) -> State {
        let opts = larp_game::settings::SETTINGS
            .iter()
            .map(of)
            .map(|def| {
                let pick = wanted.iter().find(|(k, _)| *k == def.key).map(|(_, text)| def.choices.iter().position(|c| c.text == *text).unwrap());
                super::super::Opt { def, wanted: pick, running: pick, queued: None, title: None, env: None }
            })
            .collect();
        State {
            path: std::env::temp_dir().join("larp-f10-rows-test-never-written.ini"),
            file: file::File::parse(""),
            opts,
            menu: Menu::default(),
            manager: None,
            live: true,
            applied: true,
        }
    }

    /// The cursor on option `key`'s row of its page.
    fn on_row(s: &mut State, key: &str) -> usize {
        let o = s.opts.iter().position(|o| o.def.key == key).unwrap();
        let page = TOPICS.iter().position(|&t| t == s.opts[o].def.topic()).unwrap();
        s.menu.page = page;
        s.menu.cursor[page] = items(s, page).iter().position(|&i| i == Item::Opt(o)).unwrap();
        o
    }

    #[test]
    fn a_greyed_out_row_takes_no_change_and_keeps_its_value() {
        let mut s = state_with(&[("upscaler", "off"), ("upscaler_mode", "ultra quality")]);
        let mode = on_row(&mut s, "upscaler_mode");
        let ultra = s.opts[mode].wanted;
        assert_eq!(idle(&s, mode).map(|i| i.short), Some("needs an upscaler"));
        for press in [LEFT, RIGHT, CONFIRM, DEFAULT] {
            act_on(&mut s, press);
            assert_eq!(s.menu.edit, None, "no value is chosen on a greyed-out row");
            assert_eq!(s.opts[mode].wanted, ultra, "kept");
            assert_eq!(s.opts[mode].queued, None, "nothing for the title");
            let note = &s.menu.note.as_ref().expect("says why").0;
            assert!(note.starts_with("Needs an upscaler") && note.contains("ultra quality"), "{note}");
        }
        assert!(!s.path.exists(), "the file was not written");
        // With an upscaler the row works again, the value chosen as it was.
        let up = s.opts.iter().position(|o| o.def.key == "upscaler").unwrap();
        s.opts[up].wanted = Some(1);
        assert_eq!(idle(&s, mode), None);
        assert_eq!(s.opts[mode].text(s.opts[mode].wanted), "ultra quality");
    }

    #[test]
    fn the_rows_a_rule_greys_out_follow_the_file() {
        let s = state_with(&[("hdr_tonemap", "renodrt"), ("frame_generation", "2x"), ("weather", "sunny")]);
        let row = |key: &str| idle(&s, s.opts.iter().position(|o| o.def.key == key).unwrap()).map(|i| i.short);
        assert_eq!(row("upscaler_mode"), None, "the default upscaler is DLSS or FSR");
        assert_eq!(row("scaling_mode"), Some("only with upscaler off"));
        assert_eq!(row("frame_generator"), None);
        assert_eq!(row("hdr_peak_nits"), None);
        assert_eq!(row("season"), None);
        assert_eq!(row("first_person_fov"), Some("needs first person"));
        let s = state_with(&[]);
        let row = |key: &str| idle(&s, s.opts.iter().position(|o| o.def.key == key).unwrap()).map(|i| i.short);
        assert_eq!(row("frame_generator"), Some("needs frame generation"));
        assert_eq!(row("hdr_vignette"), Some("needs a tone mapper"));
        assert_eq!(row("weather_hold"), Some("needs a weather"));
        assert_eq!(row("upscaler"), None);
    }

    /// What RIGHT steps through on option `key`'s row from `from`, in a developer's run (`dev`) or not.
    fn steps(dev: bool, key: &str, from: &str) -> Vec<String> {
        larp_core::sense::dev_for_this_thread(Some(dev));
        let mut s = state_of(&[(key, from)], super::super::unlocked);
        larp_core::sense::dev_for_this_thread(None);
        let o = on_row(&mut s, key);
        let n = s.opts[o].def.choices.len() + 1;
        (0..n)
            .map(|_| {
                act_on(&mut s, RIGHT);
                s.opts[o].text(s.menu.edit.and_then(pick))
            })
            .collect()
    }

    #[test]
    fn a_developers_run_offers_every_value_in_f10() {
        assert_eq!(steps(true, "rt_local_shadows", "medium"), ["high", "ultra", "title", "low", "medium"]);
        assert_eq!(steps(false, "rt_local_shadows", "medium"), ["title", "medium"]);
        assert_eq!(steps(true, "shadow_soft_shadows", "low"), ["medium", "high", "ultra", "title", "low"]);
        assert_eq!(steps(false, "shadow_soft_shadows", "low"), ["title", "low"]);
        assert_eq!(steps(true, "rt_directional_shadows", "medium"), ["high", "ultra", "title", "low", "medium"]);
        assert_eq!(steps(true, "global_illumination_quality", "high"), ["ultra", "title", "low", "medium", "high"]);
        assert_eq!(steps(false, "global_illumination_quality", "high"), ["title", "low", "medium", "high"]);
    }

    #[test]
    fn the_header_says_dev_mode_only_in_a_developers_run() {
        assert_eq!(header_version("1.3.0", false), "1.3.0");
        assert_eq!(header_version("1.3.0", true), "1.3.0 (dev mode: settings unlocked)");
    }

    #[test]
    fn the_owned_addons_row_names_each_asked() {
        assert!(owned_addons_about(&[]).starts_with("The game has asked about no add-on yet."));
        let t = owned_addons_about(&[("9PN4LLBR8RCH".into(), true), ("9ABCDEFGHIJK".into(), false)]);
        assert!(t.starts_with("Asked: 9PN4LLBR8RCH granted, 9ABCDEFGHIJK not owned."), "{t}");
    }
}
