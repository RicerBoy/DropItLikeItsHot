//! Whether the title's photo mode is up, for its mouse and keyboard defaults (#460,
//! `gameinput::mnk`): there the mouse buttons zoom (left LT, right RT) and the mouse
//! turns the right stick (the angle) while Mouse4 is held, with `LARP_PHOTO_MODE_KEYS=1` (off by
//! default since 1.5 RC11: the photo mode detection is not proven yet).
//!
//! The pause menu's Photo Mode item ends in a script event the pause menu dispatches
//! (`exitgame`'s slot sees every such event, [`script_event`]). After it the pause menu
//! closes while the title stays on a screen of its own (photo mode counts as a menu:
//! `mouselook::menu_or_paused`): that screen is taken as photo mode until the title
//! leaves it (the pause menu again, the world, the map, the frontend, a load).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// The title's screen as photo mode's detection sees it ([`crate::mouselook::photo_screen`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Screen {
    /// Play: no menu or pause.
    World,
    /// The pause menu shows.
    PauseMenu,
    /// Another of the title's menu screens (photo mode is one).
    OtherMenu,
    /// The map, the frontend, or no player (a load).
    Away,
}

/// A pause menu event is followed by its screen this long at most.
const ASK_MS: u64 = 5_000;

/// joaat of the names the photo mode event may carry; any other event of the pause menu
/// (but Exit Game) is taken too, if photo mode's screen follows it.
const PHOTO_EVENTS: [&str; 6] = ["PHOTO_MODE", "ENTER_PHOTO_MODE", "OPEN_PHOTO_MODE", "START_PHOTO_MODE", "LAUNCH_PHOTO_MODE", "PHOTOMODE"];

/// Photo mode's detection: since when an event asked for it (ms), and whether it is up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Photo {
    asked: Option<u64>,
    on: bool,
}

impl Photo {
    /// The state at `now_ms` with the title on `screen`.
    fn step(mut self, now_ms: u64, screen: Screen) -> Self {
        if self.on {
            self.on = screen == Screen::OtherMenu;
            return self;
        }
        let Some(asked) = self.asked else { return self };
        if now_ms.saturating_sub(asked) > ASK_MS || matches!(screen, Screen::World | Screen::Away) {
            self.asked = None;
        } else if screen == Screen::OtherMenu {
            self.asked = None;
            self.on = true;
        }
        self
    }
}

static STATE: Mutex<Photo> = Mutex::new(Photo { asked: None, on: false });
/// [`active`]'s last answer, for the log of its changes.
static WAS_ON: AtomicBool = AtomicBool::new(false);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn joaat(s: &str) -> u32 {
    let mut h: u32 = 0;
    for b in s.bytes().map(|b| b.to_ascii_lowercase()) {
        h = h.wrapping_add(u32::from(b));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Photo mode's keyboard and mouse defaults are wanted: mouse and keyboard on and
/// `LARP_PHOTO_MODE_KEYS` on (off by default).
pub fn keys_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::modules::gameinput::mnk_enabled() && dilih_core::switch::on("LARP_PHOTO_MODE_KEYS"))
}

/// The pause menu dispatched the script event `hash` (not Exit Game's).
pub(crate) fn script_event(hash: u32) {
    if !keys_wanted() {
        return;
    }
    let named = PHOTO_EVENTS.iter().find(|n| joaat(n) == hash);
    tracing::info!(
        hash = format_args!("{hash:#010x}"),
        name = named.copied().unwrap_or("?"),
        "photo mode: the pause menu dispatched an event; its keys go on if the title's own screen follows"
    );
    STATE.lock().unwrap_or_else(|e| e.into_inner()).asked = Some(now_ms());
}

/// Whether photo mode is up now (its keys wanted, [`keys_wanted`]).
pub fn active() -> bool {
    if !keys_wanted() {
        return false;
    }
    let on = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if state.asked.is_none() && !state.on {
            return false;
        }
        *state = state.step(now_ms(), crate::mouselook::photo_screen());
        state.on
    };
    if WAS_ON.swap(on, Ordering::Relaxed) != on {
        tracing::info!(on, "photo mode: its mouse keys (left and right button zoom, Mouse4 held turns the angle)");
    }
    on
}

#[cfg(test)]
mod tests {
    use super::{Photo, Screen, joaat};

    #[test]
    fn the_names_hash_as_the_titles_events_do() {
        // `exitgame`'s EXIT_GAME, and the HUD's pause menu (`mouselook`).
        assert_eq!(joaat("EXIT_GAME"), 0xF352_993A);
        assert_eq!(joaat("pause_menu"), 0x01c4_6ad2);
    }

    #[test]
    fn photo_mode_is_the_screen_after_the_event_until_the_title_leaves_it() {
        let asked = Photo { asked: Some(1_000), on: false };
        // Still the pause menu: waits.
        assert_eq!(asked.step(1_100, Screen::PauseMenu), asked);
        // The pause menu closed, the title on a screen of its own: photo mode.
        let on = asked.step(1_200, Screen::OtherMenu);
        assert!(on.on && on.asked.is_none());
        assert!(on.step(60_000, Screen::OtherMenu).on, "for as long as it shows");
        // Back to the pause menu, the world or the map: off, and not on again without an event.
        for screen in [Screen::PauseMenu, Screen::World, Screen::Away] {
            let off = on.step(1_300, screen);
            assert!(!off.on, "{screen:?}");
            assert!(!off.step(1_400, Screen::OtherMenu).on, "{screen:?}");
        }
    }

    #[test]
    fn an_event_that_is_not_followed_by_its_screen_is_forgotten() {
        let asked = Photo { asked: Some(1_000), on: false };
        // A load (New Game) or play: forgotten.
        assert_eq!(asked.step(1_100, Screen::Away), Photo::default());
        assert_eq!(asked.step(1_100, Screen::World), Photo::default());
        // Too late: a menu long after is not photo mode.
        assert_eq!(asked.step(1_000 + super::ASK_MS + 1, Screen::OtherMenu), Photo::default());
        // Nothing asked: never on.
        assert!(!Photo::default().step(5, Screen::OtherMenu).on);
    }
}
