//! Whether the title's photo mode is up, for its mouse and keyboard defaults (#460,
//! `gameinput::mnk`): there the mouse buttons zoom (left LT, right RT) and the mouse
//! turns the right stick (the angle) while Mouse4 is held, with `LARP_PHOTO_MODE_KEYS=1` (off by
//! default since 1.5 RC11: the photo mode detection is not proven yet).
//!
//! The pause menu's Photo Mode item ends in a script event the pause menu dispatches
//! (`exitgame`'s slot sees every such event, [`script_event`]). After it the pause menu
//! closes while the title stays on a screen of its own (photo mode counts as a menu:
//! `mouselook::menu_or_paused`): the first such screen is taken as photo mode until the
//! title leaves it (the pause menu again, the world, the map, the frontend, a load).
//!
//! 1.5 RC12 (#460: the keys only worked after a photo mode tab change, whose own event
//! turned them on): photo mode takes a while to come up after its event, and the screens
//! between (the pause menu closing, a frame without the player or with the frontend flag)
//! forgot the event, or turned the keys off again right after they went on. Now the event
//! waits [`ASK_MS`] for the first screen of its own through the pause menu and such
//! screens (only play for [`WORLD_MS`] forgets it), and once on, the keys stay on
//! through a screen that is not photo mode's for less than [`OFF_MS`].
//!
//! While photo mode's keys are on, the mouse buttons they took press nothing else
//! ([`takes_mouse`]): under native input the right button was still the menus' back
//! (`INPUT_FRONTEND_CANCEL = Mouse2`) and left photo mode.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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

/// A pause menu event is followed by its screen this long at most (photo mode's first
/// opening loads it: 5 s, as up to 1.5 RC11, could pass before it showed).
const ASK_MS: u64 = 15_000;

/// Play this long after an event forgets it (New Game's load ended in play); shorter
/// play is the pause menu closing before photo mode's screen shows.
const WORLD_MS: u64 = 3_000;

/// Once on, a screen that is not photo mode's for this long turns the keys off (photo mode
/// left); a shorter one is photo mode coming up or changing its page.
const OFF_MS: u64 = 400;

/// joaat of the names the photo mode event may carry; any other event of the pause menu
/// (but Exit Game) is taken too, if photo mode's screen follows it.
const PHOTO_EVENTS: [&str; 6] = ["PHOTO_MODE", "ENTER_PHOTO_MODE", "OPEN_PHOTO_MODE", "START_PHOTO_MODE", "LAUNCH_PHOTO_MODE", "PHOTOMODE"];

/// Photo mode's detection: since when an event asked for it (ms), whether it is up, and
/// since when the screen has been one that ends it (play while asked, any screen but
/// photo mode's while on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Photo {
    asked: Option<u64>,
    on: bool,
    leaving: Option<u64>,
}

impl Photo {
    /// An event of the pause menu at `now_ms`: asks for photo mode (while photo mode is
    /// up, its own page changes: it stays as it is).
    fn event(mut self, now_ms: u64) -> Self {
        if !self.on {
            self.asked = Some(now_ms);
            self.leaving = None;
        }
        self
    }

    /// The state at `now_ms` with the title on `screen`.
    fn step(mut self, now_ms: u64, screen: Screen) -> Self {
        if self.on {
            if screen == Screen::OtherMenu {
                self.leaving = None;
                return self;
            }
            let since = *self.leaving.get_or_insert(now_ms);
            return if now_ms.saturating_sub(since) >= OFF_MS { Self::default() } else { self };
        }
        let Some(asked) = self.asked else { return self };
        if now_ms.saturating_sub(asked) > ASK_MS {
            return Self::default();
        }
        match screen {
            // The pause menu closed onto a screen of the title's own: photo mode.
            Screen::OtherMenu => Self { asked: None, on: true, leaving: None },
            Screen::World => {
                let since = *self.leaving.get_or_insert(now_ms);
                if now_ms.saturating_sub(since) >= WORLD_MS { Self::default() } else { self }
            }
            // The pause menu still, or a frame of a load or the frontend on the way: waits.
            Screen::PauseMenu | Screen::Away => {
                self.leaving = None;
                self
            }
        }
    }
}

static STATE: Mutex<Photo> = Mutex::new(Photo { asked: None, on: false, leaving: None });
/// An event asked for photo mode or it is up: [`active`] has to look ([`STATE`] otherwise idle).
static BUSY: AtomicBool = AtomicBool::new(false);
/// [`active`]'s last answer, for the log of its changes.
static WAS_ON: AtomicBool = AtomicBool::new(false);
/// The mouse buttons photo mode's keys hold while it is up (bit `1 << vk`, virtual keys 1 to 6):
/// [`takes_mouse`].
static TAKEN: AtomicU32 = AtomicU32::new(0);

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
    let screen = crate::mouselook::photo_screen();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        hash = format_args!("{hash:#010x}"),
        name = named.copied().unwrap_or("?"),
        ?screen,
        on = state.on,
        "photo mode: the pause menu dispatched an event; its keys go on at the title's own screen that follows"
    );
    *state = state.event(now_ms());
    BUSY.store(true, Ordering::Release);
}

/// Whether photo mode is up now (its keys wanted, [`keys_wanted`]). Called at every poll of
/// the keys, in menus and in play (play after an event forgets it, [`WORLD_MS`]).
pub fn active() -> bool {
    if !keys_wanted() || !BUSY.load(Ordering::Acquire) {
        return false;
    }
    let now = now_ms();
    let screen = crate::mouselook::photo_screen();
    let (before, after) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let before = *state;
        *state = state.step(now, screen);
        if state.asked.is_none() && !state.on {
            BUSY.store(false, Ordering::Release);
        }
        (before, *state)
    };
    if let (Some(asked), false, false) = (before.asked, before.on, after.on || after.asked.is_some()) {
        tracing::info!(?screen, after_ms = now.saturating_sub(asked), "photo mode: no screen of its own followed the event; forgotten");
    }
    if WAS_ON.swap(after.on, Ordering::Relaxed) != after.on {
        tracing::info!(on = after.on, ?screen, "photo mode: its mouse keys (left and right button zoom, Mouse4 held turns the angle)");
    }
    after.on
}

/// The mouse buttons (virtual keys) photo mode's keys hold now: `mask` with bit `1 << vk` for
/// each, 0 outside photo mode (`gameinput::mnk`'s poll).
pub(crate) fn set_taken_mouse(mask: u32) {
    TAKEN.store(mask, Ordering::Relaxed);
}

/// Whether photo mode's keys hold mouse button `vk` now: then it presses nothing else (under
/// native input `native_input::vk_down` does not see it: the right button is no menu back
/// there, the left no accept). A player's own lines decide which buttons (`PhotoLT`,
/// `PhotoRT`, `PhotoAngle`); a button they gave to other keys is left as it is.
pub(crate) fn takes_mouse(vk: u32) -> bool {
    vk < 32 && TAKEN.load(Ordering::Relaxed) & (1 << vk) != 0
}

#[cfg(test)]
mod tests {
    use super::{ASK_MS, OFF_MS, Photo, Screen, WORLD_MS, joaat};

    #[test]
    fn the_names_hash_as_the_titles_events_do() {
        // `exitgame`'s EXIT_GAME, and the HUD's pause menu (`mouselook`).
        assert_eq!(joaat("EXIT_GAME"), 0xF352_993A);
        assert_eq!(joaat("pause_menu"), 0x01c4_6ad2);
    }

    #[test]
    fn photo_mode_is_the_screen_after_the_event_until_the_title_leaves_it() {
        let asked = Photo::default().event(1_000);
        // Still the pause menu: waits.
        assert_eq!(asked.step(1_100, Screen::PauseMenu), asked);
        // The pause menu closed, the title on a screen of its own: photo mode.
        let on = asked.step(1_200, Screen::OtherMenu);
        assert!(on.on && on.asked.is_none());
        assert!(on.step(60_000, Screen::OtherMenu).on, "for as long as it shows");
        // Back to the pause menu, the world or the map: off once it lasts, and not on again
        // without an event.
        for screen in [Screen::PauseMenu, Screen::World, Screen::Away] {
            let leaving = on.step(1_300, screen);
            assert!(leaving.on, "{screen:?}: a moment is photo mode changing its page");
            let off = leaving.step(1_300 + OFF_MS, screen);
            assert_eq!(off, Photo::default(), "{screen:?}");
            assert!(!off.step(1_400 + OFF_MS, Screen::OtherMenu).on, "{screen:?}");
        }
    }

    #[test]
    fn photo_mode_goes_on_at_its_first_screen_through_what_comes_between() {
        // #460: the event, the pause menu closing, a frame of the frontend flag or no player
        // and a moment of play while photo mode loads, its screen 8 s after the event: on at
        // that first screen (up to RC11 the frame of `Away` forgot the event, and so did 5 s,
        // and the keys waited for a tab change's event).
        let mut p = Photo::default().event(1_000);
        for (t, screen) in [(1_050, Screen::PauseMenu), (1_300, Screen::Away), (1_400, Screen::World), (2_000, Screen::World), (4_000, Screen::PauseMenu), (8_000, Screen::Away)] {
            p = p.step(t, screen);
            assert!(!p.on && p.asked == Some(1_000), "{t} {screen:?}: waits");
        }
        let on = p.step(9_000, Screen::OtherMenu);
        assert!(on.on, "the first screen of its own");
        // Photo mode coming up: a frame of the pause menu or no player right after does not
        // turn the keys off again.
        let on = on.step(9_050, Screen::PauseMenu).step(9_100, Screen::Away).step(9_150, Screen::OtherMenu);
        assert!(on.on && on.leaving.is_none());
        // A tab change's event while on changes nothing.
        assert_eq!(on.event(9_500), on);
        // A play's moment, then photo mode's screen: on, the event's time kept.
        let p = Photo::default().event(1_000).step(1_100, Screen::World).step(1_100 + WORLD_MS - 1, Screen::World);
        assert!(p.asked.is_some());
        assert!(p.step(1_100 + WORLD_MS, Screen::OtherMenu).on);
    }

    #[test]
    fn an_event_that_is_not_followed_by_its_screen_is_forgotten() {
        let asked = Photo::default().event(1_000);
        // Play that lasts (New Game's load ended in play): forgotten.
        let playing = asked.step(1_100, Screen::World);
        assert_eq!(playing.step(1_100 + WORLD_MS, Screen::World), Photo::default());
        assert!(!playing.step(1_100 + WORLD_MS, Screen::World).step(1_200 + WORLD_MS, Screen::OtherMenu).on);
        // The world with a menu between does not add up: waits.
        let back = playing.step(1_200, Screen::PauseMenu).step(1_300, Screen::World);
        assert_eq!(back.leaving, Some(1_300));
        // Too late: a menu long after is not photo mode, not even with the pause menu between.
        assert_eq!(asked.step(1_000 + ASK_MS + 1, Screen::OtherMenu), Photo::default());
        assert_eq!(asked.step(5_000, Screen::PauseMenu).step(1_000 + ASK_MS + 1, Screen::OtherMenu), Photo::default());
        // Nothing asked: never on.
        assert!(!Photo::default().step(5, Screen::OtherMenu).on);
        assert!(!Photo::default().step(5, Screen::PauseMenu).step(10, Screen::OtherMenu).on, "the pause menu closing without an event");
    }

    #[test]
    fn a_new_event_after_photo_mode_was_left_asks_again() {
        let on = Photo::default().event(1_000).step(1_100, Screen::OtherMenu);
        let off = on.step(2_000, Screen::PauseMenu).step(2_000 + OFF_MS, Screen::PauseMenu);
        assert!(!off.on);
        let again = off.event(3_000).step(3_100, Screen::OtherMenu);
        assert!(again.on);
    }
}
