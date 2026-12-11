//! Menu/map mouse packets translated back into bindable physical inputs.

use super::menumouse::{self, UiMode};
use super::{A, B, DOWN, LEFT_SHOULDER, RIGHT_SHOULDER, UP, X};

#[derive(Default)]
pub(super) struct State {
    previous: UiMode,
    blocked: u32,
    last_physical: u32,
}

#[derive(Default, Debug)]
pub(super) struct Sample {
    pub(super) buttons: u32,
    pub(super) wheel: i32,
    pub(super) zoom: [f32; 2],
}

impl State {
    pub(super) const fn new() -> Self {
        Self { previous: UiMode::None, blocked: 0, last_physical: 0 }
    }

    pub(super) fn sample(&mut self, mode: UiMode, physical: u32) -> Sample {
        if self.previous != mode {
            self.blocked |= if self.previous != UiMode::None && mode == UiMode::None {
                physical
            } else { physical & self.last_physical };
        }
        self.blocked &= physical;
        self.last_physical = physical;
        self.previous = mode;
        let pad = menumouse::pad(mode, physical);
        if mode == UiMode::None {
            return Sample { buttons: physical & !self.blocked, ..Default::default() };
        }
        // menumouse describes cursor semantics (click vs drag, pulse vs held). Feed its
        // buttons back as physical inputs, so controls.ini/F10 remains the action mapper.
        let mut buttons = 0;
        for (button, vk) in [(A, 1), (B, 2), (X, 4), (LEFT_SHOULDER, 5), (RIGHT_SHOULDER, 6)] {
            if pad.buttons & button != 0 { buttons |= 1 << vk; }
        }
        // menumouse ignores MMB on ordinary menus. Preserve its physical state so
        // the existing rs_click and custom Mouse3 bindings remain available.
        if mode == UiMode::Menu { buttons |= physical & (1 << 4); }
        buttons &= !self.blocked;
        let wheel = if pad.buttons & UP != 0 { 1 } else if pad.buttons & DOWN != 0 { -1 } else { 0 };
        Sample { buttons, wheel, zoom: [pad.left_trigger, pad.right_trigger] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn menu_click_uses_the_binding_engine_and_does_not_become_world_fire() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = State::new();
        menumouse::pad(UiMode::None, 0);
        // No real window is needed: client() fails safely and uses the saved normalized cursor.
        menumouse::window_message(UiMode::Menu, std::ptr::null_mut(), wm::WM_LBUTTONDOWN, 0, 0);
        assert_eq!(state.sample(UiMode::Menu, 1 << 1).buttons, 1 << 1);
        assert_eq!(state.sample(UiMode::None, 1 << 1).buttons, 0);
        state.sample(UiMode::None, 0);
        assert_eq!(state.sample(UiMode::None, 1 << 1).buttons, 1 << 1);
    }

    #[test]
    fn menu_scroll_stays_a_wheel_input_for_rebinding() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = State::new();
        menumouse::pad(UiMode::None, 0);
        menumouse::window_message(UiMode::Menu, std::ptr::null_mut(), wm::WM_MOUSEWHEEL, 120 << 16, 0);
        assert_eq!(state.sample(UiMode::Menu, 0).wheel, 1);
        assert_eq!(state.sample(UiMode::None, 0).wheel, 0);
    }

    #[test]
    fn map_click_waits_for_release_and_map_zoom_does_not_navigate_menus() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = State::new();
        menumouse::pad(UiMode::None, 0);
        menumouse::window_message(UiMode::Map, std::ptr::null_mut(), wm::WM_LBUTTONDOWN, 0, 0);
        assert_eq!(state.sample(UiMode::Map, 1 << 1).buttons, 0);
        menumouse::window_message(UiMode::Map, std::ptr::null_mut(), wm::WM_LBUTTONUP, 0, 0);
        assert_eq!(state.sample(UiMode::Map, 0).buttons, 1 << 1);
        menumouse::window_message(UiMode::Map, std::ptr::null_mut(), wm::WM_MOUSEWHEEL, 120 << 16, 0);
        let zoom = state.sample(UiMode::Map, 0);
        assert_eq!(zoom.wheel, 0);
        assert_eq!(zoom.zoom, [0.0, 1.0]);
        menumouse::pad(UiMode::None, 0);
    }

    #[test]
    fn menu_mouse_click_obeys_a_custom_action_binding() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut pointer = State::new();
        menumouse::pad(UiMode::None, 0);
        menumouse::window_message(UiMode::Menu, std::ptr::null_mut(), wm::WM_LBUTTONDOWN, 0, 0);
        let sample = pointer.sample(UiMode::Menu, 1 << 1);
        let binds = super::super::binds::Binds::from_text("[menu]\nselect = Space | held\nrt = Mouse1 | held\n");
        let pressed = super::super::binds::State::new().step(&binds, super::super::binds::Ctx::Menu,
            |vk| sample.buttons & (1u32.checked_shl(vk.into()).unwrap_or(0)) != 0,
            |_| false, std::time::Instant::now());
        assert_eq!(pressed.buttons & A, 0, "LMB must not remain a hard-coded confirm after rebinding");
        assert_eq!(pressed.right_trigger, 1.0);
        menumouse::pad(UiMode::None, 0);
    }

    #[test]
    fn middle_button_remains_bindable_in_menus_and_is_quarantined_on_exit() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = State::new();
        menumouse::pad(UiMode::None, 0);
        assert_eq!(state.sample(UiMode::Menu, 1 << 4).buttons, 1 << 4);
        assert_eq!(state.sample(UiMode::None, 1 << 4).buttons, 0);
        state.sample(UiMode::None, 0);
        assert_eq!(state.sample(UiMode::None, 1 << 4).buttons, 1 << 4);
        assert_eq!(state.sample(UiMode::Menu, 1 << 4).buttons, 0, "a world hold is not a new menu click");
        state.sample(UiMode::Menu, 0);
        assert_eq!(state.sample(UiMode::Menu, 1 << 4).buttons, 1 << 4);
        menumouse::pad(UiMode::None, 0);
    }}
