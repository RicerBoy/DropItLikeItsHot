//! `LARP_UI_PLANE_LOG=1`: the kinds of draw into a UI plane of the output's shape
//! (`LARP_UI_PLANE=output`, #383), one line each (`crate::draw`'s `ui_plane_log`).
//! A loading screen's picture is laid out to fill the plane's width and the map's
//! cursor lands off the place the map selects; neither can be put right through the
//! viewport alone (what the viewport leaves out of the picture is never drawn), so
//! what these draws are made of is logged for the change to their own transform.

use std::collections::HashSet;
use std::sync::Mutex;

/// Lines at most.
pub(crate) const LINES: usize = 400;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = dilih_core::switch::on("LARP_UI_PLANE_LOG");
        if on && larp_core::ui_plane::chosen().is_none() {
            tracing::info!("ui plane log: LARP_UI_PLANE_LOG=1 logs only with a UI plane of the output's shape (LARP_UI_PLANE=output)");
        }
        on
    })
}

/// The key of a draw's line: shaders, texture, viewport and the transform's middle,
/// rounded (a marker moving over the plane is one line per tenth of it).
fn key(
    shaders: &str,
    texture: Option<(u64, u32, i32)>,
    viewport: Option<(f32, f32, f32, f32)>,
    placement: Option<(f32, f32, f32, f32, &str)>,
) -> String {
    let middle = placement.map(|(sx, tx, sy, ty, _)| {
        let middle = |s: f32, t: f32| if s.abs() >= 0.01 { t + s / 2.0 } else { t };
        ((middle(sx, tx) * 10.0).round() as i32, (middle(sy, ty) * 10.0).round() as i32, (sx.abs() >= 0.01) as u8)
    });
    format!("{shaders} {texture:?} {viewport:?} {middle:?}")
}

/// One line for a draw unlike those logged before.
pub(crate) fn draw(
    shaders: &str,
    texture: Option<(u64, u32, i32)>,
    viewport: Option<(f32, f32, f32, f32)>,
    placement: Option<(f32, f32, f32, f32, &str)>,
) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(HashSet::new);
    if seen.len() >= LINES || !seen.insert(key(shaders, texture, viewport, placement)) {
        return;
    }
    let texture = texture.map_or("none".to_owned(), |(w, h, f)| format!("{w}x{h} f{f}"));
    let viewport = viewport.map_or("none".to_owned(), |(x, y, w, h)| format!("{x},{y} {w}x{h}"));
    let placement = placement.map_or("no transform".to_owned(), |(sx, tx, sy, ty, source)| {
        format!("sx {sx:.5} tx {tx:.5} sy {sy:.5} ty {ty:.5} ({source})")
    });
    tracing::info!("ui plane log: draw {shaders} texture {texture} viewport {viewport} transform {placement}");
}

#[cfg(test)]
mod tests {
    use super::key;

    #[test]
    fn a_draw_is_one_line_per_place_and_texture() {
        let at = |tx: f32| key("a+b", Some((3840, 2160, 98)), Some((0.0, 0.0, 5160.0, 2160.0)), Some((0.02, tx, 0.04, 0.0, "t")));
        assert_eq!(at(0.20), at(0.21), "the same tenth of the plane");
        assert_ne!(at(0.20), at(0.40));
        assert_ne!(key("a+b", None, None, None), key("a+b", Some((16, 16, 28)), None, None));
    }
}
