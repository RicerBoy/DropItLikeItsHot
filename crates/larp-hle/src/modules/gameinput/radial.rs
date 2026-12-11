//! Mouse position retained while an enhanced radial menu is open.

#[derive(Default)]
pub(super) struct Point {
    active: bool,
    position: [f32; 2],
}

impl Point {
    pub(super) const fn new() -> Self {
        Self {
            active: false,
            position: [0.0; 2],
        }
    }
    pub(super) fn sample(
        &mut self,
        active: bool,
        counts: [f32; 2],
        radius: f32,
    ) -> Option<[f32; 2]> {
        if !active {
            *self = Self::default();
            return None;
        }
        if !self.active {
            self.active = true;
            self.position = [0.0; 2];
            return Some(self.position);
        }
        let radius = if radius.is_finite() {
            radius.max(8.0)
        } else {
            60.0
        };
        for (position, delta) in self.position.iter_mut().zip(counts) {
            if delta.is_finite() {
                *position += delta / radius;
            }
        }
        self.position = super::binds::within_circle(self.position);
        Some(self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pointing_holds_selection_when_the_mouse_stops() {
        let mut p = Point::default();
        assert_eq!(
            p.sample(true, [500.0, 0.0], 60.0),
            Some([0.0; 2]),
            "discard counts preceding wheel entry"
        );
        assert_eq!(p.sample(true, [60.0, 0.0], 60.0), Some([1.0, 0.0]));
        for _ in 0..50 {
            assert_eq!(p.sample(true, [0.0; 2], 60.0), Some([1.0, 0.0]));
        }
    }
    #[test]
    fn travel_does_not_depend_on_how_many_input_polls_split_it() {
        let mut a = Point::default();
        let mut b = Point::default();
        a.sample(true, [0.0; 2], 60.0);
        b.sample(true, [0.0; 2], 60.0);
        let expected = a.sample(true, [30.0, -30.0], 60.0);
        let mut actual = None;
        for _ in 0..10 {
            actual = b.sample(true, [3.0, -3.0], 60.0);
        }
        let (expected, actual) = (expected.unwrap(), actual.unwrap());
        assert!(
            (expected[0] - actual[0]).abs() < 0.0001 && (expected[1] - actual[1]).abs() < 0.0001
        );
    }
    #[test]
    fn closing_focus_loss_or_a_controller_resets_the_pointer() {
        let mut p = Point::default();
        p.sample(true, [0.0; 2], 60.0);
        p.sample(true, [60.0, 60.0], 60.0);
        assert_eq!(p.sample(false, [100.0; 2], 60.0), None);
        assert_eq!(p.sample(true, [0.0; 2], 60.0), Some([0.0; 2]));
        let v = p.sample(true, [1000.0; 2], 60.0).unwrap();
        assert!((v[0].hypot(v[1]) - 1.0).abs() < 0.0001);
    }
}
