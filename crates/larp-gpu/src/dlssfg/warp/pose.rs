//! Rotation math adapted from skuza-oss/vodka v0.7.0, framewarp.rs
//! (GPL-3.0-or-later). Z is world up. No guessed translation or parallax.
use super::{
    View,
    input::{LIVE_US, Snapshot},
};
fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Yaw around world Z and pitch from elevation, matching rotate.
pub(super) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [
        -prev.to_world[2][0],
        -prev.to_world[2][1],
        -prev.to_world[2][2],
    ];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1])
        .atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}
pub(super) fn rotate(rendered: &View, [yaw_right_rad, pitch_up_rad]: [f64; 2]) -> View {
    let right0 = [
        rendered.to_world[0][0],
        rendered.to_world[0][1],
        rendered.to_world[0][2],
    ];
    let back0 = [
        rendered.to_world[2][0],
        rendered.to_world[2][1],
        rendered.to_world[2][2],
    ];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [
        rendered.to_world[3][0],
        rendered.to_world[3][1],
        rendered.to_world[3][2],
    ];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos0[0], pos0[1], pos0[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [
            -dot3(pos0, right2),
            -dot3(pos0, up2),
            -dot3(pos0, back2),
            1.0,
        ],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

/// Estimate the signed gain independently for each axis and device. A scripted
/// pan, stale input or change of sensitivity must not turn into a new command.
#[derive(Default, Clone, Copy)]
struct Gain {
    ratio: f64,
    hits: u8,
}

impl Gain {
    fn train(&mut self, units: f64, angle: f64, max_gain: f64) {
        if units.abs() < 1e-5 {
            return;
        }
        let ratio = angle / units;
        if !ratio.is_finite() || ratio.abs() > max_gain || angle.abs() < 0.00008 {
            self.hits = self.hits.saturating_sub(2);
            return;
        }
        if self.hits == 0 || !(0.25..=4.).contains(&(ratio / self.ratio)) {
            self.ratio = ratio;
            self.hits = 1;
            return;
        }
        let residual = (ratio - self.ratio).clamp(-self.ratio.abs(), self.ratio.abs());
        self.ratio += residual * 0.25;
        self.hits = (self.hits + 1).min(12);
    }

    fn applied(self, units: f64) -> f64 {
        if self.hits >= 4 {
            self.ratio * units
        } else {
            0.
        }
    }
}

fn bound(delta: [f64; 2], limit: f64) -> Option<[f64; 2]> {
    let mag = delta[0].hypot(delta[1]);
    if !mag.is_finite() || mag < 0.00020 {
        return None;
    }
    let factor = (limit / mag).min(1.);
    Some(delta.map(|x| x * factor))
}

#[derive(Default, Clone, Copy)]
pub(super) struct Tracker {
    previous: Option<(View, Snapshot)>,
    mouse: [Gain; 2],
    pad: [Gain; 2],
}

impl Tracker {
    pub(super) fn predict(&mut self, view: &View, at: Snapshot, now: Snapshot) -> Option<[f64; 2]> {
        if now.at.saturating_sub(at.at) > 50_000 {
            *self = Self::default();
            return None;
        }
        self.predict_for(view, at, now, 0.)
    }

    /// The fraction of the last camera interval still missing from this
    /// picture. Train on full rendered frames, sample each presentation
    /// against its own position in the interval. A repeated, late or skipped
    /// presentation must never advance the calibration history.
    pub(super) fn predict_for(
        &mut self,
        view: &View,
        at: Snapshot,
        now: Snapshot,
        remaining: f64,
    ) -> Option<[f64; 2]> {
        if !(0.0..1.0).contains(&remaining)
            || at.blocked
            || now.blocked
            || at.epoch != now.epoch
            // A paced picture may wait several slots. Limit the age of the
            // camera separately from the much shorter input window below.
            || now.at < at.at
            || now.at - at.at > 150_000
        {
            *self = Self::default();
            return None;
        }
        let (prev, base) = self.previous.replace((*view, at))?;
        let (yaw, pitch, jump) = observed_camera_delta(&prev, view);
        let elapsed = at.at.saturating_sub(base.at);
        if base.epoch != at.epoch
            || !(1_000..=90_000).contains(&elapsed)
            || !yaw.is_finite()
            || !pitch.is_finite()
            || !jump.is_finite()
            || yaw.hypot(pitch) > 0.12
            || jump > 1.0
            || (prev.fov - view.fov).abs() > 0.018
            || (prev.aspect - view.aspect).abs() > 0.001
            || dot3(axis(&prev, 1), axis(view, 1)) < 0.99
        {
            *self = Self::default();
            return None;
        }
        let angles = [yaw, pitch];
        let counts = |new: Snapshot, old: Snapshot, axis: usize| {
            new.mouse[axis].saturating_sub(old.mouse[axis]) as f64
        };
        let using_pad = at.pad != [0.; 2] || base.pad != [0.; 2];
        let mouse_moved = at.mouse != base.mouse;
        let mut delta = [0.; 2];
        for i in 0..2 {
            if !using_pad && mouse_moved {
                self.mouse[i].train(counts(at, base, i), angles[i], 0.015);
            }
            if !mouse_moved && using_pad {
                let integral = at.stick[i] - base.stick[i];
                if at.pad[i] * integral > 0.00002 {
                    self.pad[i].train(integral, angles[i], 16.);
                }
            }
            if now.at <= at.at {
                continue;
            }
            if now.mouse != at.mouse && !using_pad && now.pad == [0.; 2] {
                if at.consumed_at > 0
                    && now.mouse_at > at.consumed_at
                    && at.consumed_at <= at.at
                    && at.at - at.consumed_at <= 60_000
                    && now.at.saturating_sub(now.mouse_at) < LIVE_US
                {
                    let queued = now.at - at.consumed_at >= LIVE_US;
                    let raw = if queued {
                        now.recent_mouse[i] as f64
                    } else {
                        counts(now, at, i)
                    };
                    let prior = counts(at, base, i);
                    let carry = if !queued && raw * prior > 0. {
                        remaining * prior
                    } else {
                        0.
                    };
                    delta[i] = self.mouse[i].applied(raw + carry);
                }
            } else if !mouse_moved
                && now.mouse == at.mouse
                && at.pad[i] * now.pad[i] > 0.
                && now.pad_since[i] <= at.at
            {
                let integral = now.stick[i] - at.stick[i];
                if integral * now.pad[i] > 0. && angles[i] * self.pad[i].ratio * integral > 0. {
                    let prior = at.stick[i] - base.stick[i];
                    let carry = if integral * prior > 0. {
                        remaining * prior
                    } else {
                        0.
                    };
                    // The queue can contain older, faster motion. Never apply
                    // more than a short interval at the current stick speed.
                    let cap = now.pad[i].abs() * (LIVE_US as f64 * 1e-6);
                    delta[i] = self.pad[i].applied((integral + carry).clamp(-cap, cap));
                }
            }
        }
        // No motion history is added to the correction. Stopping the input
        // eliminates the correction immediately, including on a stationary HUD.
        let limit = 1.1_f64.to_radians() * (f64::from(view.fov) / 0.95).clamp(0.4, 1.);
        bound(delta, limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dlssfg::Camera;
    const DT: u64 = 16_000;
    fn front() -> View {
        let c = Camera {
            matrix: [
                [1., 0., 0., 0.],
                [0., 0., 1., 0.],
                [0., -1., 0., 0.],
                [20., 3., 4., 1.],
            ],
            near: 0.1,
            far: 500.,
            fov_degrees: 60.,
            aspect: 1.77,
        };
        View::of(&c, [c.near, c.far], c.fov_degrees.to_radians(), true).unwrap()
    }
    fn frame(n: u64) -> Snapshot {
        Snapshot {
            at: n * DT,
            ..Default::default()
        }
    }
    #[test]
    fn rotation_changes_bearing_but_not_position_or_projection() {
        let a = front();
        let b = rotate(&a, [0.14, -0.11]);
        let (yaw, pitch, jump) = observed_camera_delta(&a, &b);
        assert!((yaw - 0.14).abs() < 1e-6 && (pitch + 0.11).abs() < 1e-6);
        assert_eq!(jump, 0.);
        assert_eq!(a.to_clip, b.to_clip);
        for (i, row) in crate::dlssfg::mul(&b.from_world, &b.to_world)
            .iter()
            .enumerate()
        {
            for (j, x) in row.iter().enumerate() {
                assert!((x - if i == j { 1.0 } else { 0.0 }).abs() < 1e-6);
            }
        }
    }
    #[test]
    fn camera_motion_alone_never_triggers_warp() {
        let mut tracking = Tracker::default();
        for n in 1..18 {
            let at = frame(n);
            let view = rotate(&front(), [0.010 * n as f64, 0.]);
            assert!(
                tracking
                    .predict(
                        &view,
                        at,
                        Snapshot {
                            at: at.at + 4000,
                            ..at
                        }
                    )
                    .is_none()
            );
        }
    }
    fn pad(n: u64) -> Snapshot {
        Snapshot {
            stick: [n as f64 * 0.008, 0.0],
            pad: [0.5, 0.],
            ..frame(n)
        }
    }
    fn live(n: u64) -> Snapshot {
        let at = pad(n);
        Snapshot {
            at: at.at + 8_000,
            stick: [at.stick[0] + 0.004, 0.],
            ..at
        }
    }
    fn spinning(n: u64) -> View {
        rotate(&front(), [0.012 * n as f64, 0.])
    }
    fn trusted() -> Tracker {
        let mut t = Tracker::default();
        for n in 1..14 {
            t.predict(&spinning(n), pad(n), live(n));
        }
        t
    }
    #[test]
    fn controller_motion_requires_trust_and_recent_consistent_input() {
        let first = Tracker::default().predict(&spinning(1), pad(1), live(1));
        assert!(first.is_none());
        let delta = trusted().predict(&spinning(14), pad(14), live(14)).unwrap();
        assert!(delta[0] > 0.001 && delta[0] <= 0.00601);
        assert_eq!(delta[1], 0.);
        for now in [
            pad(14),
            Snapshot {
                pad: [0.; 2],
                ..live(14)
            },
            Snapshot {
                pad: [-1., 0.],
                ..live(14)
            },
            Snapshot {
                at: live(14).at + 125_000,
                ..live(14)
            },
            Snapshot {
                epoch: 1,
                ..live(14)
            },
            Snapshot {
                blocked: true,
                ..live(14)
            },
        ] {
            assert!(trusted().predict(&spinning(14), pad(14), now).is_none());
        }
    }
    #[test]
    fn a_steady_turn_stays_even_across_generated_pictures_and_the_kept_frame() {
        let calibration = trusted();
        let at = pad(14);
        for count in 2..=6 {
            let mut previous = 0.;
            for step in 1..=count {
                let phase = f64::from(step) / f64::from(count);
                let now = Snapshot {
                    at: at.at + (phase * DT as f64) as u64,
                    stick: [at.stick[0] + 0.008 * phase, 0.],
                    ..at
                };
                let offset = { calibration }
                    .predict_for(&spinning(14), at, now, 1. - phase)
                    .unwrap();
                assert!((offset[0] - 0.012).abs() < 1e-6);
                let target = phase * 0.012 + offset[0];
                assert!(target > previous);
                previous = target;
                let stopped = Snapshot {
                    pad: [0.; 2],
                    ..now
                };
                assert!(
                    { calibration }
                        .predict_for(&spinning(14), at, stopped, 1. - phase)
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn queued_pictures_use_a_short_live_turn_without_extending_the_solo_deadline() {
        let at = pad(14);
        for lag in [76_000, 104_000, 141_000] {
            let now = Snapshot {
                at: at.at + lag,
                stick: [at.stick[0] + lag as f64 * 0.5e-6, 0.],
                pad: [0.125, 0.],
                ..at
            };
            for left in [5. / 6., 0.] {
                let predict = |late| trusted().predict_for(&spinning(14), at, late, left);
                let turn = predict(now).expect("recent stick motion on a paced frame");
                // Earlier, stronger motion in the queue must not be replayed.
                assert!(turn[0] > 0.001 && turn[0] <= 0.00601);
                assert_eq!(turn[1], 0.);
                for stop in [
                    Snapshot {
                        pad: [0.; 2],
                        ..now
                    },
                    Snapshot {
                        pad: [-0.125, 0.],
                        ..now
                    },
                    Snapshot { epoch: 1, ..now },
                    Snapshot {
                        pad_since: [at.at + 1, 0],
                        ..now
                    },
                    Snapshot {
                        blocked: true,
                        ..now
                    },
                    Snapshot {
                        at: at.at + 190_000,
                        ..now
                    },
                ] {
                    assert!(predict(stop).is_none());
                }
            }
            assert!(trusted().predict(&spinning(14), at, now).is_none());
        }
    }

    #[test]
    fn no_reuse_across_camera_cuts_or_resets() {
        let mut cut = spinning(14);
        cut.to_world[3][2] += 8.;
        let mut zoom = spinning(14);
        zoom.fov *= 0.5;
        for v in [front(), cut, zoom] {
            let mut t = trusted();
            assert!(t.predict(&v, pad(14), live(14)).is_none());
            assert!(t.predict(&spinning(15), pad(15), live(15)).is_none());
        }
    }
    #[test]
    fn mouse_uses_only_post_consumption_counts_and_handles_inverted_axes() {
        let mut t = Tracker::default();
        for n in 1..16 {
            let mark = Snapshot {
                mouse: [n as i64 * 50, n as i64 * 40],
                consumed_at: n * DT - 4000,
                mouse_at: n * DT - 5000,
                ..frame(n)
            };
            let newer = Snapshot {
                at: mark.at + 3000,
                mouse_at: mark.at + 500,
                mouse: [mark.mouse[0] + 20, mark.mouse[1] + 16],
                ..mark
            };
            let view = rotate(&front(), [n as f64 * 0.01, n as f64 * -0.008]);
            let predicted = t.predict(&view, mark, if n == 15 { mark } else { newer });
            if n == 14 {
                let turn = predicted.unwrap();
                assert!(turn[0] > 0.001 && turn[0] <= 0.00401);
                assert!(turn[1] < -0.001 && turn[1] >= -0.00321);
            }
            if n == 15 {
                assert!(predicted.is_none());
            }
        }
    }
    #[test]
    fn a_backlogged_mouse_turn_uses_only_the_last_packets() {
        let mut t = Tracker::default();
        let mark = |n| Snapshot {
            mouse: [n as i64 * 50, 0],
            consumed_at: n * DT - 3000,
            ..frame(n)
        };
        for n in 1..14 {
            t.predict(&spinning(n), mark(n), mark(n));
        }
        let at = mark(14);
        let now = Snapshot {
            at: at.at + 120_000,
            mouse_at: at.at + 117_000,
            mouse: [at.mouse[0] + 300, 0],
            recent_mouse: [-10, 0],
            ..at
        };
        let queued = |s| { t }.predict_for(&spinning(14), at, s, 5. / 6.);
        let turn = queued(now).unwrap();
        assert!((turn[0] + 0.0024).abs() < 0.00001);
        assert!(
            queued(Snapshot {
                mouse_at: at.at + 60_000,
                ..now
            })
            .is_none()
        );
        assert!(
            queued(Snapshot {
                recent_mouse: [0; 2],
                ..now
            })
            .is_none()
        );
    }

    #[test]
    fn angle_budget_is_radial_and_rejects_nan() {
        let v = bound([2., -2.], 0.012).unwrap();
        assert!((v[0].hypot(v[1]) - 0.012).abs() < 1e-8);
        assert!(bound([f64::NAN, 0.], 0.012).is_none());
        assert!(bound([0., 0.], 0.012).is_none());
    }
}
