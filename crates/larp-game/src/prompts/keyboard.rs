//! Live keyboard children for the existing device-following icon wrapper.
//! The input mapper owns the provider; neither glyphs nor UI assets cache its bindings.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_core::pad::PadControl;
use larp_formats::abc::{Abc, Body, Code, SPRITE_ASSET_ANCESTRY};
use larp_formats::gfx::{self, Movie};

use super::{
    BLACK, Glyph, ICON_CLASS, Refusal, WHITE, alternate_platform, cap, controls, icon_class, label,
    read_icons,
};

/// A physical binding, including the single modifier supported by controls.ini.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub vk: u8,
    pub modifier: u8,
}

/// Mouse motion, when a verified camera/pointing hook handles the right stick.
pub const MOUSE_MOTION: Key = Key {
    vk: 0xFF,
    modifier: 0,
};

impl Key {
    fn index(self) -> Option<usize> {
        let modifier = match self.modifier {
            0 => 0,
            0x10 => 1,
            0x11 => 2,
            0x12 => 3,
            _ => return None,
        };
        Some(modifier * 256 + usize::from(self.vk))
    }

    /// ASCII names avoid dependence on a font having Return/Backspace arrow glyphs.
    pub fn label(self) -> Option<String> {
        self.index()?;
        let plain = match self.vk {
            0xFF => "Mouse".to_owned(),
            0xFD if self.modifier == 0 => "WASD".to_owned(),
            0xFC if self.modifier == 0 => "Arrows".to_owned(),
            0x08 => "Bksp".into(),
            0x0D => "Enter".into(),
            0x25 => "Left".into(),
            0x26 => "Up".into(),
            0x27 => "Right".into(),
            0x28 => "Down".into(),
            0x60..=0x69 => format!("Num{}", self.vk - 0x60),
            0x7C..=0x87 => format!("F{}", self.vk - 0x6F),
            0xBA => ";".into(),
            0xBB => "=".into(),
            0xBC => ",".into(),
            0xBD => "-".into(),
            0xBE => ".".into(),
            0xBF => "/".into(),
            0xC0 => "`".into(),
            0xDB => "[".into(),
            0xDC => "\\".into(),
            0xDD => "]".into(),
            0xDE => "'".into(),
            _ => super::key_label_for(self.vk, true)?.to_owned(),
        };
        let prefix = match self.modifier {
            0 => "",
            0x10 => "Shift+",
            0x11 => "Ctrl+",
            0x12 => "Alt+",
            _ => return None,
        };
        Some(format!("{prefix}{plain}"))
    }

    pub(super) fn class(self) -> Option<&'static [u8]> {
        static NAMES: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
        NAMES
            .get_or_init(|| {
                (0..1024)
                    .map(|i| format!("larp_keycaps.K{i}").into_bytes().into_boxed_slice())
                    .collect()
            })
            .get(self.index()?)
            .map(|name| &**name)
    }
}

/// Called on the UI thread. The mapper caches its result by binding revision and context.
pub type Provider = fn(usize, PadControl) -> Option<Key>;
static PROVIDER: OnceLock<Provider> = OnceLock::new();
static AVAILABLE: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const PROBE: &[u8] = b"larp_keys.Current_";
const BASE: &[u8] = b"larp_keys.DynamicIcon";

/// Opt in before the movie hook is installed. Original controls never install this provider.
pub fn use_provider(provider: Provider) -> bool {
    PROVIDER.set(provider).is_ok()
}
pub fn enabled() -> bool {
    PROVIDER.get().is_some()
}

pub(super) fn resolve(
    number: u32,
    context: usize,
    provider: impl Fn(usize, PadControl) -> Option<Key>,
) -> Option<Key> {
    let controls = controls(number)?;
    let first = provider(context, *controls.first()?)?;
    if controls.len() == 4 {
        let keys: Option<Vec<_>> = controls.iter().map(|&c| provider(context, c)).collect();
        let keys = keys?;
        let directions = |set: &[u8]| {
            keys.iter().all(|k| k.modifier == 0 && set.contains(&k.vk))
                && set.iter().all(|vk| keys.iter().any(|k| k.vk == *vk))
        };
        if directions(b"WASD") {
            return Some(Key {
                vk: 0xFD,
                modifier: 0,
            });
        }
        if directions(&[0x25, 0x26, 0x27, 0x28]) {
            return Some(Key {
                vk: 0xFC,
                modifier: 0,
            });
        }
    }
    // Identical controls (mouse motion) share one cap. Other fully bound groups
    // use independent live children, so arbitrary rebinding remains accurate.
    controls
        .iter()
        .skip(1)
        .all(|&c| provider(context, c) == Some(first))
        .then_some(first)
}

fn group_class(number: u32) -> &'static [u8] {
    static NAMES: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    &NAMES.get_or_init(|| {
        (0..64)
            .map(|n| {
                format!("larp_keys.Group_{n}")
                    .into_bytes()
                    .into_boxed_slice()
            })
            .collect()
    })[number as usize]
}

fn group_members(number: u32) -> Option<Vec<u32>> {
    let group = controls(number)?;
    if group.len() < 2 {
        return None;
    }
    group
        .iter()
        .map(|control| {
            super::ICONS
                .iter()
                .find(|(_, members)| *members == [*control])
                .map(|(n, _)| *n)
        })
        .collect()
}

fn compound_controls(
    number: u32,
    context: usize,
    provider: impl Fn(usize, PadControl) -> Option<Key>,
) -> Option<Vec<u32>> {
    let group = controls(number)?;
    if group
        .iter()
        .all(|&control| provider(context, control).is_some_and(available))
    {
        group_members(number)
    } else {
        None
    }
}

fn original_names(alternate: bool) -> &'static [Box<[u8]>] {
    static ORIGINAL: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    static ALTERNATE: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    let slot = if alternate { &ALTERNATE } else { &ORIGINAL };
    slot.get_or_init(|| {
        (0..64)
            .map(|number| {
                if alternate {
                    icon_class(alternate_platform(None), number).into_boxed_slice()
                } else {
                    [ICON_CLASS, number.to_string().as_bytes()]
                        .concat()
                        .into_boxed_slice()
                }
            })
            .collect()
    })
}

fn probe_number(name: &[u8]) -> Option<u32> {
    let number = std::str::from_utf8(name.strip_prefix(PROBE)?)
        .ok()?
        .parse()
        .ok()?;
    (number < 64 && controls(number).is_some()).then_some(number)
}

pub(super) fn probe_fallback(name: &[u8]) -> Option<&'static [u8]> {
    original_names(false)
        .get(probe_number(name)? as usize)
        .map(|name| &**name)
}

fn available(key: Key) -> bool {
    key.index()
        .is_some_and(|i| AVAILABLE[i / 64].load(Ordering::Relaxed) & (1 << (i % 64)) != 0)
}

pub(super) fn note_available(keys: &[Key]) {
    for key in keys {
        if let Some(i) = key.index() {
            AVAILABLE[i / 64].fetch_or(1 << (i % 64), Ordering::Relaxed);
        }
    }
}

pub(super) fn probe_class(name: &[u8]) -> Option<&'static [u8]> {
    let provider = *PROVIDER.get()?;
    let number = probe_number(name)?;
    let context = super::KEY_CONTEXT.load(Ordering::Relaxed);
    resolve(number, context, provider)
        .filter(|&key| available(key))
        .and_then(Key::class)
        .or_else(|| compound_controls(number, context, provider).map(|_| group_class(number)))
        .or_else(|| {
            original_names(true)
                .get(number as usize)
                .map(|name| &**name)
        })
}

pub(super) fn dynamic_class(number: u32) -> Vec<u8> {
    format!("larp_keys.Icon_{number}").into_bytes()
}

/// Bank movies live only while their sprites are copied into the served icon movie.
pub(super) struct Bank {
    pub(super) drawings: Vec<(Key, Vec<u8>)>,
    pub(super) sprite: u16,
}

impl Bank {
    pub(super) fn new(
        original: &[u8],
        glyph: &dyn Fn(char) -> Option<Glyph>,
    ) -> Result<Self, Refusal> {
        let icons = read_icons(original)?;
        let shapes = &icons
            .icons
            .iter()
            .find(|(number, _)| *number == 30)
            .ok_or(Refusal::NotIconMovie)?
            .1;
        let [back, front, rest @ ..] = shapes.as_slice() else {
            return Err(Refusal::Unreadable);
        };
        let sprite = icons
            .movie
            .classes()
            .ok_or(Refusal::Unreadable)?
            .into_iter()
            .find(|(_, name)| *name == icon_class(b"platform_xbsx", 30))
            .ok_or(Refusal::Unreadable)?
            .0;
        let keys: Vec<_> = [0, 0x10, 0x11, 0x12]
            .into_iter()
            .flat_map(|modifier| {
                (0..=255).filter_map(move |vk| {
                    let key = Key { vk, modifier };
                    key.label().map(|text| (key, text))
                })
            })
            .collect();
        let mut asked = HashSet::new();
        let mut glyphs = HashMap::new();
        for character in keys.iter().flat_map(|(_, text)| text.chars()) {
            if asked.insert(character)
                && let Some(outline) = glyph(character)
            {
                glyphs.insert(character, outline);
            }
        }
        let mut drawings = Vec::new();
        for (key, text) in keys {
            let Some(outline) =
                label(&[text.as_str()], &glyphs).and_then(|out| gfx::shape(*front, BLACK, &out))
            else {
                continue;
            };
            let mut bodies = vec![
                gfx::shape(*back, WHITE, &[cap()]).ok_or(Refusal::Unreadable)?,
                outline,
            ];
            for &shape in rest {
                bodies.push(gfx::shape(shape, BLACK, &[]).ok_or(Refusal::Unreadable)?);
            }
            let drawn = icons
                .movie
                .replace_shapes(&bodies)
                .ok_or(Refusal::Unreadable)?;
            drawings.push((key, drawn));
        }
        if drawings.is_empty() {
            return Err(Refusal::NothingDrawn);
        }
        Ok(Self { drawings, sprite })
    }

    pub(super) fn movies(&self) -> Option<Vec<(Key, Movie<'_>)>> {
        self.drawings
            .iter()
            .map(|(key, bytes)| Some((*key, Movie::parse(bytes)?)))
            .collect()
    }
}

/// Refresh replaces the child only when its class changes, rather than allocating every frame.
pub(super) fn classes(abc: &mut Abc, numbers: &[u32]) -> Option<()> {
    let sprite = abc.ancestry(&SPRITE_ASSET_ANCESTRY[..6]);
    let base = abc.class_name(BASE)?;
    let probe = abc.qname(b"", b"larpKeyProbe");
    let current = abc.qname(b"", b"larpKeyClass");
    let child = abc.qname(b"", b"larpKeyChild");
    let frame = abc.qname(b"", b"larpKeyFrame");
    let add_child = abc.qname(b"", b"addChild");
    let remove_child = abc.qname(b"", b"removeChild");
    let add_listener = abc.qname(b"", b"addEventListener");
    let enter_frame = abc.string(b"enterFrame");
    let domain = abc.qname(b"flash.system", b"ApplicationDomain");
    let current_domain = abc.qname(b"", b"currentDomain");
    let get_definition = abc.qname(b"", b"getDefinition");
    let constructor = Body {
        parameters: 2,
        max_stack: 8,
        locals: 3,
        code: Code::new()
            .getlocal(0)
            .pushscope()
            .getlocal(0)
            .constructsuper(0)
            .getlocal(0)
            .getlocal(1)
            .setproperty(probe)
            .getlocal(0)
            .getlocal(2)
            .setproperty(current)
            .getlocal(0)
            .getlocal(2)
            .construct(0)
            .setproperty(child)
            .getlocal(0)
            .getlocal(0)
            .getproperty(child)
            .callpropvoid(add_child, 1)
            .getlocal(0)
            .pushstring(enter_frame)
            .getlocal(0)
            .getproperty(frame)
            .pushfalse()
            .pushbyte(0)
            .pushtrue()
            .callpropvoid(add_listener, 5)
            .getlocal(0)
            .pushnull()
            .callpropvoid(frame, 1)
            .returnvoid(),
    };
    let change = Code::new()
        .getlocal(0)
        .getlocal(0)
        .getproperty(child)
        .callpropvoid(remove_child, 1)
        .getlocal(0)
        .getlocal(2)
        .setproperty(current)
        .getlocal(0)
        .getlocal(2)
        .construct(0)
        .setproperty(child)
        .getlocal(0)
        .getlocal(0)
        .getproperty(child)
        .callpropvoid(add_child, 1);
    let mut refresh = Code::new()
        .getlocal(0)
        .pushscope()
        .getlex(domain)
        .getproperty(current_domain)
        .getlocal(0)
        .getproperty(probe)
        .callproperty(get_definition, 1)
        .setlocal(2)
        .getlocal(2)
        .getlocal(0)
        .getproperty(current)
        .if_strict_eq(i32::try_from(change.0.len()).ok()?)?;
    refresh.0.extend(change.0);
    let on_frame = Body {
        parameters: 1,
        max_stack: 4,
        locals: 3,
        code: refresh.returnvoid(),
    };
    abc.class(
        base,
        &sprite,
        constructor,
        &[probe, current, child],
        vec![(frame, on_frame)],
    )?;
    let mut ancestry = sprite;
    ancestry.push(base);
    for &number in numbers {
        let name = abc.class_name(&dynamic_class(number))?;
        let probe_name = abc.string(&[PROBE, number.to_string().as_bytes()].concat());
        let fallback = abc.class_name(&icon_class(alternate_platform(None), number))?;
        abc.class(
            name,
            &ancestry,
            Body {
                parameters: 0,
                max_stack: 3,
                locals: 1,
                code: Code::new()
                    .getlocal(0)
                    .pushscope()
                    .getlocal(0)
                    .pushstring(probe_name)
                    .getlex(fallback)
                    .constructsuper(2)
                    .returnvoid(),
            },
            &[],
            Vec::new(),
        )?;
    }
    // A group owns two/four live single-control sprites. Each independently follows
    // its binding revision; no bank of every possible key combination is needed.
    let sprite = abc.ancestry(&SPRITE_ASSET_ANCESTRY[..6]);
    let x = abc.qname(b"", b"x");
    let y = abc.qname(b"", b"y");
    let scale_x = abc.qname(b"", b"scaleX");
    let scale_y = abc.qname(b"", b"scaleY");
    let half = abc.string(b"0.5"); // DisplayObject's Number setters coerce this constant.
    for &number in numbers {
        let Some(members) = group_members(number) else {
            continue;
        };
        if !members.iter().all(|n| numbers.contains(n)) {
            continue;
        }
        let name = abc.class_name(group_class(number))?;
        let mut code = Code::new()
            .getlocal(0)
            .pushscope()
            .getlocal(0)
            .constructsuper(0);
        for (i, member) in members.iter().enumerate() {
            let class = abc.class_name(&dynamic_class(*member))?;
            code = code
                .getlex(class)
                .construct(0)
                .setlocal(1)
                .getlocal(1)
                .pushstring(half)
                .setproperty(scale_x)
                .getlocal(1)
                .pushstring(half)
                .setproperty(scale_y)
                .getlocal(1)
                .pushbyte((i % 2 * 32) as u8)
                .setproperty(x)
                .getlocal(1)
                .pushbyte((i / 2 * 32 + if members.len() == 2 { 16 } else { 0 }) as u8)
                .setproperty(y)
                .getlocal(0)
                .getlocal(1)
                .callpropvoid(add_child, 1);
        }
        abc.class(
            name,
            &sprite,
            Body {
                parameters: 0,
                max_stack: 3,
                locals: 2,
                code: code.returnvoid(),
            },
            &[],
            Vec::new(),
        )?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(vk: u8) -> Key {
        Key { vk, modifier: 0 }
    }

    #[test]
    fn compound_groups_support_default_and_rebound_direction_keys() {
        let provider = |_, c| match c {
            PadControl::Up => Some(key(b'W')),
            PadControl::Down => Some(key(b'S')),
            PadControl::Left => Some(key(b'A')),
            PadControl::Right => Some(key(b'D')),
            _ => None,
        };
        assert_eq!(resolve(8, 0, provider), Some(key(0xFD)));
        assert_eq!(key(0xFD).label().as_deref(), Some("WASD"));
        assert_eq!(group_members(8), Some(vec![4, 5, 6, 7]));
        let rebound = |ctx, c| {
            if c == PadControl::Up {
                Some(key(b'G'))
            } else {
                provider(ctx, c)
            }
        };
        note_available(&[key(b'G'), key(b'S'), key(b'A'), key(b'D')]);
        assert_eq!(
            resolve(8, 0, rebound),
            None,
            "custom groups need individual live caps"
        );
        assert_eq!(compound_controls(8, 0, rebound), Some(vec![4, 5, 6, 7]));
        assert_eq!(
            compound_controls(17, 0, rebound),
            None,
            "unresolved stick keeps artwork"
        );
    }

    #[test]
    fn live_labels_resolve_the_active_context_instead_of_intersecting_contexts() {
        let provider = |ctx, c| match (ctx, c) {
            (1, PadControl::A) => Some(key(0x01)),
            (2, PadControl::A) => Some(key(0x20)),
            (1, PadControl::RightShoulder) => Some(key(b'E')),
            (2, PadControl::RightShoulder) => Some(key(b'Q')),
            _ => None,
        };
        assert_eq!(resolve(30, 1, provider), Some(key(1)));
        assert_eq!(resolve(30, 2, provider), Some(key(0x20)));
        assert_eq!(resolve(36, 1, provider), Some(key(b'E')));
        assert_eq!(resolve(36, 2, provider), Some(key(b'Q')));
        assert_eq!(resolve(30, usize::MAX, provider), None);
    }

    #[test]
    fn live_lookup_observes_rebinding_without_recreating_the_icon() {
        let bound = std::cell::Cell::new(b'E');
        let provider = |_, _| Some(key(bound.get()));
        assert_eq!(resolve(36, 1, provider), Some(key(b'E')));
        bound.set(b'G');
        assert_eq!(resolve(36, 1, provider), Some(key(b'G')));
    }

    #[test]
    fn wheel_mouse_and_modifier_labels_remain_distinct() {
        assert_eq!(key(1).label().as_deref(), Some("LMB"));
        assert_eq!(key(2).label().as_deref(), Some("RMB"));
        assert_eq!(
            Key {
                vk: b'E',
                modifier: 0x10
            }
            .label()
            .as_deref(),
            Some("Shift+E")
        );
        assert_eq!(
            Key {
                vk: 0x0E,
                modifier: 0x11
            }
            .label()
            .as_deref(),
            Some("Ctrl+Wheel+")
        );
        assert_eq!(
            Key {
                vk: b'G',
                modifier: 0x41
            }
            .label(),
            None
        );
    }

    fn square(_: char) -> Option<Glyph> {
        Some(Glyph {
            contours: vec![gfx::Contour {
                start: [0.0, 0.0],
                edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]]
                    .map(gfx::Edge::Line)
                    .to_vec(),
            }],
            advance_ems: 0.6,
        })
    }

    #[test]
    fn served_movie_exports_a_bounded_bank_for_keys_not_bound_at_startup() {
        let original = super::super::fixtures::icon_movie(&super::super::fixtures::known_icons());
        let (bytes, exported, available) = super::super::with_live_keyboard(
            &original,
            &[
                (None, &original),
                (Some(super::super::Style::PlayStation), &original),
            ],
            &square,
        )
        .unwrap();
        assert!(
            bytes.len() < 8 * 1024 * 1024,
            "bounded generated UI movie: {}",
            bytes.len()
        );
        assert!(available.len() > 400 && available.len() <= 1024);
        let movie = Movie::parse(&bytes).unwrap();
        let classes = movie.classes().unwrap();
        assert!(
            bytes
                .windows(b"Group_8".len())
                .any(|name| name == b"Group_8"),
            "D-pad groups need live per-direction keyboard caps"
        );
        assert!(
            available.contains(&Key {
                vk: 0xFF,
                modifier: 0x12
            }),
            "menu camera motion must have a chord cap"
        );
        for k in [
            key(b'G'),
            key(1),
            key(2),
            key(0x0E),
            key(0x0F),
            key(0x87),
            key(0x69),
            Key {
                vk: b'E',
                modifier: 0x10,
            },
            Key {
                vk: 0x0F,
                modifier: 0x12,
            },
            MOUSE_MOTION,
        ] {
            assert!(
                available.contains(&k),
                "new rebind must have a drawing: {k:?}"
            );
            assert!(
                classes.iter().any(|(_, name)| *name == k.class().unwrap()),
                "class exported: {k:?}"
            );
        }
        assert!(
            exported.iter().any(
                |e| e.style == Some(super::super::Style::KeyCaps) && e.numbers & (1 << 30) != 0
            )
        );
        for platform in [b"platform_xbox".as_slice(), b"platform_ps5x".as_slice()] {
            assert!(
                classes
                    .iter()
                    .any(|(_, name)| *name == icon_class(platform, 30))
            );
        }
        assert!(
            bytes
                .windows(b"larp_keys.Current_30".len())
                .any(|w| w == b"larp_keys.Current_30")
        );
    }

    #[test]
    fn unresolved_and_unbound_controls_keep_artwork_and_mouse_groups_can_name_motion() {
        assert_eq!(resolve(30, 1, |_, _| None), None);
        assert_eq!(resolve(63, 1, |_, _| Some(key(b'E'))), None);
        assert_eq!(
            resolve(17, 1, |_, c| Some(key(if c == PadControl::LeftStickUp {
                b'W'
            } else {
                b'S'
            }))),
            None
        );
        assert_eq!(
            resolve(26, 1, |_, _| Some(MOUSE_MOTION)),
            Some(MOUSE_MOTION)
        );
        assert_eq!(
            probe_fallback(b"larp_keys.Current_36"),
            Some(b"platform_xbsx.input_icons.Main_Button_36".as_slice())
        );
        assert_eq!(probe_fallback(b"larp_keys.Current_999"), None);
        assert_eq!(probe_fallback(b"larp_keys.Current_36.extra"), None);
    }

    #[test]
    fn missing_font_glyphs_do_not_advertise_unrendered_cap_classes() {
        let original = super::super::fixtures::icon_movie(&super::super::fixtures::known_icons());
        let bank = Bank::new(&original, &|c| if c == '+' { None } else { square(c) }).unwrap();
        assert!(bank.drawings.iter().any(|(k, _)| *k == key(b'E')));
        assert!(!bank.drawings.iter().any(|(k, _)| *k
            == Key {
                vk: b'E',
                modifier: 0x10
            }));
    }
}
