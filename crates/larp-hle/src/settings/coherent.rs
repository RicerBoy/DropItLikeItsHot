//! Settings that contradict each other (`larp_core::sense`, owner 2026-12-07: "never ever allow the
//! game to run on settings that dont make sense"), from whatever entry point: settings.ini, F10,
//! the launcher or the environment. At the load and at every change in F10.
//!
//! What needs the card (DLSS, DLSS frame generation, Skodar, Reflex on an NVIDIA card) is held where
//! the card is known: `larp_gpu::dlss`, `dlssfg` and `reflex` fall back with one line each, and the
//! menu does not offer those values on another card ([`offered`]).

/// What the layer's options that depend on each other ask, as numbers (`None`: default).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Asked {
    pub upscaler: Option<f64>,
    pub scale: Option<f64>,
    pub frames: Option<f64>,
    pub generator: Option<f64>,
}

/// The upscaler's "off": the title's own, through which no frame is generated.
const UPSCALER_OFF: f64 = 0.0;

/// `asked` made coherent, with a line for each contradiction ([`larp_core::sense::fixed`]): frame
/// generation needs the layer's upscaler, so it is off with the upscaler off. A generator chosen with
/// frame generation off, or an upscaler quality with the upscaler off, change nothing: said only.
pub(super) fn coherent(asked: Asked) -> Asked {
    use larp_core::sense::fixed;
    let mut runs = asked;
    let upscaler_off = asked.upscaler == Some(UPSCALER_OFF);
    if upscaler_off && asked.frames.is_some_and(|f| f > 0.0) {
        fixed(
            "frame_generation",
            frames_text(asked.frames),
            "it needs the layer's upscaler (DLSS or FSR), and upscaler is off",
            "off",
        );
        runs.frames = Some(0.0);
    }
    if let Some(g) = asked.generator
        && runs.frames.is_none_or(|f| f <= 0.0)
    {
        fixed("frame_generator", g, "frame generation is off: nothing is generated", "it once frame generation is on");
    }
    if let Some(s) = asked.scale
        && upscaler_off
    {
        fixed("upscaler_mode", s, "upscaler is off: the title's own renders at two thirds of the size", "the title's own size");
    }
    runs
}

fn frames_text(frames: Option<f64>) -> String {
    format!("{}x", frames.unwrap_or(0.0) as u32 + 1)
}

/// Whether the menu offers `value` of option `key`: not what the card cannot run (DLSS, DLSS Ray
/// Reconstruction, DLSS frame generation, Skodar and Reflex need an NVIDIA card, `nvidia`), nor
/// frame generation with the upscaler off (`upscaler_off`).
pub(super) fn offered(key: &str, value: f64, nvidia: bool, upscaler_off: bool) -> bool {
    match key {
        // DLSS 1, dlss-rr 3.
        "upscaler" => nvidia || !(value == 1.0 || value == 3.0),
        // DLSS 1, Skodar 5.
        "frame_generator" => nvidia || !(value == 1.0 || value == 5.0),
        "reflex" => nvidia || value == 0.0,
        "frame_generation" => !upscaler_off || value == 0.0,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_generation_goes_off_with_the_upscaler_off() {
        let asked = Asked { upscaler: Some(0.0), frames: Some(1.0), ..Asked::default() };
        assert_eq!(coherent(asked), Asked { frames: Some(0.0), ..asked });
        // The default upscaler, DLSS and FSR keep it.
        for upscaler in [None, Some(1.0), Some(2.0), Some(3.0)] {
            let asked = Asked { upscaler, frames: Some(2.0), ..Asked::default() };
            assert_eq!(coherent(asked), asked);
        }
    }

    #[test]
    fn what_changes_nothing_is_kept() {
        let asked = Asked { upscaler: Some(0.0), scale: Some(0.5), frames: None, generator: Some(3.0) };
        assert_eq!(coherent(asked), asked);
        let asked = Asked { generator: Some(1.0), frames: Some(0.0), ..Asked::default() };
        assert_eq!(coherent(asked), asked);
    }

    #[test]
    fn the_menu_offers_only_what_the_card_runs() {
        assert!(offered("upscaler", 1.0, true, false));
        assert!(!offered("upscaler", 1.0, false, false));
        assert!(!offered("upscaler", 3.0, false, false));
        assert!(offered("upscaler", 2.0, false, false));
        assert!(!offered("frame_generator", 1.0, false, false));
        assert!(!offered("frame_generator", 5.0, false, false));
        assert!(offered("frame_generator", 2.0, false, false));
        assert!(offered("frame_generator", 3.0, false, false));
        assert!(!offered("reflex", 2.0, false, false));
        assert!(offered("reflex", 0.0, false, false));
        assert!(!offered("frame_generation", 1.0, true, true));
        assert!(offered("frame_generation", 0.0, true, true));
        assert!(offered("frame_generation", 3.0, true, false));
        assert!(offered("taa", 1.0, false, true));
    }
}
