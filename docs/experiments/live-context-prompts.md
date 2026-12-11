# PC Enhanced: live contextual keyboard prompts

This milestone supersedes the invariant-keycap/restart fallback from the first experiment.

## Evidence and scope

The user's first gameplay run loaded `button_prompts=keys` from saved settings. The startup output said `prompts Keyboard key caps: hook placed`; there was no live-class-lookup installation. At 2026-12-11T12:44:39.104962Z the log reported the conservative forced/non-live fallback, and at 12:49:04.643079Z it reported rebinding invalidating cached keyboard prompts. The detected input contexts changed between menu, foot, aim and tab_menu. These observations support a configuration/static-hook plus conservative-policy cause, not a physical controller taking over.

The experimental wrapper will request `LARP_PROMPTS=auto` and `LARP_PROMPTS_LIVE=1`, without editing saved settings. PC Enhanced's forced-keyboard startup path will also use the validated live lookup hook and follow a physical controller. Original controls and explicit Xbox/PlayStation fixed styles retain their existing behavior.

## Design

- Retain all existing input dispatch, menu-click quarantine and wheel routing. Change only the metadata provider feeding prompts and the generated UI icon classes.
- A callback into the existing bindings store resolves each controller control against the **active** context and current CONFIG revision. Cache the derived prompt candidates per UI thread/revision/context. Keep modifier information and filter conflicting/reserved inputs. There is no independent rebinding configuration for prompts.
- A generated live keyboard icon asks the existing getDefinition hook for its current key-cap class on each UI frame. It replaces its child only when the class changes. The icon bank contains supported keys, mouse buttons, wheel directions and Shift/Ctrl/Alt combinations, so a new binding does not require an asset reload or new game-memory hooks.
- Build this bounded bank once from the user's loaded icon movie and font outlines in memory. No game assets or generated movies are written to the repository; no shaders or pipeline cache keys change.
- Reuse the existing Xbox/keyboard/PlayStation live wrapper. Context and F10 changes update the keyboard child; real controller use changes the wrapper's device style as before.
- Unknown context, conflicting/unbound/unrenderable controls and unsupported compound stick icons retain controller artwork. On-foot and aim labels use the verified world mapper, with a safe fallback when an unrelated camera director is known to be in charge. Phone/inspection/swimming/parachute still have no reliable separate detector.
- Pause and map share the existing Menu binding table; their keyboard labels are the same actions actually dispatched there. Weapon-wheel, driving and Foot/Aim have their own candidates.

## Implementation and verification

1. Add failing tests for context-specific labels, new bindings/chords, bank availability, safe fallback and the AVM2 conditional branch used to avoid per-frame allocation.
2. Implement the live key provider, bank and generated refresh classes; connect the existing lookup hook and HLE binding/context metadata. Test menu A/B/X and wheel RB/X/Y/B against actual input dispatch.
3. Correct experimental launch configuration and test it with disposable deployment fixtures. Preserve users' custom experimental controls and saved settings.
4. Run required clippy/full checks, prompt/format tests, release build and independent code review. Deploy using the existing stopped-game/backup/hash script. Verify official files and experimental save/settings preservation.
5. Report automated evidence separately from gameplay. The user's first run is evidence of the old build's issue, not a passing gameplay test of this build.


## Implementation notes and remaining boundaries

`prompts/keyboard.rs` generates the bank once and defines an AS3 DynamicIcon with a weak frame listener. Its probe
uses the existing checked class-lookup detour; a changed Class removes/replaces its one child, while an unchanged
Class branches straight to return. The new `abc::Code::if_strict_eq` checks the signed 24-bit range. No new native
memory layout or addresses are introduced. Missing bank classes fall back to the title's original icon class,
not an undefined private probe.

`mouse::live_prompt_key` reads the input store and caches metadata by CONFIG revision, context and installed mouse
hook state. F10 does not invalidate the keyboard style or require a new movie. Menu, wheel, vehicle and Foot/Aim
use their own effective layered inputs. A separate camera director in Foot/Aim selects Unknown for prompts.
Phone/inspection that cannot be distinguished from the ordinary camera remain a detection boundary; the title's
semantic action cannot be inferred solely from a controller button. Chords with an independently bound modifier,
multi-action conflicts, unbound inputs and mixed compound stick pictures keep a safe fallback. Mouse motion can
label a right-stick group when the verified mouse hook owns it.

An initial context test incorrectly loaded the enhanced file over original defaults and thereby retained an old
trigger mouse default. An explicit enhanced-parser regression proved that the actual runtime RMB cancel had no
alternate-use conflict. The fixture was corrected; no unnecessary preset or dispatch change was made.

Independent read-only review found no Critical/Important issue in bytecode stack/branch/ancestry, exports, fallback,
revision caching, feature gating or held-input safety. One Minor remains for future profiling: bank generation
temporarily retains a source-movie copy per cap (>400). It occurs at movie creation, not per frame/rebind; measure
startup peak memory before considering broad enablement. The experiment remains off by default.
