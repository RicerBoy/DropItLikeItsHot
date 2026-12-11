# PC Enhanced input: source audit and first milestone

**Historical milestone record:** the invariant-label/restart fallback described below is superseded by
[live contextual prompts](live-context-prompts.md). The input quarantine and menu/map improvements remain.

Base: origin/main `2409bb1` (larp-dilih 1.3.2). Experimental, off by default.

## Pipeline and ownership

1. `gameinput.rs`: host keys/pads are polled every 8 ms. Focus, F10, performance keys and pipeline warm-up can consume input before the title sees it. Host controllers and the keyboard stand-in pad are merged; the last-used device selects prompt style.
2. `gameinput/mouse.rs`: Raw Input supplies relative camera counts; window messages latch mouse buttons and wheel deltas. `controls.ini` overrides the compiled keymap. `bindings.txt`/`mnk.rs` are an alternative simple pad path, selected by `LARP_MNK_BINDINGS`; they are not context-aware controls.ini.
3. `mouselook.rs`: the existing build-checked look hook observes frontend/pause/modal/shop/map state and the quick-select HUD. It supplies raw 1:1 camera look, menu hover and map drag/zoom. The stock pointer packet path was connected only to the simple bindings.ini mapper; PC Enhanced now connects it to controls.ini too. No new addresses are needed for this milestone.
4. `vehicle.rs`: existing checked entity/component reads distinguish a vehicle, aircraft and bicycle. Motorcycles currently share Vehicle. `camdirector.rs` reads the gameplay, vehicle cinematic or another director; another director does not identify a phone, book or house interaction.
5. `mouse::situation`, `Binds::context`, `State::ctx`: menu wins over wheel; wheel wins over vehicle; otherwise Foot. A held aim binding selects Aim only from Foot. The explicit minigame toggle overrides the world but not Menu.
6. `binds.rs`: section priority is Aim > Foot > General, other specific contexts > General, Unknown > Foot/General/Menu fallback. Physical inputs map to Out (pad buttons/triggers/sticks), with held/tap/long/toggle timing. Sticky holds preserve the wheel opener. The title then assigns the virtual controller input to its current action.
7. Optional `native.rs`/`native_input.rs`: `LARP_NATIVE_INPUT=1` feeds the title's action mapping table. `take_native` removes those keys from the stand-in path. The native table is built at startup; F10 changes to native actions require restart. This is an existing experimental implementation, not a reliable new context detector.
8. `mouse::bound_keys_of` -> `prompts::use_bound_keys`: per-context pad-control/key lists. `prompts.rs` redraws the icon movie. `prompts/hook.rs` caches it by original bytes, style, context and keys. Live icons contain Xbox, one keyboard drawing and PlayStation drawings. Their frame probe changes device style, not the keyboard drawing's context.

## Root causes and evidence boundaries

- Asset-load context remains baked into the keyboard child of a live icon. Changing KEY_CONTEXT does not redraw an already-loaded HUD. The existing rebind revision invalidates future loads, not existing live children. This explains a class of stale prompts, but the supplied six gameplay cases have not been reproduced here.
- Phone, Swim and Parachute sections exist without automatic detectors. Object inspection, books, towing, recovery and house interactions have no validated distinct state signal in this tree. A key that opens a phone is not proof it opened, stayed open or closed; do not use key-triggered guesses as context detection.
- Several action names represent the same Out: on-foot interact/enter vehicle = Y; melee/reload = X. These cannot be separated by a pad preset. Vehicles reinterpret triggers and face buttons, so a cached foot keyboard label can be false there.
- `State::step` clears a held key's ownership at menu boundaries, then immediately fills it with the new context's binding. A held cancel/confirm can therefore act on leaving the menu. Wheel pulses and tap/toggle state also need isolation across boundaries.
- `keys_in` chooses unmodified inputs without rejecting a same-layer key mapped to a different Out. F10 detects local conflicts but legacy/custom text may intentionally retain them.
- Wheel pseudo-keys 0x0E/0x0F parse and dispatch, but `prompts::key_label` has no label for them. Modifier and timing information are lost in Vec<u8> prompt lists; adding Shift+E text requires a richer prompt contract.
- Menu hover, map panning/zooming, native camera sensitivity/invert and wheel pointing already exist. Reuse them rather than adding a second engine or changing rendering.

## Verified context matrix

| Context | Evidence/detection | Priority, input, mouse and scroll | Status |
|---|---|---|---|
| Foot | no higher detected state | Foot > General; raw camera; no global wheel weapon/phone binding | supported fallback; includes unresolved interactions |
| Aim/combat | Foot aim binding held | Aim > Foot > General; raw camera; scope/target wheel | input intent, not an independently observed combat state |
| Driving/motorcycle | existing seat read | Vehicle > General; camera; W/S triggers, A/D steering, Space handbrake | motorcycle not separate |
| Bicycle | existing seat kind | Bicycle > General; camera; lean and pedal actions | supported |
| Aircraft | existing seat kind | Aircraft > General; camera; pitch/roll key fallback | mouse flight control not added |
| Weapon/item/radio wheel | quick-select HUD visible | TabMenu > General; right-stick pointing; LT/RT category wheel | wheel kind not distinguished |
| Pause/frontend/shop/modal | existing UI/pause flags/HUD | Menu > General; hover/click; menu wheel | share Menu |
| World map | existing map state | Menu keys; mouse pan/waypoint; cursor-centred zoom | existing hooks |
| Minigame | explicit U toggle | Minigame > General; menu still wins | manual, not automatic |
| Phone | no validated signal | retain existing Foot/Vehicle fallback | unresolved |
| Inspection/book/document | no validated signal | retain existing fallback; no global wheel routing | unresolved |
| Swim/dive/parachute | sections only | retain Foot fallback | unresolved |
| Recovery/tow/house/scripted mission | no distinct validated state | existing active world mapping; do not infer from camera alone | unresolved |
| Cinematic camera | existing camera director | keep seat mapping; director log for investigation | camera observed, action semantics unresolved |

Held inputs in PC Enhanced must be released before they can become an unrelated action after a context transition. The wheel opener is preserved while entering/staying in the wheel. Original behavior remains available with the switch unset.

## Prior art and licensing

- Old `origin/experiment/pc-controls-v1`: only `docs/experiments/pc-controls-v1.ini`; no source implementation. It explicitly warns that phone/inspection are undetected. No wholesale reuse.
- Existing native input: Night6767/native-truekeys, Night6767 and FiveNine, MIT; LICENSE verified remotely. Already adapted here with attribution in `native.rs`/`native_input.rs` and CREDITS. Its static startup table and restart requirements prevent simply enabling it as the overhaul.
- Live prompt mechanism: [callmejaf, larpcity/larp #3135](https://github.com/larpcity/larp/pull/3135), merged as `69cb4e3f3`, GPL-3.0-or-later. Reviewed its explanation and diff against the local port. It solves device switching; contextual/rebind changes need an additional protocol for already-instantiated keyboard children.
- Existing raw look/menu mouse from Darner, TrustNo1, GPL-3.0, via gamingwithhomie; existing rebind revision/writer from DelusionalWizard/Delusion `5651802`, GPL-3.0-or-later. Existing CREDITS entries retained. First milestone changes are original code over those interfaces; no new third-party code copied.
- Related upstream reports: [wrong book prompts #317](https://github.com/RicerBoy/DropItLikeItsHot/issues/317), [controls #231](https://github.com/RicerBoy/DropItLikeItsHot/issues/231), [phone binding report #5410](https://github.com/larpcity/larp/issues/5410). These are reports, not proof of a verified fix.

## Implementation plan and limits

User-authorized incremental implementation; no additional design approval gate.

1. Establish release baseline; record any toolchain deviation and warnings.
2. Add tests for menu/world transition suppression, wheel continuity/routing, conflicting prompt candidates and original behavior. Introduce off-by-default PC Enhanced policy in the existing mapping path. Release quarantine prevents old held inputs becoming new actions; no speculative game hooks.
3. Add a compiled PC Enhanced default preset with a separate override file, keeping existing controls.ini unchanged. Preserve F10 writes/resets using the selected preset. Prefer nearby keys only where supported. Preserve controller and native/simple paths.
4. Address truthful prompt fallbacks: only use keyboard labels that remain valid across all mapping contexts when their context cannot update live; after live rebinding use controller pictures until restart rather than keep stale keys. Preserve Xbox/PlayStation style. Wheel labels are explicit. Modifier/timing and full dynamic keyboard updates remain separate work.
5. Add repeatable isolated setup/deploy/rollback scripts, using launcher-resolved game paths, copied runtime/data/cache and no archive duplication. Validate scripts with synthetic fixtures before using them on the experimental installation.
6. Run release build and scripts/check.ps1; launcher tests if launcher changes. Commit only source/scripts/docs. Record exact results and manual gameplay checklist; do not claim gameplay passes.

This milestone does not claim a complete native action overhaul, phone/book mouse support, automatic undetected contexts or full dynamic prompt replacement. Those require validated state/action evidence and in-game observation.

## First milestone design decisions

- Rust within the existing controls.ini mapper; no new executable patches, memory addresses, dependencies or rendering changes.
- PC Enhanced is a **compiled default preset plus source-level dispatch/prompt policy**. A separate `pc-enhanced-controls.ini` supplies optional overrides; the ordinary file remains available. Explicit `LARP_CONTROLS_INI` still wins and F10 writes there, so users selecting an existing custom file intentionally opt into edits to that file.
- Preserve inherited controller semantics: E/F still share Y; X/R still share X. Phone is T (focus is CapsLock); WASD/mouse, Shift, Space, Ctrl/C, R, X, Tab/Mouse4, Q/Mouse5 and M retain familiar defaults. Menus prefer LMB/Space, with RMB/Esc back. Wheel back is RMB/Esc, and its alternate-use action moves to C to avoid overlap. Ordinary gameplay has no global weapon/phone wheel binding because undetected books/phone would receive it too.
- On real context boundaries, held keys wait for release. This includes movement after vehicle exit: release/repress W. Foot/Aim transitions preserve bindings with unchanged outputs/timing, and entering the wheel preserves its opener. Pulses/toggles from unrelated previous bindings are cleared; pending wheel notches are discarded. The explicit minigame mode still needs U to return to ordinary controls.
- The prompt hook cannot identify a semantic action from a controller icon. An X icon could mean melee, reload or a scripted action; a richer native action/prompt protocol remains necessary. For now, compiled mappings are the source of truthful **pad-input** keycaps, restricted to conflict-free keys common to every context. Many icons therefore stay controller icons. This intentionally prioritises correctness over keyboard-label coverage.
- Existing live device switching is reused. After any F10 rebind, its keyboard child is hidden in favour of Xbox pictures until restart, because already-instantiated children contain old glyphs. A PlayStation controller still selects PlayStation symbols. With forced keyboard prompts or live prompts unavailable, original controller pictures remain from the start. New wheel text is `Wheel+` (up) / `Wheel-` (down), when the safe mapping can display it; it does not imply document scrolling is implemented. Modifier/timing data cannot yet be rendered by the existing Vec<u8> contract.

## Deployment and launching

From the source root, initialise once (replace the placeholder with the existing official compatibility app folder):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\deploy-pc-enhanced.ps1 -OfficialApp '<official app folder>' -PlayRoot '..\play' -Initialize
```

The script resolves the title using the existing `bin/launch.ps1` expression and `game-dir.txt`; an unrecognised launch expression stops setup. Runtime DLLs, replacement shader folders, saved settings/data and shader cache are copied into the experiment. The game title/archives stay at their original location. The initial experimental backup is the official compatibility layer executable, never the game executable. No official file is written. Cache copying consumes disk space but avoids hardlinks/junctions that could mutate the official cache.

Normal redeployment always runs and checks `cargo build --release -p larp`, refuses a running game, backs up only the previous experimental executable, deploys and verifies its SHA-256. It preserves experimental data/cache/control files. From the source root:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\deploy-pc-enhanced.ps1 -PlayRoot '..\play'
powershell -ExecutionPolicy Bypass -File ..\play\start-pc-enhanced.ps1
# Switch-off comparison, same isolated saves/settings/cache:
powershell -ExecutionPolicy Bypass -File ..\play\start-pc-enhanced.ps1 -Original
# Restore previous experimental executable (close the game first):
powershell -ExecutionPolicy Bypass -File .\scripts\deploy-pc-enhanced.ps1 -PlayRoot '..\play' -Rollback
```

The wrapper defaults to Series S; `-SeriesX` selects Series X. It reads the copied frame-rate/stream-budget options and uses experimental cache/data/logs. It clears inherited LARP_* overrides, then applies the profile. `-ValidateOnly` prints the resolved executable/title/arguments without starting the game. The standalone launcher remains unchanged; its Further switches box can select the feature in an otherwise equivalent experimental package. ViceLauncher's official entry remains unchanged.

Source builds do not contain optional game-derived Atlas tables or replacement shader sources. The release build warns about absent replacement sources; the experimental runtime reuses existing compiled replacement files. Shader compatibility and visuals still need a real game run. There were no shader/rendering/cache-key source changes in this milestone.

## Manual gameplay validation (all boxes require an actual game run)

For each row, record switch on/off, title build, preset/custom file, keys held on entry/exit, observed action, displayed icon, mouse and wheel outcome. Record logs/screenshots locally; never commit saves, title files, extracted assets, binary runtimes or caches. Use `LARP_CAMERA_DIRECTOR_LOG=1` only for a diagnostic run when investigating unresolved scripted/cinematic cases; the shipped wrapper clears inherited diagnostic overrides.

- [ ] On foot: WASD, Shift, Space, Ctrl/C, E/F, R/X, aim/fire, cover. Hold LMB/RMB/Esc while entering and leaving a menu; confirm no shot/aim/pause until release/repress. Check keyboard chords and tap/long crouch/rest.
- [ ] Aim/combat: hold LMB while adding/removing RMB; unchanged fire remains held. Hold E before entering Aim; it must not turn into shoulder switching. Check raw aim sensitivity and invert Y.
- [ ] Driving/motorcycle: W/S, A/D, Space, H, E/F, mouse camera, shooting and cinematic controls. Exit while holding W/LMB: previous outputs stop and unrelated actions wait for release. Motorcycle shares Vehicle; record any difference.
- [ ] Bicycle: pedal/brake, lean, sprint V, bunnyhop, bell, dismount, camera. Exercise transitions to/from Vehicle/Foot.
- [ ] Aircraft: throttle/yaw/pitch/roll, gear, exit, camera. IJKL flight controls remain a documented ergonomic gap.
- [ ] Weapon/item/radio wheels: hold/release Tab and Mouse4, mouse pointing, category wheel, E tab switch, LMB select, RMB/Esc back and C alternate use. Hold a selection click across wheel close; no shot afterward. Spin wheel and close immediately: queued notches must not escape into the next context.
- [ ] Pause/frontend: WASD, LMB/Space confirm, RMB/Esc back, hover, wheel, tabs. Keep confirm/back held while closing. Check console icons retained where a keyboard label cannot safely represent the action.
- [ ] Map: drag/waypoint click, zoom at cursor, cancel; held click on leaving cannot fire. Verify no map scroll reaches weapons/phone.
- [ ] Shop/modal menus: hover/select/back, tabs, scrolling; confirm world actions do not leak through.
- [ ] Phone on foot and in a vehicle: T opening, navigation, scroll and close. **Not automatically detected**; existing world mappings remain. Do not expect WASD/scroll/RMB/Esc phone support from this milestone. Use the actual controller-input fallback and record the missing detection signal. Closing book/phone with Backspace remains a usability limitation.
- [ ] Object inspection/manipulation: reproduce looking at Dolores, screw LMB and rotation; note whether the existing raw camera hook is active. No distinct inspection dispatch is claimed.
- [ ] Book/document: reproduce Open book E vs Q, close Esc vs Backspace, scroll R vs G. Compare displayed controller input with the fallback mapping. **No document-specific wheel routing or Esc cancel is claimed.** Esc remains pause in undetected world contexts.
- [ ] Swim/dive and parachute: record existing Foot fallback and camera behavior; the named sections are not selected automatically.
- [ ] Vehicle recovery/towing: reproduce each scripted prompt; record controller-input fallback, available mappings and missing semantic state.
- [ ] House interactions and scripted missions: confirm actual displayed controller input works; diagnose unresolved action/state without inventing addresses.
- [ ] Minigames: explicitly toggle U, test stick/button fallbacks, leave with U; pause menus must still take priority. Check held inputs at mode changes.
- [ ] Cinematic camera: verify existing seat mappings and log director changes; do not treat Other as proof of inspection or a cutscene action map.
- [ ] F10 rebind: change a key, resolve a conflict with keep/swap/cancel, restore a single action/section/all. Changes go to the experimental file, input updates live, keyboard icons fall back to controller pictures until restart; verify the new safe keys after restart.
- [ ] Device switching: keyboard/mouse -> Xbox -> keyboard/mouse; repeat with a real PlayStation pad. Verify Xbox/PlayStation symbols, controller triggers/sticks and mouse handback; no controller hardware test is implied by Rust tests.
- [ ] Focus/F10: Alt+Tab, Alt+Enter, focus loss/recovery and F10 while holding keys/buttons. Record any recapture issues separately; no claim of a complete focus-transition overhaul.
- [ ] Switch off: compare original controls and prompts against 1.3.2; verify normal custom controls.ini still applies. Original gameplay must be tested separately, not inferred solely from automated tests.
- [ ] Deployment/rollback: close game, deploy twice, roll back, inspect settings/saves/cache; verify official file hashes remain unchanged and archives were never copied.

## Verification ledger

- Unmodified release baseline: Rust 1.100.1 succeeded; subsequently repaired and used repository-pinned Rust 1.98.1, baseline succeeded (2m 11s).
- First regression run: 7 of 10 input tests and all 3 new prompt tests failed against behavior-preserving scaffolding; 3 input tests already matched existing behavior.
- Implementation run: 10/10 input regression tests and 3/3 prompt tests passed. Full larp-game library: 87 passed.
- Modified release build passed. First scripts/check.ps1 stopped on seven clippy byte-slice warnings in new tests; corrected before rerunning. No unrelated deprecation/rendering edits.
- Deployment fixtures reproduced the junction-ancestor isolation gap, then passed after ancestor/descendant link rejection. Fixtures check configured executable names/spaces, separate files, no archives, build failures and rollback. The Cargo/git boundaries in these synthetic fixtures are stubbed; the real deployment must additionally run a real build.
- Independent code review: no critical finding; deployment junction issue fixed and re-reviewed; switch documentation and explicit custom-file override clarified. No blocking concern remained in the review.
- Final full-check/build/deployment results are recorded below after execution. **Gameplay validation is not performed by these automated tests.**

## Second milestone: menu/map mouse integration

The existing hover/drag/zoom hooks were present, but `mnk::window_message` delegated straight to `mouse::handle_window_message` when bindings.ini was off. That branch never fed menumouse cursor events or took its pad pulses. PC Enhanced now feeds those hooks and translates menu/map click semantics back into bindable physical inputs (`pcmouse.rs`), rather than adding a second action map. Custom LMB/RMB/side-button/wheel mappings therefore remain the binding engine's. Map LMB becomes a click only on release without a drag; map zoom uses the existing native zoom hook or trigger fallback. Middle-click follows the configured middle-button action. Focus loss, F10 and controller use suppress the pointer's game input. Held menu mouse buttons wait for release after returning to the world; raw mouse camera counts are suppressed while the menu owns the pointer.

Three new regression tests failed before the adapter implementation and passed afterward: click/held transition, wheel routing, and map click-release/zoom isolation. A fourth test confirms that rebinding LMB away from Select changes the actual dispatched action. Cursor hover, panning and zoom still require gameplay validation; unit tests exercise the packet and binding behavior, not a rendered game.

## Final milestone results

- Required `cargo build --release -p larp`: passed on pinned Rust 1.98.1; final deploy build completed in 1m 09s, repeat deployment build in 0.14s.
- Required `powershell -ExecutionPolicy Bypass -File .\scripts\check.ps1`: passed, clippy with warnings denied. GPU 558, HLE 370, shader 143, pipeline 13, application 51 tests passed: **1,135 passed, 31 ignored, 0 failed**.
- Additional `cargo test -p larp-game --lib -- --test-threads=1`: **87 passed**, 0 failed. The required check script does not include this library, so it was run separately.
- New tests across both source milestones: 10 input-policy, 3 prompt-policy and 5 menu/map mouse tests. The MMB review gap was reproduced and fixed before the final suite. Independent review found no remaining blocking concern.
- Deployment fixture suite passed, including junction rejection, explicit configured title name, build failure preservation and rollback. Real isolated setup, CLI `--help`, both launch-argument dry runs, executable rollback and redeployment passed. A first truncated CLI pipe caused a broken-pipe exit; the full captured-output CLI retry exited successfully.
- The deployed executable's SHA-256 equals the final release artifact. No game archives were copied. The experiment holds independent copied runtime/data/cache. Real rollback/redeploy preserved experimental save and settings hashes.
- All **20,575 official app files** matched their pre-setup SHA-256 snapshot after deployment/rollback, including original saves, controls and shader cache.
- Asset policy passed for 612 source files at the end of implementation. Runtime/game-derived files, saves, caches, local configuration manifests, absolute private paths and logs are outside the repository.
- No launcher source changes; launcher tests not required. No game launched, no gameplay or controller hardware validation claimed. Every manual checklist box remains unchecked.

| Commit/milestone | Files modified | Root cause/change |
|---|---|---|
| `2ca1b8e`: input/prompt safeguards | `binds.rs`, `binds/rebind.rs`, `mouse.rs`, new `pc-enhanced.txt`; `larp-game/prompts.rs`, `prompts/hook.rs`; `README.md`, `docs/SWITCHES.md`, this audit | Menu ownership refilled held keys as new world actions; prompt keyboard children cached one context and old rebinding glyphs. Opt-in quarantine, selected preset/default resets, conflict filtering and conservative keycap fallback. |
| `d4018cc`: menu/map mouse | `gameinput.rs`, `gameinput/mouse.rs`, new `gameinput/pcmouse.rs`; `CHANGELOG.md`, switch reference and this audit | Existing menu/map cursor hooks only had packets from the simple mapper. Connect them to the normal mapper while preserving rebinding and isolating clicks/wheel. |
| `d3ab1aa`: deployment | New `scripts/deploy-pc-enhanced.ps1`, `scripts/start-pc-enhanced.ps1`, `scripts/test-pc-enhanced-deployment.ps1` | Build/deploy/rollback without touching official files or duplicating game archives; launcher-resolved title, copied runtime/cache/data, stopped-game checks and path isolation. |

Remaining work is the unresolved context/native-action/dynamic-prompt and ergonomic coverage listed above, followed by actual on/off gameplay tests. These successful milestones are not a claim that the full requested overhaul is complete.