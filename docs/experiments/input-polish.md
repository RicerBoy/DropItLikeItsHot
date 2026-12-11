# PC Enhanced follow-up: F10, radial pointing and menu camera controls

## Evidence and changes

The player confirmed that the previous build improved ordinary controls and the Tab wheel, with clear
keyboard labels. Remaining reports: F10 ignored a new G binding; the wear-style D-pad prompt stayed an
Xbox symbol; wheel mouse selection felt unstable; Photo Studio showed controller-stick L/R symbols,
and pressing R decreased its camera-speed slider.

The F10 release barrier required an entirely empty key poll. A regression reproduces Enter down followed
by another key at the next poll, with no empty sample between them. The enhanced barrier now waits only
for the initiating action to be released and processes the next key immediately. While explicitly
listening, a bounded one-key window-message buffer preserves short taps and their modifier snapshot.
Repeats do not replace the first new press, and nothing is recorded outside rebinding. The original
capture path remains in use when PC Enhanced is disabled. An isolated child-process test captures G,
saves a disposable file, checks the live binding/prompt metadata, and restores the action without restart.

Enhanced menus previously layered gameplay [general] bindings underneath their own complete table.
R therefore still pressed D-pad Left through radio_menu, changing Photo Studio's selected slider.
The enhanced Menu context now uses only [menu], consistently in dispatch, conflict descriptions and
prompt resolution. Replacing Select also removes the old inherited Enter alias. Original controls
retain their original layering. The existing click/key quarantine and wheel routing are preserved.

The normal mapper parsed point mode, but mouse.rs still emitted right-stick deflection from each
poll's motion, returning zero whenever the mouse stopped. Enhanced point mode in the detected Tab
context now accumulates a bounded relative pointing position while the wheel is open. It retains that
position until further motion, and resets on wheel entry/exit, capture loss, F10, rebinding or controller
ownership. It discards counts preceding entry. Total small motion is independent of how polls split it.
The existing step_distance setting (default 60 raw counts) controls its radius; sensitivity/stick_speed
still scale travel. Radial pointing follows screen direction, independently of camera invert-Y.
The title still chooses its own sectors; this is not a native clickable-item/hover hook.

Mixed compound prompts previously required every represented direction to use the same key. Common
four-direction layouts now display WASD or Arrows. Arbitrary rebound groups construct two/four live
single-control children; each follows the same binding provider and revision. Unsupported/unbound or
unrenderable directions retain the original artwork. Controller-specific wrappers are unchanged.

The circular L and R in Photo Studio are stick symbols, not letter keys. The existing Menu table already
maps its movement to WASD. Its mouse path deliberately suppressed right-stick motion to permit cursor
navigation. PC Enhanced now offers an explicit generic-menu analogue gesture: hold Alt and move the mouse
for the right stick. Its live label is Alt+Mouse; movement is WASD. Releasing Alt returns the menu cursor.
This route requires the foreground client area, excludes map/F10/controller ownership, and uses the
existing menu and raw-motion hooks. No separate automatic Photo Studio detector or new game address is
introduced. This remains a consistent fallback until a verified photo-specific signal is available.

## Manual checks for this build

- Open pause, then F10 > Controls > Menus and map > Select. Press Enter, release it and press G normally.
  Expect G in the action row and, after closing F10, in the existing pause prompt. G must open Map.
  Restore only that action with Delete outside capture mode; expect its shipped LMB/Space/Enter inputs.
  Preserve an existing custom binding instead if applicable. Repeat with a fast tap and Shift+G.
- Hold Tab, switch to Items with E, and check Wear style: WASD should replace the D-pad picture.
  Move to each sector, stop moving and check that selection stays stable; change direction and reopen
  the wheel. Repeat after Alt+Tab, F10 and physical controller use. Wheel scrolling must stay in the wheel.
- Enter Photo Studio: Move should show WASD and Angle should show Alt+Mouse. Test WASD translation,
  Alt+mouse rotation, and release Alt to select panel controls. R and L must not act as inherited gameplay
  aliases. Q/E switch tabs where those shoulder controls are represented by live prompts. Verify the
  title's header separately: artwork embedded outside the icon movie may need a separate investigation.
- Close Photo Studio/pause with Esc and RMB, including a held cancel, and check no firing, crouching or
  reopened pause. Verify map dragging/zooming and ordinary aiming still behave as before.
- Switch to real Xbox and PlayStation controllers and check their symbols and sticks. Run Original controls
  separately to compare its unchanged capture, layering and mouse paths.

## Boundaries

Automated tests verify mapping, capture buffering, saved revision updates, generated classes, radius handling,
menu isolation and handoff gates. They cannot establish the subjective feel of the wheel or physical-controller
behavior. No gameplay pass is implied by those tests. Photo Studio still shares Menu detection, so Alt+mouse
is explicit rather than automatic. Phone, books, object inspection and other unresolved contexts remain
outside this milestone. No rendering, shader translator or pipeline-cache source changes are included.

## Verification record (2026-12-11)

- The initial release-barrier and menu-radio leakage regressions failed on the previous behavior,
  then passed with the fixes. The generated-movie test also required the new direction groups.
- Required check script: clippy with warnings denied passed; 1,153 tests passed, 31 ignored,
  zero failures (GPU 558, HLE 388, shader 143, pipeline 13, application 51).
- Additional complete game-library suite: 94 passed, zero failures.
- Deployment/rollback fixtures and source asset policy passed. Independent review findings about
  background capture, modifier snapshots and skipped-poll resets were addressed and re-reviewed;
  no remaining Important finding was reported.
- Required release build through the deployment script: succeeded in 1m 07s. The isolated
  experimental executable built from source commit `337bee5` matches the release SHA-256:
  `FC876DBFE11418357A011A98187F84C5B4062D915C9F9094642AEB395766B724`.
- After deployment, 20,593 experimental data/cache/config files retained their size and modification
  timestamp. The custom controls file's SHA-256 matched its pre-deployment backup. The old executable
  is retained by the deployment script for rollback; current save/settings data were backed up first.
- The official installation was not overwritten. No shader-translator or pipeline-cache source changed.
  Launcher code was not modified; launcher tests were not required.
- At deployment the new build had not yet been gameplay-validated; the supplied screenshots documented
  the preceding build. After testing the deployed follow-up, the owner reported that everything was
  working well and there was no noticeable performance drop (2026-12-11). This is qualitative gameplay
  feedback on one machine, not a controlled performance benchmark or an itemized sign-off for every
  checklist case. A complete on/off comparison, physical Xbox/PlayStation handoff matrix and additional
  photo-header checks are still useful for maintainer validation. No post-fix screenshots are included.
- Test machine reported by the owner: Windows 11, Ryzen 5 5600, RTX 4060 8 GB, 32 GB RAM; larp-dilih 1.3.2
  and the existing build-checked title input hooks. New behavior remains opt-in.
