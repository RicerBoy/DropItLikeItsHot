# Choosing graphics settings

In **Settings → Advanced → Further switches**, put `GRAPHICS_CONTROLS=1` on its own line and reopen the launcher. Choose **Advanced** on Graphics or in F10 on Ray tracing or Detail. The F10 view lasts until exit. Remove the switch to return to the usual menus. Existing DILH settings stay active. The next sections cover the four new native controls and the optional reflection grid.

These notes cover game build 1.0.2.1. **Experimental** means we can trace a setting into a rendering decision, but the visible result can depend on the scene. Matching values in one pass do not prove that entire tiers are equivalent. Keep any existing selection when comparing other settings.

- **Live** sends a request while you play. An allocated texture may keep its old size until the game builds it again.
- **Reset** requests a renderer reset in F10. Give the picture time to settle before comparing.
- **Held** keeps the normal player's allowed quality at Low. The preset cannot raise it.
- **Default** clears the explicit choice. An environment override, the selected profile or DILH's own default can still determine the result.

## Light and reflections

| Setting | F10 | What to compare |
|---|---|---|
| `global_illumination_quality` | Reset | With the normal grid, Ultra traces reflections at the internal render size. Lower GI tiers reduce that grid. Hold the upscaler and its mode fixed. |
| `reflection_quality` | Reset | One target uses a smaller size at Low than at Medium and above. Compare it separately from GI, mirror quality and water reflections. |
| `reflection_resolution` | Restart | Auto follows GI. Full traces at the internal render size on Medium and High GI. Low and Ultra are unchanged. |
| `lighting_quality` | Live | A lighting path switches above Low. Compare a lit area with the same time of day. |
| `alpha_transmission` | Live | Low and the higher tiers select different modes for thin surfaces. Check backlit leaves and cloth. |
| `water_lighting_quality` | Reset | A water lighting flag changes above Low. Keep simulation and reflection sizes fixed. |
| `subsurface_scatter_quality` | Reset | A scattering path changes at High. Compare a face in side light. Keep exposure and denoising fixed. |

## Shadows

| Setting | F10 | What to compare |
|---|---|---|
| `rt_directional_shadows` | Held | Higher settings can remove sun shadows from hair. The sun map size below is independent. |
| `rt_local_shadows` | Held | Higher settings can introduce blocks around lamps. Local shadow map quality is separate. |
| `directional_shadow_quality` | Reset | Medium requests a smaller base sun map than Low. High and Ultra request larger ones. Additional passes can reduce the size. |
| `local_shadow_quality` | Reset | Medium and High share a requested size. Ultra also enables another lamp path. Resource limits can change the size used. |
| `shadow_alpha_shadow_quality` | Live | See-through shadow maps depend on the sun map. High uses its full width, Medium and Ultra half, Low a quarter. Compare after a fresh launch with tinted or particle shadows active. |
| `shadow_grass_shadows` | Live | Low clears the grass shadow flag. Higher choices set it. |
| `shadow_soft_shadows` | Reset | The filter selector has four distinct outputs. Compare the same shadow edge at all tiers. |
| `directional_screen_space_shadow_quality` | Live | The screen-space blend clamps at 1. Check contact edges in direct light. |
| `world_height_shadow_quality` | Live | The terrain blend also clamps at 1. Use a distant hillside. |

## Texture and detail

| Setting | F10 | What to compare |
|---|---|---|
| `texture_streaming_quality` | Live | The game changes several groups of streaming rules. DILH's Texture detail can limit the requested mip levels separately. Revisit the same scene after streaming settles. |
| `decal_quality` | Live | One decal path changes at High. Compare surface markings at a fixed distance. |
| `fur_display_quality` | Live | One fur path changes at High. Compare the same animal at the same distance. |
| `imposter_quality` | Live | Low and Medium agree on two parameters for distant stand-ins. High and Ultra each change one. Check transitions as the camera moves away. |

## Reflection resolution

In Advanced, select **Full** and restart. Check the game log for `full reflection grid enabled`. With Medium or High GI the tier line should report `upscale 0`. Auto normally reports `upscale 1` at those tiers. Full refers to the render size before display upscaling. The setting leaves GI probe density, accumulation limits, reflection quality and the RT preset alone. GPU memory use and rendering time can increase.

The menu stores `reflection_resolution` for the next launch with graphics controls enabled. To override either menu, use `LARP_REFLECTION_RESOLUTION=full` or `auto`. The override also works on its own. Remove it to return control to the menu. If the log reports a failed check the game keeps its normal grid. Keep the Ultra guard and reflection shader fixes on.

Use fresh launches for GI comparisons. When switching back from Ultra in a running session, the game can keep Ultra's probe spacing even on Auto.

## Four controls exclusive to the new view

These four requests are active only with `GRAPHICS_CONTROLS=1`. Switching back to Simple keeps them active. Removing the switch preserves the entries in settings.ini and lets the game decide. The native Graphics menu and the settings it submits agree on the values below. The size of any visual change on PC is unverified. An unexpected value from the game leaves that field untouched and disables its row for the run.

| Advanced setting in F10 → Detail | Values | What to compare |
|---|---|---|
| `ambient_lighting_quality` | Low through Ultra | Ambient shading in an area protected from direct light. Leave GI, time of day and exposure unchanged. |
| `particle_lighting_quality` | Low through Ultra | Lighting on the same particle effect. Particle count and particle shadows have separate controls. |
| `volumetrics_raymarch_quality` | Low through Ultra | Sampling through clouds and fog. Keep volumetric lighting and the resolution limit fixed. Check a fresh launch as well. |
| `sharpen_enabled` | Off, On | The game's sharpening stage. Compare the same edge at native resolution with upscaler sharpening off. Some rendering paths may skip this stage. |

Each also accepts `default`, which leaves the game's setting in place. The four keys can be used through Advanced without enabling the game's native Graphics menu.

## Developer fields with an unverified effect

The game can store a request without visibly changing the picture. F10 describes these fields when both graphics controls and Developer mode are on. The Advanced player view leaves them hidden. An inconclusive trace is insufficient grounds to delete a saved key or treat it as a working toggle.

| Fields | What still needs evidence |
|---|---|
| `desired_fps`, `graphics_quality_preset` | A consumer beyond the saved request. Use Frame rate, pacing or a launcher preset for those tasks. |
| `texture_quality`, `ped_max_texture_quality`, `hair_gpu_memory_budget` | Changes in the mips or allocations used by the same scene. Texture streaming is a separate field. |
| `volumetrics_quality`, `water_quality`, `water_reflection_ssr` | A distinct change in the relevant pass while lighting, raymarch limits and simulation stay fixed. |
| `async_compute_enabled`, `transfer_queues_enabled` | A change to queue use in the PC renderer. |
| `grass_lod`, `pom_quality`, `shadow_long_shadows` | A repeatable difference in distance, surface relief or shadow coverage. |
| `sharpen_intensity`, `ssro_sample_count`, `map_msaa` | A sampling or filtering change in the correct pass. Keep upscaler sharpening fixed. Test the map separately from the world. |

## Checking a change

Use a copy of the same save. Match the camera, lighting, upscaler, reconstruction mode and render size. Change one row, capture a settled frame and return to the original selection. For a size change, check the actual allocation and pass dimensions across a fresh launch as well. A log of a saved value alone proves only that the request reached the settings system.
