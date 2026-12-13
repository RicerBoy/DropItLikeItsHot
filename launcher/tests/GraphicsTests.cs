using System;
using System.IO;

namespace Larp
{
    static partial class LauncherTests
    {
        static void GraphicsRoundTrips(string path)
        {
            foreach (string mode in new string[] { "off", "crisp", "gi", "max", "raw", "auto", "future", "3" })
            {
                var s = Stored("extra", "GRAPHICS_CONTROLS=1", "clarity_off_141", "1");
                var opts = Settings.ForStore(s);
                File.WriteAllText(path, "rt_clarity = " + mode + "\n");
                Settings.Pull(s, opts, path);
                Settings.Push(s, opts, path);
                s.Set("extra", "");
                var legacy = Settings.ForStore(s);
                Settings.Pull(s, legacy, path);
                Settings.Push(s, legacy, path);
                s.Set("extra", "GRAPHICS_CONTROLS=1");
                opts = Settings.ForStore(s);
                Settings.Pull(s, opts, path);
                Settings.Push(s, opts, path);
                Same("opt-out keeps denoiser " + mode, GameIni.Read(path)["rt_clarity"], mode);
            }
            var old = Stored("synced", "1", "clarity_off_141", "1");
            var original = Settings.ForStore(old);
            var clarity = Array.Find(original, o => o.Key == "rt_clarity");
            File.WriteAllText(path, "rt_clarity = raw\n");
            Settings.Pull(old, original, path);
            GraphicsControls.Pick(old, clarity, "crisp");
            Settings.Push(old, original, path);
            Same("legacy choice explicitly replaces Raw", GameIni.Read(path)["rt_clarity"], "crisp");
            File.WriteAllText(path, "rt_clarity = max\n");
            Settings.Push(old, original, path);
            Same("later F10 change survives a second Play", GameIni.Read(path)["rt_clarity"], "max");
            ConsolePresets.Apply(old, ConsolePresets.Find("dilih"), 32, path);
            Settings.Push(old, original, path);
            Same("an explicit console profile can still choose Off", GameIni.Read(path)["rt_clarity"], "off");

            string saved = Environment.GetEnvironmentVariable(GraphicsControls.Switch);
            try
            {
                Environment.SetEnvironmentVariable(GraphicsControls.Switch, null);
                var s = Stored("extra", "GRAPHICS_CONTROLS=1", "graphics_view", "advanced");
                var opts = Settings.ForStore(s);
                Func<string> enabled = delegate
                {
                    var env = Settings.Environment_(s, opts, @"X:\pkg\bin\larp.exe");
                    return env.ContainsKey(GraphicsControls.Switch) ? env[GraphicsControls.Switch] : "";
                };
                Same("extra enables this launch", enabled(), "1");
                s.Set("extra", "");
                Same("deleting the opt-in affects the next Play", enabled(), "");
                Environment.SetEnvironmentVariable(GraphicsControls.Switch, "1");
                Same("inherited opt-in still works", enabled(), "1");
                s.Set("extra", "GRAPHICS_CONTROLS=0");
                Same("explicit zero beats the inherited opt-in", enabled(), "0");
            }
            finally { Environment.SetEnvironmentVariable(GraphicsControls.Switch, saved); }

            var advanced = Stored("extra", "GRAPHICS_CONTROLS=1", "clarity_off_141", "1");
            var rows = Settings.ForStore(advanced);
            string ini = "global_illumination_quality = HIGH\nrt_clarity = 2\nbvh_quality = 2.0\nrt_dynamic_shadows = 1\n"
                       + "rt_lod_light_shadows = On\nrt_directional_shadows = 0\nrt_local_shadows = Low\ngi_high_plus = 0.0\n";
            File.WriteAllText(path, ini);
            Settings.Pull(advanced, rows, path);
            foreach (string view in new string[] { "simple", "advanced" })
            {
                advanced.Set("graphics_view", view);
                Same(view + " canonical graphics choices", advanced.Get("global_illumination_quality", "") + " " + advanced.Get("rt_clarity", "")
                    + " " + advanced.Get("bvh_quality", "") + " " + advanced.Get("rt_dynamic_shadows", "") + " " + advanced.Get("gi_high_plus", ""),
                    "high raw high on off");
                Same(view + " recognizes a numeric RT preset", advanced.Get("raytracing", ""), "high");
                Settings.Push(advanced, rows, path);
                Same(view + " keeps original INI text", GameIni.Read(path)["bvh_quality"] + " " + GameIni.Read(path)["global_illumination_quality"], "2.0 HIGH");
            }
            File.WriteAllText(path, "global_illumination_quality = 2\nrt_clarity = 4\nrt_dynamic_shadows = 1.02\n");
            Settings.Pull(advanced, rows, path);
            Same("GI index and non-contiguous denoiser codes", advanced.Get("global_illumination_quality", "") + " " + advanced.Get("rt_clarity", ""), "high max");
            Same("invalid number stays unrecognized", advanced.Get("rt_dynamic_shadows", ""), "1.02");
        }

        static void GraphicsTests()
        {
            string folder = Path.Combine(Path.GetTempPath(), "graphics-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                string path = Path.Combine(folder, "settings.ini");
                GraphicsRoundTrips(path);
                Store s = Stored("extra", "GRAPHICS_CONTROLS=1");
                Opt[] opts = Settings.ForStore(s);
                File.WriteAllText(path, "[picture]\nrt_clarity = max\nbvh_quality = high\n");
                Settings.Pull(s, opts, path);
                Settings.Push(s, opts, path);
                Same("Play preserves an F10-only denoiser", GameIni.Read(path)["rt_clarity"], "max");
                Same("launcher has an advanced view", Array.Exists(opts, o => o.Key == "graphics_view").ToString(), "True");
                Func<string, Opt> row = key => Array.Find(opts, o => o.Key == key);
                Same("Simple offers GI", Settings.ShownIn(row("global_illumination_quality"), s).ToString(), "True");
                Same("Simple hides individual RT controls", Settings.ShownIn(row("bvh_quality"), s).ToString(), "False");
                Same("Simple hides lamp map detail", (row("local_shadow_quality") != null && !Settings.ShownIn(row("local_shadow_quality"), s)).ToString(), "True");
                Same("disputed fields stay out of graphics", (row("texture_quality") == null && row("water_quality") == null && row("sharpen_intensity") == null).ToString(), "True");
                Same("resolution opt-in only", (row("reflection_resolution") != null && Array.Find(Settings.ForStore(Stored()), o => o.Key == "reflection_resolution") == null).ToString(), "True");
                if (row("reflection_resolution") == null) return;
                Same("Simple hides the grid", Settings.ShownIn(row("reflection_resolution"), s).ToString(), "False");
                string[] more = { "ambient_lighting_quality", "particle_lighting_quality", "volumetrics_raymarch_quality", "sharpen_enabled" };
                foreach (string name in more)
                {
                    Same(name + " is an optional control", (row(name) != null && Array.Find(Settings.ForStore(Stored()), o => o.Key == name) == null).ToString(), "True");
                    if (row(name) == null) return;
                    Same(name + " hidden in Simple", Settings.ShownIn(row(name), s).ToString(), "False");
                    Same(name + " values", string.Join(" ", row(name).Values), name == "sharpen_enabled" ? "default off on" : "default low medium high ultra");
                }
                Same("view selector belongs to the first rendering section", row("graphics_view").Group.ToString(), "Rendering");
                Same("held sun and lamp stay protected", Array.Exists(opts, o => o.Key == "rt_directional_shadows" || o.Key == "rt_local_shadows").ToString(), "False");
                Same("existing mixed RT values are Custom", row("raytracing").Of(s), "custom");
                GraphicsControls.Pick(s, row("graphics_view"), "advanced");
                Same("Advanced without Developer mode", Settings.ShownIn(row("reflection_quality"), s) + " " + Settings.Dev(s), "True False");
                foreach (string name in more)
                {
                    Same(name + " is an Advanced experiment", (Settings.ShownIn(row(name), s) && row(name).Hint.Contains("Experimental")).ToString(), "True");
                    GraphicsControls.Pick(s, row(name), name == "sharpen_enabled" ? "off" : "ultra");
                }
                Same("independent grid", string.Join(" ", row("reflection_resolution").Values), "default auto full");
                Same("grid shown in Advanced with timing", (Settings.ShownIn(row("reflection_resolution"), s) && row("reflection_resolution").Hint.Contains("restart")).ToString(), "True");
                GraphicsControls.Pick(s, row("reflection_resolution"), "full");
                Same("reflection timing", row("reflection_quality").Hint.Contains("renderer reset").ToString(), "True");
                Same("shadow map timing", row("directional_shadow_quality").Hint.Contains("renderer reset").ToString(), "True");
                Same("tier warning", row("shadow_alpha_shadow_quality").Hint.Contains("High").ToString(), "True");
                Same("sun contact choices", string.Join(" ", row("directional_screen_space_shadow_quality").Values), "default 0 1 2 3");
                Same("streaming remains experimental", row("texture_streaming_quality").Hint.Contains("Experimental").ToString(), "True");
                Same("skin control available", Settings.ShownIn(row("subsurface_scatter_quality"), s).ToString(), "True");
                Same("high plus timing", row("gi_high_plus").Hint.Contains("restart").ToString(), "True");
                Same("GI Ultra keeps the console warning", (RenderMarks.Warning(row("global_illumination_quality"), "ultra") != null).ToString(), "True");
                GraphicsControls.Pick(s, row("raytracing"), "ultra");
                Same("preset to individual controls", row("bvh_quality").Of(s) + " " + row("rt_lod_light_shadows").Of(s), "ultra on");
                GraphicsControls.Pick(s, row("bvh_quality"), "medium");
                Same("individual control leaves preset", row("raytracing").Of(s), "custom");
                GraphicsControls.Pick(s, row("reflection_quality"), "high");
                Settings.Push(s, opts, path);
                foreach (string name in more)
                    Same(name + " writes only the requested selection", GameIni.Read(path)[name], name == "sharpen_enabled" ? "off" : "ultra");
                var saved = GameIni.Read(path);
                Same("RT presets leave the grid alone", saved["reflection_resolution"], "full");
                Same("preset cannot overwrite a later change", saved["bvh_quality"] + " " + saved["rt_dynamic_shadows"] + " " + saved["reflection_quality"], "medium on high");
                Same("no unrelated defaults written", saved.ContainsKey("global_illumination_quality") + " " + saved.ContainsKey("gi_high_plus"), "False False");
                GraphicsControls.Pick(s, row("bvh_quality"), "high");
                Same("matching a preset restores its label", row("raytracing").Of(s), "high");
                Settings.Push(s, opts, path);
                // Simulate an edit by F10 between a Pull and pressing Play.
                File.AppendAllText(path, "bvh_quality = low\nrt_clarity = future\n");
                Settings.Push(s, opts, path);
                Settings.Pull(s, opts, path);
                Settings.Push(s, opts, path);
                Same("stale preset and unknown values preserved", GameIni.Read(path)["bvh_quality"] + " " + GameIni.Read(path)["rt_clarity"], "low future");
                Same("stale preset no longer shown", row("raytracing").Of(s), "custom");
                Same("unknown setting is visibly preserved", row("rt_clarity").NamesFor != null
                    && row("rt_clarity").NamesFor(s)[0].Contains("unrecognized") ? "marked" : "unmarked", "marked");
                GraphicsControls.Pick(s, row("graphics_view"), "simple");
                Defaults.ResetPage(s, Settings.In(opts, row("graphics_view").Group));
                Settings.Push(s, opts, path);
                Same("Simple reset preserves custom advanced edits", GameIni.Read(path)["bvh_quality"] + " " + GameIni.Read(path)["reflection_quality"], "low high");
                GraphicsControls.Pick(s, row("reflection_quality"), "medium");
                string invalid = Path.Combine(path, "settings.ini");
                Same("write error is reported", (Settings.Push(s, opts, invalid) != null).ToString(), "True");
                Settings.Push(s, opts, path);
                Same("retry keeps the change", GameIni.Read(path)["reflection_quality"], "medium");
                Store overridden = Stored("extra", "GRAPHICS_CONTROLS=1\nRT_CLARITY=off\nGI_HIGH_PLUS=1");
                Opt[] locked = Settings.ForStore(overridden);
                Same("overrides explain why a field is unavailable", Array.FindAll(locked, o =>
                    (o.Key == "rt_clarity" || o.Key == "gi_high_plus") && !String.IsNullOrEmpty(o.Disabled)).Length.ToString(), "2");
                overridden.Set("extra", "GRAPHICS_CONTROLS=1\nRT_CLARITY=raw\nRT_CLARITY=invalid\nGI_HIGH_PLUS=no");
                overridden.Graphics.Overrides(overridden);
                Same("invalid last value cannot lock an editable setting", Array.Find(locked, o => o.Key == "rt_clarity").Disabled, null);
                Same("explicit off still locks a setting", (Array.Find(locked, o => o.Key == "gi_high_plus").Disabled != null).ToString(), "True");
                overridden.Set("extra", "GRAPHICS_CONTROLS=1\nREFLECTION_RESOLUTION=auto");
                overridden.Graphics.Overrides(overridden);
                Same("explicit Auto locks Full", (Array.Find(locked, o => o.Key == "reflection_resolution").Disabled != null).ToString(), "True");
                overridden.Set("extra", "GRAPHICS_CONTROLS=1\nREFLECTION_RESOLUTION=off");
                overridden.Graphics.Overrides(overridden);
                Same("invalid grid does not lock Full", (Array.Find(locked, o => o.Key == "reflection_resolution").Disabled == null).ToString(), "True");
                overridden.Set("extra", "GRAPHICS_CONTROLS=1");
                overridden.Graphics.Overrides(overridden);
                Same("removing a switch re-enables the row", Array.Find(locked, o => o.Key == "gi_high_plus").Disabled, null);
                Store fromFile = Stored("extra", "GRAPHICS_CONTROLS=1", "clarity_off_141", "1");
                Opt[] fresh = Settings.ForStore(fromFile);
                File.WriteAllText(path, "rt_clarity = crisp\nreflection_quality = high\n");
                Settings.Pull(fromFile, fresh, path);
                Settings.Push(fromFile, fresh, path);
                Same("keep an explicit Crisp after the 1.4.1 migration", GameIni.Read(path)["rt_clarity"], "crisp");
                ConsolePreset preset = Array.Find(ConsolePresets.All, p => p.Id == "dilih");
                ConsolePresets.Apply(fromFile, preset, 32, path);
                Settings.Push(fromFile, fresh, path);
                Settings.Pull(fromFile, fresh, path);
                Same("console profile can override the RT preset", GameIni.Read(path)["bvh_quality"], "low");
                Same("profile with an explicit BVH setting still matches", (ConsolePresets.Current(fromFile, fresh, 32, path) == preset).ToString(), "True");
                Same("console choice leaves unrelated hidden rows unchanged", GameIni.Read(path)["reflection_quality"], "high");
                GraphicsControls.Pick(fromFile, Array.Find(fresh, o => o.Key == "graphics_view"), "advanced");
                Same("Advanced reaches F10", Settings.Environment_(fromFile, fresh, @"X:\pkg\bin\larp.exe")["LARP_GRAPHICS_VIEW"], "advanced");
                using (var panel = new OptionsPanel(fromFile, null, 520, Settings.In(fresh, Group.Rendering), delegate { }))
                {
                    int advanced = panel.Height;
                    panel.Pick("graphics_view", 0);
                    panel.Grey();
                    panel.Fill();
                    Same("Simple removes Advanced rows from the layout", (panel.Height < advanced).ToString(), "True");
                    panel.Pick("graphics_view", 1);
                    panel.Grey();
                    panel.Fill();
                    Same("rebuilding the view keeps the reflection choice", panel.Picked("reflection_quality").ToString(), "3");
                }
                Store old = Stored("extra", "GRAPHICS_CONTROLS=1\nGRAPHICS_CONTROLS=0");
                Same("last switch wins", Array.Exists(Settings.ForStore(old), o => o.Key == "graphics_view").ToString(), "False");
            }
            finally { Directory.Delete(folder, true); }
        }
    }
}
