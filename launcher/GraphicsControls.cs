// Opt-in graphics controls. The title settings file stays authoritative. The launcher's
// copy is a display cache, so an unrelated Play cannot undo a later F10 edit.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;

namespace Larp
{
    sealed class GraphicsControls
    {
        public const string Switch = "LARP_GRAPHICS_CONTROLS";
        const string View = "graphics_view";
        readonly Opt preset;
        readonly Dictionary<string, Opt> rows = new Dictionary<string, Opt>();
        readonly HashSet<string> advanced = new HashSet<string>();
        readonly Dictionary<string, string> pending = new Dictionary<string, string>();

        public static bool Enabled(Store s)
        {
            return Settings.FurtherOn(s, Switch) ?? Settings.WordOn(Environment.GetEnvironmentVariable(Switch));
        }

        // Embedded in the launcher and F10. Rust checks every key, choice and timing against
        // the actual setting. Use the same preset values as the established launcher row.
        public GraphicsControls(List<Opt> list)
        {
            preset = list.Find(o => o.Key == "raytracing");
            preset.Group = Group.Rendering;
            preset.Label = "RT preset";
            preset.Hint = "Changes sun and lamp shadows, ray-tracing geometry, moving shadows and distant lights. Sun and lamp shadows stay Low to avoid missing hair shadows and blocky lights. GI and reflection quality are separate. Custom keeps the individual choices.";
            preset.Names[preset.Names.Length - 1] = "Custom";
            list.Insert(list.IndexOf(preset), new Opt(Group.Rendering, View, "Graphics view", "simple",
                new string[] { "simple", "advanced" }, new string[] { "Simple", "Advanced" },
                "Advanced adds individual settings. Experimental rows have unverified effects. Switching views keeps every choice and leaves Developer mode alone.")
                { Env = "LARP_GRAPHICS_VIEW", Sets = new string[] { null, "advanced" } });
            list.RemoveAll(o => o.Key == "rt_clarity");
            int at = list.IndexOf(preset) + 1;
            using (StreamReader reader = new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("graphics.txt")))
            {
                string line;
                while ((line = reader.ReadLine()) != null)
                {
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    string[] fields = line.Split('|');
                    if (fields[0] == "note") continue; // F10 guidance for Developer mode only.
                    if (fields[0] == "preset")
                    {
                        int i = Array.IndexOf(preset.Values, fields[1]);
                        string[] v = fields[2].Split(' ');
                        if (i < 0 || string.Join(" ", preset.Presets[i]) != fields[2]) throw new InvalidDataException("RT preset mismatch");
                        preset.Notes[i] = "Sun " + v[0] + ", lamps " + v[1] + ", geometry " + v[2] + ", moving " + v[3] + ", distant " + v[4] + ".";
                        continue;
                    }
                    string key = fields[1];
                    bool trial = fields[0] == "experimental";
                    if (fields[0] != "simple") advanced.Add(key);
                    string[] values = ("default " + fields[4]).Split(' ');
                    string[] names = Array.ConvertAll(values, v => char.ToUpperInvariant(v[0]) + v.Substring(1));
                    string timing = fields[3] == "now" ? "applies live" : fields[3] == "reset" ? "requires a renderer reset" : "requires a restart";
                    var row = new Opt(Group.Rendering, key, fields[2], "default", values, names,
                        (trial ? "Experimental. " : "") + "In F10 this " + timing + ". " + fields[5])
                    {
                        Ini = key,
                        Tags = Array.ConvertAll(values, v => RenderMarks.Tag(key, v) ?? (trial && v != "default" ? "Test" : null))
                    };
                    row.NamesFor = s =>
                    {
                        if (row.Has(s.Get(key, row.Otherwise))) return names;
                        string[] marked = (string[])names.Clone();
                        marked[0] = "Default (unrecognized value kept)";
                        return marked;
                    };
                    if (key == "gi_high_plus") row.Idle = s => s.Get("global_illumination_quality", "default") == "high" ? null : "Needs Global illumination at High.";
                    rows.Add(key, row);
                    list.Insert(at++, row);
                }
            }
            preset.Notes[preset.Notes.Length - 1] = "Keeps the individual settings.";
        }

        // Use the same aliases as env_value in larp-hle. An invalid final switch is ignored there.
        public bool Overrides(Store s)
        {
            bool changed = false;
            List<string> items = Settings.ExtraItems(s.Get("extra", ""));
            foreach (string key in new string[] { "rt_clarity", "gi_high_plus", "reflection_resolution" })
            {
                string name = "LARP_" + key.ToUpperInvariant();
                string last = items.FindLast(item => Switches.Full(item.Substring(0, item.IndexOf('='))) == name);
                string value = last == null ? "" : last.Substring(last.IndexOf('=') + 1).Trim().ToLowerInvariant();
                string[] aliases = key == "rt_clarity" ? new string[] { "0", "1", "2", "3", "4", "5", "rr", "rr_passthrough" }
                    : key == "reflection_resolution" ? new string[0] : new string[] { "0", "1", "true", "false", "yes", "no" };
                bool valid = (value != "default" && rows[key].Has(value)) || Array.IndexOf(aliases, value) >= 0;
                string why = valid ? "Fixed by " + name + "=" + value + " in Further switches." : null;
                if (rows[key].Disabled != why) changed = true;
                rows[key].Disabled = why;
            }
            return changed;
        }

        public bool Shown(Store s, Opt o)
        {
            return !advanced.Contains(o.Key) || s.Get(View, "simple") == "advanced";
        }

        public bool Owns(Opt o) { return o.Key == preset.Key || rows.ContainsKey(o.Key); }

        // Mirror settings::parse for display and matching only. The original INI spelling
        // stays on disk until the player explicitly changes this key.
        static readonly string[] Clarity = { "off", "crisp", "raw", "gi", "max", "auto" };
        static readonly string[] Shadows = { "default", "low", "medium", "high", "ultra" };

        public string Choice(Dictionary<string, string> file, string key)
        {
            string value;
            if (!file.TryGetValue(key, out value)) return "default";
            Opt opt;
            string[] choices = rows.TryGetValue(key, out opt) ? opt.Values : Array.IndexOf(preset.Inis, key) >= 0 ? Shadows : null;
            if (choices == null) return value;
            string named = Array.Find(choices, v => String.Equals(v, value, StringComparison.OrdinalIgnoreCase));
            if (named != null) return named;
            double n;
            if (Double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out n))
                for (int i = 0; i < choices.Length - 1; i++)
                    if (Math.Abs(n - i) < 1e-4) return key == "rt_clarity" ? Clarity[i] : choices[i + 1];
            return value;
        }

        public void Read(Store s, Dictionary<string, string> file)
        {
            pending.Clear();
            foreach (string key in rows.Keys) s.Set(key, Choice(file, key));
            foreach (string key in preset.Inis) if (!rows.ContainsKey(key)) s.Set(key, Choice(file, key));
            Match(s);
        }

        void Match(Store s)
        {
            int i = Array.FindIndex(preset.Presets, p => p != null &&
                Array.TrueForAll(preset.Inis, key => s.Get(key, "default") == p[Array.IndexOf(preset.Inis, key)]));
            s.Set(preset.Key, i < 0 ? "custom" : preset.Values[i]);
        }

        void Change(Store s, string key, string value)
        {
            pending[key] = value;
            s.Set(key, value);
        }

        public static void Pick(Store s, Opt o, string value)
        {
            GraphicsControls g = s.Graphics;
            if (g == null && o.Key == "rt_clarity") s.ClarityPicked = true;
            if (g == null || !g.Owns(o)) { s.Set(o.Key, value); return; }
            if (o.Key == g.preset.Key)
            {
                string[] values = g.preset.Presets[Array.IndexOf(g.preset.Values, value)];
                if (values != null)
                    for (int i = 0; i < values.Length; ++i) g.Change(s, g.preset.Inis[i], values[i]);
            }
            else g.Change(s, o.Key, value);
            g.Match(s);
        }

        // Console presets also set some keys directly. Their explicit overrides win.
        public void ConsoleChoice(Store s, ConsolePreset p)
        {
            foreach (string[] row in p.Rows)
            {
                Opt opt;
                if (row[0] == preset.Key) Pick(s, preset, row[1]);
                else if (rows.TryGetValue(row[0], out opt)) Pick(s, opt, row[1]);
            }
            foreach (string[] kv in p.Ini) if (rows.ContainsKey(kv[0])) Change(s, kv[0], kv[1]);
            Match(s);
        }

        // A console profile can set one preset member explicitly (e.g. BVH Low).
        public bool MatchesConsole(ConsolePreset p, string value, Dictionary<string, string> file)
        {
            string[] values = preset.Presets[Array.IndexOf(preset.Values, value)];
            for (int i = 0; i < preset.Inis.Length; i++)
            {
                string key = preset.Inis[i];
                string[] specific = Array.Find(p.Ini, pair => pair[0] == key);
                if (Choice(file, key) != (specific == null ? values[i] : specific[1])) return false;
            }
            return true;
        }

        public void Write(Dictionary<string, string> file, Dictionary<string, string> set)
        {
            foreach (var kv in pending)
                if (kv.Value != "default" || file.ContainsKey(kv.Key)) set[kv.Key] = kv.Value;
        }
        public void Written() { pending.Clear(); }
    }
}
