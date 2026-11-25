<#
.SYNOPSIS
Ranks the card's time per pipeline from a VICTORY_GPU_TIMING=1 run's log.

.DESCRIPTION
A diagnostics build (cargo build --profile diag -p victory --features
diagnostics) run with VICTORY_GPU_TIMING=1 logs, every
VICTORY_GPU_TIMING_RANK seconds (default 10), a block of absolute totals:

    gpu timing rank: 10.2 s, 31 frames, 212 kinds, 3512345 us
    gpu timing rank row: 812345 us, 930 commands, longest 2210 us: dispatch [compute 0123...]

Rows named "own prelude", "own card sync" and "own card compare" are our
own lists, timed by the wait for them (one submission round trip each
included; "own card sync" with no card copies to send is that alone).

This sums the blocks inside a window (by default the last 120 s of the log,
the harness's bench window: a bench run stops at the window's end) and
prints the heaviest keys per frame with their share, then the totals by
first word (draw, indexed, mesh, dispatch, copy, own, ...).

The timing run sends and waits for each list on its own (no relay), so its
frame rate is not the game's; the per-command card times are what it is for.

.EXAMPLE
powershell -NoProfile -File scripts\gpu_rank.ps1 C:\Users\me\xcl-harness\runs\20261125-031000-ap9-timing
.EXAMPLE
powershell -NoProfile -File scripts\gpu_rank.ps1 run\stderr.txt -From 2026-11-25T02:20:00 -To 2026-11-25T02:22:00 -Top 60 -Json rank.json
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Log,
    [double]$Last = 120,
    [string]$From,
    [string]$To,
    [int]$Top = 40,
    [string]$Json
)
$ErrorActionPreference = 'Stop'
$inv = [System.Globalization.CultureInfo]::InvariantCulture

if (Test-Path -LiteralPath $Log -PathType Container) { $Log = Join-Path $Log 'stderr.txt' }
$stamp = '^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z\s+\w+\s+\S+:\s+'
$headRe = [regex]($stamp + 'gpu timing rank: ([\d.]+) s, ([\d.]+) frames, (\d+) kinds, (\d+) us\s*$')
$rowRe = [regex]($stamp + 'gpu timing rank row: (\d+) us, (\d+) commands, longest (\d+) us: (.*?)\s*$')
$ansi = [regex]'\x1b\[[0-9;]*m'

function Get-Utc([string]$text) {
    [datetime]::Parse($text, $inv, [System.Globalization.DateTimeStyles]::AssumeUniversal -bor [System.Globalization.DateTimeStyles]::AdjustToUniversal)
}

# Blocks in log order: time, seconds, frames, rows (key -> [us, n, longest]).
$blocks = New-Object System.Collections.Generic.List[object]
$reader = New-Object System.IO.StreamReader($Log, [System.Text.Encoding]::UTF8)
try {
    while ($null -ne ($line = $reader.ReadLine())) {
        if ($line.IndexOf('gpu timing rank') -lt 0) { continue }
        $line = $ansi.Replace($line, '')
        $m = $headRe.Match($line)
        if ($m.Success) {
            $blocks.Add([pscustomobject]@{
                    At = Get-Utc $m.Groups[1].Value
                    Seconds = [double]::Parse($m.Groups[2].Value, $inv)
                    Frames = [double]::Parse($m.Groups[3].Value, $inv)
                    Rows = @{}
                })
            continue
        }
        $m = $rowRe.Match($line)
        if ($m.Success -and $blocks.Count -gt 0) {
            $rows = $blocks[$blocks.Count - 1].Rows
            $key = $m.Groups[5].Value
            if (-not $rows.ContainsKey($key)) { $rows[$key] = [int64[]](0, 0, 0) }
            $e = $rows[$key]
            $e[0] += [int64]$m.Groups[2].Value
            $e[1] += [int64]$m.Groups[3].Value
            $e[2] = [math]::Max($e[2], [int64]$m.Groups[4].Value)
        }
    }
} finally { $reader.Close() }

if ($blocks.Count -eq 0) {
    Write-Error "no 'gpu timing rank' lines in $Log`: a diagnostics build with VICTORY_GPU_TIMING=1 is needed"
    exit 1
}
$end = $blocks[$blocks.Count - 1].At
$lo = if ($From) { Get-Utc $From } else { $end.AddSeconds(-$Last) }
$hi = if ($To) { Get-Utc $To } else { $end }
# A block covers the seconds before its stamp: in the window if it ends inside it.
$chosen = @($blocks | Where-Object { $_.At -gt $lo -and $_.At -le $hi })
if ($chosen.Count -eq 0) {
    Write-Error "no rank blocks in the window ($($blocks.Count) in the log)"
    exit 1
}
$frames = ($chosen | Measure-Object -Property Frames -Sum).Sum
if ($frames -le 0) { $frames = 1 }
$seconds = ($chosen | Measure-Object -Property Seconds -Sum).Sum

$total = @{}
foreach ($b in $chosen) {
    foreach ($key in $b.Rows.Keys) {
        $v = $b.Rows[$key]
        if (-not $total.ContainsKey($key)) { $total[$key] = [int64[]](0, 0, 0) }
        $e = $total[$key]
        $e[0] += $v[0]; $e[1] += $v[1]; $e[2] = [math]::Max($e[2], $v[2])
    }
}
$rows = @($total.GetEnumerator() | ForEach-Object {
        [pscustomobject]@{ What = $_.Key; Us = $_.Value[0]; N = $_.Value[1]; Longest = $_.Value[2] }
    } | Sort-Object -Property Us -Descending)
$allUs = ($rows | Measure-Object -Property Us -Sum).Sum
if ($allUs -le 0) { $allUs = 1 }

'{0} blocks, {1:F0} s, {2:F0} frames ({3:F2} fps in the timing run), {4} kinds, {5:F1} ms of card time a frame in all' -f `
    $chosen.Count, $seconds, $frames, ($frames / [math]::Max($seconds, 1e-9)), $rows.Count, ($allUs / 1e3 / $frames)
''
'{0,9} {1,6} {2,6} {3,8} {4,9}  {5}' -f 'ms/frame', 'share', 'cum', 'n/frame', 'longest', 'what'
$cum = 0
foreach ($r in ($rows | Select-Object -First $Top)) {
    $cum += $r.Us
    '{0,9:F2} {1,5:F1}% {2,5:F1}% {3,8:F1} {4,7:F2}ms  {5}' -f `
    ($r.Us / 1e3 / $frames), (100 * $r.Us / $allUs), (100 * $cum / $allUs), ($r.N / $frames), ($r.Longest / 1e3), $r.What
}

$kinds = @{}
foreach ($r in $rows) {
    $w = $r.What.Split(' ')[0]
    if (-not $kinds.ContainsKey($w)) { $kinds[$w] = [int64[]](0, 0) }
    $kinds[$w][0] += $r.Us; $kinds[$w][1] += $r.N
}
$byWord = @($kinds.GetEnumerator() | Sort-Object -Property { $_.Value[0] } -Descending)
''
'by first word: ' + (($byWord | ForEach-Object {
            '{0} {1:F1} ms ({2:F0}%) in {3:F0}' -f $_.Key, ($_.Value[0] / 1e3 / $frames), (100 * $_.Value[0] / $allUs), ($_.Value[1] / $frames)
        }) -join ', ')

if ($Json) {
    $out = [ordered]@{
        blocks = $chosen.Count; seconds = $seconds; frames = $frames
        card_ms_per_frame = $allUs / 1e3 / $frames
        rows = @($rows | ForEach-Object {
                [ordered]@{ what = $_.What; ms_per_frame = $_.Us / 1e3 / $frames; share = $_.Us / $allUs; per_frame = $_.N / $frames; longest_ms = $_.Longest / 1e3 }
            })
        by_first_word = [ordered]@{}
    }
    foreach ($k in $byWord) { $out.by_first_word[$k.Key] = [ordered]@{ ms_per_frame = $k.Value[0] / 1e3 / $frames; per_frame = $k.Value[1] / $frames } }
    $out | ConvertTo-Json -Depth 5 | Out-File -LiteralPath $Json -Encoding utf8
}
