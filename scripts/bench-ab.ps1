<#
Paired fixed-spot A/B bench for the play folder. Nobody plays: every run starts from the same
save snapshot, stands still where the save loads, and is scored only on a fixed window after
the scene has settled. Arms alternate A B B A A B ... so drift (heat, time of day in the title)
falls on both arms alike.

  cd <play folder>
  powershell -NoProfile -ExecutionPolicy Bypass -File bench-ab.ps1 -Experiment <name> [-Pairs 3] [-MeasureS 120]

The play folder is -Play, else $env:LARP_PLAY_DIR, else the current folder (it must hold
bin\larp.exe). The game is -GameExe, else $env:LARP_GAME_EXE, else the `run "<exe>"` argument of
the play folder's run-bench.cmd. Read the result with bench-read.py (run automatically at the end).

Arms are defined in $Arms below: an exe copied over bin\larp.exe (so the NVIDIA profile keyed
on that path applies to every arm) plus switches added on top of $BaseEnv.

Safety: the data folder (saves, settings) is snapshotted before the first run, restored before
every run and again at the end, so killing the game never leaves a half-written save behind.
The game is stopped by its exact path only, never by image name (larp.exe is also the name of
the offline translate harness).
#>
param(
    [string]$Experiment = 'stock-vs-w16',
    [string]$Play = '',
    [string]$GameExe = '',
    [int]$Pairs = 3,
    [int]$SettleS = 30,      # after gameplay is first seen
    [int]$MeasureS = 120,    # the scored window
    [int]$BootTimeoutS = 240,
    # Past the title's "press a button" screen: pad A (Cross) through LARP_INPUT_SCRIPT, every
    # PressEveryS from PressFromS to PressUntilS after the process starts. The script is merged
    # into pad slot 0 whether or not the window has focus (keyboard input needs focus, so a
    # SendKeys nudge fails when nobody is at the PC). Scoring starts after the last press.
    # Probed 2026-12-09: the screen (blank, 12 draws) is up by ~24 s; gameplay follows ~25 s
    # after the press (45-53 s from start). Presses must end before gameplay: in-game A acts
    # (a 120 s window let them land in play and the scene swung 2.4k-10k draws within runs).
    [int]$PressFromS = 20,
    [int]$PressUntilS = 36,
    [int]$PressEveryS = 2,
    [string]$NudgeKey = '',         # optional SendKeys fallback (needs the window focused); '' = off
    [int]$NudgeAfterS = 45,
    [string]$Tag = (Get-Date -Format 'yyyy-MM-dd_HH-mm')
)
$ErrorActionPreference = 'Stop'

if (-not $Play) { $Play = if ($env:LARP_PLAY_DIR) { $env:LARP_PLAY_DIR } else { (Get-Location).Path } }
if (-not (Test-Path -PathType Leaf (Join-Path $Play 'bin\larp.exe'))) { throw "not a play folder (no bin\larp.exe): $Play. Pass -Play or run from the play folder." }
if (-not $GameExe) {
    if ($env:LARP_GAME_EXE) { $GameExe = $env:LARP_GAME_EXE }
    else {
        $bench = Join-Path $Play 'run-bench.cmd'
        $m = if (Test-Path $bench) { Select-String -Path $bench -Pattern 'larp[^"]*\.exe"?\s+run\s+"([^"]+)"' | Select-Object -First 1 }
        if ($m) { $GameExe = $m.Matches[0].Groups[1].Value } else { throw 'no game executable: pass -GameExe or set LARP_GAME_EXE' }
    }
}

# ---- the experiment ---------------------------------------------------------------------
# Every arm: where things live, the cap, the meter's submit-path lines.
$BaseEnv = [ordered]@{
    LARP_CACHE_DIR    = "$Play\cache"
    LARP_DATA_DIR     = "$Play\data"
    LARP_FRAME_RATE   = '60'
    LARP_DLSS_PATH    = "$Play\bin\dlss"
    LARP_FSR_PATH     = "$Play\bin\fsr"
    LARP_SUBMIT_TIMES = '1'
}
# The standing stack (run-bench.cmd, Wave 14-16): bit-exact shader levers + clean runtime wins.
$Stack = @{
    LARP_VRS            = '1'
    LARP_F16_NATIVE     = '1'
    LARP_MINMAX_NONZERO = '1'
    LARP_BFE_NATIVE     = '1'
    LARP_RT_FAST_TRACE  = '2'
    LARP_BIND_FAST      = '1'
    LARP_KEPT_MAX_MB    = '5120'
}
function With($extra) { $h = @{}; foreach ($k in $Stack.Keys) { $h[$k] = $Stack[$k] }; foreach ($k in $extra.Keys) { $h[$k] = $extra[$k] }; $h }

$Experiments = @{
    # 2026-12-09 14:36: no verdict (+0.00, +0.20 ms; the switch's own counter claims 0.4 ms CPU-side, the card is the limit).
    'sendprep'     = [ordered]@{
        'A-base'     = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{}) }
        'B-sendprep' = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{ LARP_SEND_AS_PREPARED = '1' }) }
    }
    # Where waves 1-16 really stand: untouched upstream 1.2.4 (no LARP_* levers) against today's stack.
    'stock-vs-w16' = [ordered]@{
        'A-stock'    = @{ Exe = 'bin\larp-prev-9ec0a3ae.exe'; Env = @{} }
        'B-w16'      = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{}) }
    }
    # The title's own async compute. It only fits the title's 12 track slots with its build's 5
    # recording threads (apps/larp/src/subrender.rs), so it is 8 threads + compute serialized on
    # the graphics queue (A, today) against 5 threads + RT/GI compute overlapping graphics (B).
    # Never priced cleanly: the Dec 9 freeplay try also set LARP_RT_FAST_TRACE=4 (fast BUILD).
    'async'        = [ordered]@{
        'A-8threads' = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{}) }
        'B-async'    = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{ LARP_SUBRENDER_WORKERS = '5' }) }
    }
    # RT build flags (rt.rs fast_trace): 2 = PREFER_FAST_TRACE on every build (today) against the
    # code default 3 = fast trace on static/top levels, PREFER_FAST_BUILD on refitted (skinned) ones.
    'fasttrace'    = [ordered]@{
        'A-trace2'   = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{}) }
        'B-trace3'   = @{ Exe = 'bin\larp-w16.exe'; Env = (With @{ LARP_RT_FAST_TRACE = '3' }) }
    }
}
if (-not $Experiments.ContainsKey($Experiment)) { throw "unknown experiment '$Experiment'; one of: $($Experiments.Keys -join ', ')" }
$Arms = $Experiments[$Experiment]
# -----------------------------------------------------------------------------------------

$Larp = Join-Path $Play 'bin\larp.exe'
$Data = Join-Path $Play 'data'
$Out = Join-Path $Play "logs\ab\$Tag-$Experiment"
$Snap = Join-Path $Out 'data-snapshot'
New-Item -ItemType Directory -Force $Out | Out-Null

function Get-Game { Get-Process -Name larp -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Larp } }

function Stop-Game {
    $p = Get-Game
    if ($p) { $p | Stop-Process -Force; $p | ForEach-Object { $_.WaitForExit(15000) | Out-Null } }
}

function Restore-Data {
    Remove-Item -Recurse -Force $Data
    Copy-Item -Recurse $Snap $Data
}

if (Get-Game) { throw "The game is already running from $Larp. Close it first." }
if (-not (Test-Path -PathType Leaf $GameExe)) { throw "game executable not found: $GameExe" }
foreach ($a in $Arms.Values) { if (-not (Test-Path (Join-Path $Play $a.Exe))) { throw "missing $($a.Exe)" } }

Copy-Item -Recurse $Data $Snap
$count = { param($d) (Get-ChildItem -Recurse -File $d | Measure-Object -Sum Length) }
$a = & $count $Data; $b = & $count $Snap
if ($a.Count -ne $b.Count -or $a.Sum -ne $b.Sum) { throw "data snapshot does not match ($($a.Count)/$($a.Sum) vs $($b.Count)/$($b.Sum)); nothing was touched" }
$keep = Join-Path $Out 'larp.exe.before-bench'
Copy-Item $Larp $keep
Write-Host "bench $Tag (${Experiment}: $($Arms.Keys -join ' vs ')) : $Pairs pairs, settle $SettleS s, measure $MeasureS s; out $Out"

$pressFile = Join-Path $Out 'press-a.txt'
$press = @('# bench-ab.ps1: past the "press a button" screen, pad A on slot 0')
for ($s = $PressFromS; $s -le $PressUntilS; $s += $PressEveryS) { $press += "${s}s press A 150" }
Set-Content -Encoding ascii -Path $pressFile -Value $press
$BaseEnv['LARP_INPUT_SCRIPT'] = $pressFile

$names = @($Arms.Keys)
$order = @()
for ($i = 0; $i -lt $Pairs; $i++) { if ($i % 2 -eq 0) { $order += $names[0], $names[1] } else { $order += $names[1], $names[0] } }

$results = @()
try {
    $n = 0
    $queue = [System.Collections.Generic.Queue[object]]::new()
    $slot = 0
    foreach ($arm in $order) { $slot++; $queue.Enqueue(@{ arm = $arm; slot = $slot; retry = $false }) }
    $shell = New-Object -ComObject WScript.Shell
    while ($queue.Count -gt 0) {
        $job = $queue.Dequeue()
        $arm = $job.arm
        $n++
        $cfg = $Arms[$arm]
        $log = Join-Path $Out ('{0:D2}-{1}.log' -f $n, $arm)
        Restore-Data
        Copy-Item -Force (Join-Path $Play $cfg.Exe) $Larp

        $envAll = [ordered]@{}
        foreach ($k in $BaseEnv.Keys) { $envAll[$k] = $BaseEnv[$k] }
        foreach ($k in $cfg.Env.Keys) { $envAll[$k] = $cfg.Env[$k] }
        $lines = @('@echo off', "cd /d `"$Play`"")
        $lines += $envAll.Keys | ForEach-Object { "set `"$_=$($envAll[$_])`"" }
        $lines += "`"$Larp`" run `"$GameExe`" --execute -- -skipToIIS > `"$log`" 2>&1"
        $runCmd = Join-Path $Out ('{0:D2}-{1}.cmd' -f $n, $arm)
        Set-Content -Encoding ascii -Path $runCmd -Value $lines

        Write-Host ("[slot {0}/{1}, run {2}] {3}: starting{4}" -f $job.slot, $order.Count, $n, $arm, $(if ($job.retry) { ' (retry)' } else { '' }))
        $start = Get-Date
        Start-Process -FilePath cmd.exe -ArgumentList '/c', "`"$runCmd`"" -WindowStyle Minimized | Out-Null

        # Wait for gameplay: a meter line with at least 1500 draws a frame. The title stops on a
        # "press a button" screen after loading; past NudgeAfterS the game window is brought to
        # the front and NudgeKey sent every 5 s, until gameplay shows (then never again).
        $seen = $null; $lastNudge = $start; $nudges = 0
        while (-not $seen -and ((Get-Date) - $start).TotalSeconds -lt $BootTimeoutS) {
            Start-Sleep -Seconds 2
            if (Test-Path $log) {
                $hit = Select-String -Path $log -Pattern '(\d+) draws/frame' -AllMatches |
                    Where-Object { [int]$_.Matches[0].Groups[1].Value -ge 1500 } | Select-Object -First 1
                if ($hit) { $seen = Get-Date; break }
            }
            $window = Get-Game | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
            if ($NudgeKey -and $window -and ((Get-Date) - $start).TotalSeconds -ge $NudgeAfterS -and ((Get-Date) - $lastNudge).TotalSeconds -ge 5) {
                if ($shell.AppActivate($window.Id)) { Start-Sleep -Milliseconds 200; $shell.SendKeys($NudgeKey); $nudges++ }
                $lastNudge = Get-Date
            }
            if (((Get-Date) - $start).TotalSeconds -gt 20 -and -not (Get-Game)) { break }
        }
        if (-not $seen) {
            Stop-Game
            if (((Get-Date) - $start).TotalSeconds -lt 40) {
                # Died at launch: a broken setup, not a flaky boot. Retrying would only burn time.
                $tail = if (Test-Path $log) { (Get-Content $log -Tail 5) -join "`n" } else { '(no log)' }
                throw "the game exited right after launch (run $n, $arm); bench stopped. Log tail:`n$tail"
            }
            if (-not $job.retry) {
                Write-Warning "$arm (slot $($job.slot)): no gameplay within $BootTimeoutS s ($nudges key presses sent). Retrying once at the end."
                $queue.Enqueue(@{ arm = $arm; slot = $job.slot; retry = $true })
            } else {
                Write-Warning "$arm (slot $($job.slot)): no gameplay on the retry either. Slot dropped."
            }
            continue
        }
        if ($nudges) { Write-Host "    ($nudges key presses sent before gameplay)" }
        if (($seen - $start).TotalSeconds -lt $PressUntilS + 2) {
            Write-Warning "gameplay at $([int]($seen - $start).TotalSeconds) s, before the scripted presses ended ($PressUntilS s): some may have landed in play"
        }
        Write-Host ("    gameplay after {0:N0} s; settling {1} s, measuring {2} s" -f ($seen - $start).TotalSeconds, $SettleS, $MeasureS)
        $from = $seen.AddSeconds($SettleS)
        $afterPresses = $start.AddSeconds($PressUntilS + 10)
        if ($afterPresses -gt $from) { $from = $afterPresses }
        $wait = ($from - (Get-Date)).TotalSeconds + $MeasureS
        if ($wait -gt 0) { Start-Sleep -Seconds ([int][math]::Ceiling($wait)) }
        $to = Get-Date
        Stop-Game
        $results += [pscustomobject]@{ run = $n; slot = $job.slot; arm = $arm; nudges = $nudges; boot_s = [int]($seen - $start).TotalSeconds; log = $log; from = $from.ToUniversalTime().ToString('o'); to = $to.ToUniversalTime().ToString('o') }
        Start-Sleep -Seconds 5
    }
}
finally {
    Stop-Game
    if (Test-Path $Snap) { Restore-Data }
    Copy-Item -Force $keep $Larp
    $results | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Out 'runs.json')
    Write-Host "data folder and bin\larp.exe restored."
}

$reader = Join-Path $PSScriptRoot 'bench-read.py'
if (Test-Path $reader) {
    $summary = python -I $reader (Join-Path $Out 'runs.json')
    $summary | Out-File -Encoding utf8 (Join-Path $Out 'summary.txt')
    $summary | ForEach-Object { Write-Host $_ }
}
