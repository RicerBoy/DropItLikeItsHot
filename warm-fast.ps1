# Warms this build's shader and pipeline caches for the title.
#   default : only the pipelines earlier runs of the game actually asked for (the list this cache
#             keeps, early-pipelines.txt) - the fast way, for the part of the game you have played.
#   -Full   : every pipeline of the game (27,160; about 5 to 10 minutes on the RTX 4090).
# Run it after the emulator changes (a new build of crates\victory-shader makes old entries unused).
# Usage: powershell -ExecutionPolicy Bypass -File .\warm-fast.ps1 -GameDir "<game folder>" [-Full] [-Profile release|diag]
# The folder can also come from the VICTORY_GAME_DIR environment variable.
param([switch]$Full, [string]$Profile = 'release', [string]$GameDir = $env:VICTORY_GAME_DIR, [int]$Jobs = 0)
$root = $PSScriptRoot
# No folder given: the game folder of the local victory.toml (not in the repository).
$toml = Join-Path $root 'victory.toml'
if (-not $GameDir -and (Test-Path $toml) -and ((Get-Content $toml -Raw) -match "(?m)^\s*game_dir\s*=\s*['""]([^'""]+)['""]")) { $GameDir = $Matches[1] }
if (-not $GameDir) { $GameDir = Read-Host "Full path of the game folder" }
if (-not (Test-Path (Join-Path $GameDir 'shaders.rpf'))) { Write-Host "No shaders.rpf in $GameDir" -ForegroundColor Red; exit 1 }
$exe = Join-Path $root "target\$Profile\victory.exe"
if (-not (Test-Path $exe)) { Write-Host "No build at $exe" -ForegroundColor Red; exit 1 }
if (Get-Process victory -ErrorAction SilentlyContinue) { Write-Host 'VIctory is running. Close the game first.' -ForegroundColor Red; exit 1 }
if (Test-Path (Join-Path $root 'victory.toml')) { $env:VICTORY_CONFIG = Join-Path $root 'victory.toml' }
$a = @('translate', '--cache', '--pipelines')
if (-not $Full) { $a += '--used-pipelines' }
if ($Jobs -gt 0) { $a += '--jobs', $Jobs }
$a += "`"$GameDir\shaders.rpf`"", "`"$GameDir\game_scarlett_master.exe`"", "`"$GameDir\XboxBvhBuilder.dll`"", "`"$GameDir\amd_fidelityfx_upscaler_xbox.dll`""
$log = Join-Path $root 'warm-fast.log'
$start = Get-Date
Write-Host "Warming ($(if ($Full) { 'every pipeline' } else { 'only pipelines the game has used' }), $Profile build)..."
$p = Start-Process -FilePath $exe -ArgumentList $a -WorkingDirectory $root -RedirectStandardError $log -RedirectStandardOutput (Join-Path $root 'warm-fast.out') -WindowStyle Hidden -PassThru
$null = $p.Handle
while (-not $p.HasExited) {
    Start-Sleep -Seconds 5
    $last = Get-Content $log -Tail 1 -ErrorAction SilentlyContinue
    if ($last) { Write-Host ("  " + ($last -replace '^.*\\', '')) }
}
Write-Host ("Done in {0:N0} s (exit {1}). Log: {2}" -f ((Get-Date) - $start).TotalSeconds, $p.ExitCode, $log)
