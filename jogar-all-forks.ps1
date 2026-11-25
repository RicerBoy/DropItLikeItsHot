# Starts the title in VIctory from the combined branch test/all-forks (see ALL-FORKS.md).
# Warm the caches first, and again after any change to crates\victory-shader: .\warm-fast.ps1 -Full
# Usage: right-click > Run with PowerShell, or
#   powershell -ExecutionPolicy Bypass -File .\jogar-all-forks.ps1 -Game "<game folder>\<the game's exe>"
# The path can also come from the VICTORY_GAME_EXE environment variable.
# Press A (Enter on the keyboard) at the start screen: a release build has no scripted keys.

param([string]$Game = $env:VICTORY_GAME_EXE, [switch]$WithMovies, [switch]$Plain)
$root = $PSScriptRoot
# No path given: the game folder of the local victory.toml (not in the repository), its largest exe.
$toml = Join-Path $root 'victory.toml'
if (-not $Game -and (Test-Path $toml) -and ((Get-Content $toml -Raw) -match "(?m)^\s*game_dir\s*=\s*['""]([^'""]+)['""]")) {
    $Game = Get-ChildItem $Matches[1] -Filter *.exe -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Game) { $Game = Read-Host "Full path of the game's exe" }
if (-not (Test-Path $Game)) { Write-Host "No file at $Game" -ForegroundColor Red; Read-Host 'Enter to exit'; exit 1 }
$exe = Join-Path $root 'target\release\victory.exe'
if (-not (Test-Path $exe)) { Write-Host "No release build at $exe" -ForegroundColor Red; Read-Host 'Enter to exit'; exit 1 }
if (Get-Process victory -ErrorAction SilentlyContinue) {
    Write-Host 'VIctory is already running. Close the game first.' -ForegroundColor Red
    Read-Host 'Enter to exit'; exit 1
}

# Programs that take video memory and RAM: textures then come out black, and the game pages.
$hogs = 'chrome', 'msedge', 'firefox', 'opera', 'brave', 'Discord', 'obs64', 'GameBar', 'NVIDIA Share', 'Spotify' |
    ForEach-Object { Get-Process $_ -ErrorAction SilentlyContinue } | Select-Object -ExpandProperty ProcessName -Unique
if ($hogs) {
    Write-Host "These programs use video memory and can leave textures black: $($hogs -join ', ')" -ForegroundColor Yellow
    Write-Host 'Close them for the best image (Enter continues anyway).'
    Read-Host | Out-Null
}

# Only the switches the test run of 2026-11-24 used; everything else is this branch's default
# (wide copy-back, card buffers from 1 MiB, 256 lists in the air, textures before the character bake).
foreach ($v in 'VICTORY_TEXTURE_CATCHUP', 'VICTORY_LATE_WAIT', 'VICTORY_SHADER_LOOP_LIMIT', 'VICTORY_BVH_BUILDER',
        'VICTORY_BVH_QUARANTINE', 'VICTORY_WIDE_BACK', 'VICTORY_CARD_BUFFERS_MIN_MB', 'VICTORY_CARD_BUFFERS_MB',
        'VICTORY_LATE_WAIT_LISTS', 'VICTORY_DEPTH_BOUNDS', 'VICTORY_KEYS', 'VICTORY_CAPTURE', 'VICTORY_SKIP_BINK',
        'VICTORY_INDIRECT_WINDOW', 'VICTORY_CARD_REHASH_RUNS', 'VICTORY_CARD_WINDOWS_MB') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
# The three speed switches measured on 2026-11-24 (RTX 4090, each alone against 3.7 fps, picture
# checked): about 5 fps together in the heavy cell scene. -Plain runs without them.
if (-not $Plain) {
    $env:VICTORY_INDIRECT_WINDOW = '1'    # the clamp before the game's ~4,500 tiny indirect draws runs 16-64 at a time: 5.2 fps alone
    $env:VICTORY_CARD_WINDOWS_MB = '4096' # ~3.8 GB of the game's vertex data lives in VRAM, not system RAM: 4.7 fps alone, paging gone
    $env:VICTORY_CARD_REHASH_RUNS = '1'   # our hash passes on the card are joined: 4.3 fps alone
}
if (Test-Path (Join-Path $root 'victory.toml')) { $env:VICTORY_CONFIG = Join-Path $root 'victory.toml' }  # this build's own cache and saves, if set up
$env:VICTORY_PIPELINE_WAIT_MS = '3000'                 # wait up to 3 s a frame for a pipeline, not 0.5 s
$env:VICTORY_RELAY = '2'
if (-not $WithMovies) { $env:VICTORY_SKIP_BINK = '1' } # skip the logos and the intro movie

# Keep the previous log as run-all-forks-prev.log.
$log = Join-Path $root 'run-all-forks.log'
if (Test-Path $log) { Move-Item $log (Join-Path $root 'run-all-forks-prev.log') -Force -ErrorAction SilentlyContinue }

Set-Location $root
& $exe run $Game --execute 2>&1 | Tee-Object -FilePath $log
