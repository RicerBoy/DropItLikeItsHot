# Local experimental deployment. No game archives are copied.
[CmdletBinding()]
param(
    [string]$OfficialApp,
    [string]$PlayRoot = (Join-Path (Split-Path $PSScriptRoot -Parent) '..\play'),
    [switch]$Initialize,
    [switch]$Rollback,
    [switch]$Launch,
    [switch]$ValidateOnly
)
$ErrorActionPreference = 'Stop'
$sourceRoot = Split-Path $PSScriptRoot -Parent
$play = [IO.Path]::GetFullPath($PlayRoot).TrimEnd('\')
$manifestPath = Join-Path $play 'experimental-install.json'

function Assert-Stopped {
    if (Get-Process -Name larp -ErrorAction SilentlyContinue) {
        throw 'Close the game before setup, deployment or rollback. No process was stopped.'
    }
}
function Resolve-Title([string]$app) {
    $launch = Join-Path $app 'bin\launch.ps1'
    $gameFile = Join-Path $app 'game-dir.txt'
    if (!(Test-Path -LiteralPath $launch) -or !(Test-Path -LiteralPath $gameFile)) {
        throw 'The official app must contain bin\launch.ps1 and game-dir.txt.'
    }
    # Accept only the launch expression we audited, rather than guessing an executable or executing a configuration script.
    $pattern = '(?m)^\$title = Join-Path \$gameDir ''([^''/\\]+\.exe)''\s*$'
    $match = [regex]::Match([IO.File]::ReadAllText($launch), $pattern)
    if (!$match.Success) { throw 'Unrecognised official launch script: inspect its title resolution before deploying.' }
    $game = (Get-Content -LiteralPath $gameFile -TotalCount 1).Trim()
    $titlePath = Join-Path $game $match.Groups[1].Value
    if (!(Test-Path -LiteralPath $titlePath -PathType Leaf)) { throw "Configured game executable is missing: $titlePath" }
    return [IO.Path]::GetFullPath($titlePath)
}
function Assert-PlayPath([string]$app) {
    # Lexical comparisons cannot protect a folder reached through a junction ancestor.
    $ancestor = $play
    while ($ancestor) {
        if ((Test-Path -LiteralPath $ancestor) -and
            ((Get-Item -LiteralPath $ancestor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Experimental path ancestors must not be junctions or symlinks.'
        }
        $parent = Split-Path -Parent $ancestor
        if (!$parent -or $parent -eq $ancestor) { break }
        $ancestor = $parent
    }
    $official = [IO.Path]::GetFullPath($app).TrimEnd('\')
    foreach ($protected in @($official, $sourceRoot)) {
        if ($play.Equals($protected, [StringComparison]::OrdinalIgnoreCase) -or
            $play.StartsWith($protected + '\', [StringComparison]::OrdinalIgnoreCase) -or
            $protected.StartsWith($play + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'The experimental folder must be separate from both the official app and source tree.'
        }
    }
    if (Test-Path -LiteralPath $play) {
        $item = Get-Item -LiteralPath $play
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'PlayRoot must not be a junction or symlink.' }
        if (Get-ChildItem -LiteralPath $play -Force -Recurse | Where-Object {
            $_.Attributes -band [IO.FileAttributes]::ReparsePoint
        } | Select-Object -First 1) { throw 'Experimental contents must not link to another installation.' }
        foreach ($name in @('bin', 'data', 'cache', 'backups')) {
            $child = Join-Path $play $name
            if ((Test-Path -LiteralPath $child) -and ((Get-Item -LiteralPath $child).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "Experimental $name must not link to the official installation."
            }
        }
    }
}

if ($OfficialApp) { $OfficialApp = [IO.Path]::GetFullPath($OfficialApp) }
elseif (Test-Path -LiteralPath $manifestPath) {
    $OfficialApp = (Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json).officialApp
} else { throw 'For the first setup supply -OfficialApp and -Initialize.' }
Assert-PlayPath $OfficialApp
$title = Resolve-Title $OfficialApp
if ($ValidateOnly) {
    [pscustomobject]@{ PlayRoot = $play; Title = $title; OfficialApp = $OfficialApp }
    return
}
Assert-Stopped

if ($Initialize) {
    if ((Test-Path -LiteralPath $play) -and (Get-ChildItem -LiteralPath $play -Force | Select-Object -First 1)) {
        throw 'Initialize requires an empty experimental folder. Existing settings were kept.'
    }
    New-Item -ItemType Directory -Path $play, (Join-Path $play 'bin') -Force | Out-Null
    # Runtime allowlist, no executables/archives from the game directory.
    $bin = Join-Path $OfficialApp 'bin'
    foreach ($directory in @('D3D12', 'dlss', 'fsr', 'streamline', 'fonts', 'shader-replace', 'vise')) {
        $from = Join-Path $bin $directory
        if (Test-Path -LiteralPath $from) { Copy-Item -LiteralPath $from -Destination (Join-Path $play 'bin') -Recurse }
    }
    # Seed rollback with the official compatibility layer (never the game's executable).
    Copy-Item -LiteralPath (Join-Path $bin 'larp.exe') -Destination (Join-Path $play 'bin')
    Get-ChildItem -LiteralPath $bin -File -Filter '*.dll' | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $play 'bin')
    }
    foreach ($name in @('data', 'cache')) {
        $from = Join-Path $OfficialApp $name
        if (Test-Path -LiteralPath $from) { Copy-Item -LiteralPath $from -Destination $play -Recurse }
    }
    foreach ($name in @('controls.ini', 'options.ini')) {
        $from = Join-Path $OfficialApp $name
        if (Test-Path -LiteralPath $from) { Copy-Item -LiteralPath $from -Destination $play }
    }
    # Start the experiment on the compiled preset; original custom controls remain in controls.ini.
    Copy-Item -LiteralPath (Join-Path $sourceRoot 'crates\larp-hle\src\modules\gameinput\pc-enhanced.txt') -Destination (Join-Path $play 'pc-enhanced-controls.ini')
    [pscustomobject]@{ officialApp = $OfficialApp; title = $title; createdUtc = [DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $manifestPath -Encoding UTF8
}
if (!(Test-Path -LiteralPath $manifestPath)) { throw 'Experimental installation is not initialised.' }
Assert-Stopped
$destination = Join-Path $play 'bin\larp.exe'
$backupRoot = Join-Path $play 'backups'
New-Item -ItemType Directory -Path $backupRoot -Force | Out-Null
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff')
if ($Rollback) {
    $previousPath = Join-Path $backupRoot 'previous.txt'
    if (!(Test-Path -LiteralPath $previousPath)) { throw 'There is no previous experimental executable.' }
    $previous = (Get-Content -LiteralPath $previousPath -TotalCount 1).Trim()
    if ([IO.Path]::GetFileName($previous) -ne $previous -or !(Test-Path -LiteralPath (Join-Path $backupRoot $previous))) {
        throw 'Invalid rollback record.'
    }
    if (Test-Path -LiteralPath $destination) {
        Copy-Item -LiteralPath $destination -Destination (Join-Path $backupRoot "before-rollback-$stamp.exe")
    }
    Copy-Item -LiteralPath (Join-Path $backupRoot $previous) -Destination $destination -Force
} else {
    Push-Location $sourceRoot
    try {
        cargo build --release -p larp
        if ($LASTEXITCODE -ne 0) { throw 'Release compilation failed; nothing was deployed.' }
    } finally { Pop-Location }
    $built = Join-Path $sourceRoot 'target\release\larp.exe'
    if (!(Test-Path -LiteralPath $built -PathType Leaf)) { throw 'Successful compilation did not produce larp.exe.' }
    Assert-Stopped
    if (Test-Path -LiteralPath $destination) {
        $previous = "larp-$stamp.exe"
        Copy-Item -LiteralPath $destination -Destination (Join-Path $backupRoot $previous)
        Set-Content -LiteralPath (Join-Path $backupRoot 'previous.txt') -Value $previous
    }
    Copy-Item -LiteralPath $built -Destination $destination -Force
    if ((Get-FileHash -LiteralPath $built).Hash -ne (Get-FileHash -LiteralPath $destination).Hash) { throw 'Deployed executable hash mismatch.' }
    git -C $sourceRoot rev-parse HEAD | Set-Content -LiteralPath (Join-Path $play 'source-commit.txt')
}
Copy-Item -LiteralPath (Join-Path $sourceRoot 'scripts\start-pc-enhanced.ps1') -Destination (Join-Path $play 'start-pc-enhanced.ps1') -Force
Write-Output "Experimental executable ready: $destination"
if ($Launch) { & (Join-Path $play 'start-pc-enhanced.ps1') }
