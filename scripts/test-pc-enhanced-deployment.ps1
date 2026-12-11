# Exercise deployment against disposable dummy files. No game or runtime is started.
$ErrorActionPreference = 'Stop'
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('larp-pc-input-test-' + [guid]::NewGuid().ToString('N'))
$source = Join-Path $fixture 'source'
$scripts = Join-Path $source 'scripts'
$official = Join-Path $fixture 'official'
$play = Join-Path $fixture 'play'
$game = Join-Path $fixture 'game with spaces'
$global:PcInputFixtureBuildFails = $false
function cargo { if ($global:PcInputFixtureBuildFails) { $global:LASTEXITCODE = 9 } else { $global:LASTEXITCODE = 0 } }
function git { 'fixture-commit'; $global:LASTEXITCODE = 0 }
function Assert($condition, [string]$message) { if (!$condition) { throw "FAIL: $message" } }
function Must-Fail([scriptblock]$body, [string]$message) {
    $failed = $false
    try { & $body | Out-Null } catch { $failed = $true }
    Assert $failed $message
}
try {
    foreach ($path in @($scripts, "$source\target\release", "$source\crates\larp-hle\src\modules\gameinput", "$official\bin", "$official\data", "$official\cache", $game)) {
        New-Item -ItemType Directory -Path $path -Force | Out-Null
    }
    foreach ($name in @('deploy-pc-enhanced.ps1', 'start-pc-enhanced.ps1')) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $scripts
        $tokens = $null; $errors = $null
        [void][Management.Automation.Language.Parser]::ParseFile((Join-Path $scripts $name), [ref]$tokens, [ref]$errors)
        Assert ($errors.Count -eq 0) "$name parses"
    }
    $deploy = Join-Path $scripts 'deploy-pc-enhanced.ps1'
    Set-Content -LiteralPath "$official\bin\launch.ps1" -Value '$title = Join-Path $gameDir ''configured_title.exe'''
    Set-Content -LiteralPath "$official\game-dir.txt" -Value $game
    Set-Content -LiteralPath "$game\configured_title.exe" -Value 'dummy game executable, never run'
    Set-Content -LiteralPath "$game\large.rpf" -Value 'archive sentinel, never copied'
    Set-Content -LiteralPath "$official\controls.ini" -Value 'custom control sentinel'
    Set-Content -LiteralPath "$official\data\save.txt" -Value 'save sentinel'
    Set-Content -LiteralPath "$official\cache\shader.bin" -Value 'cache sentinel'
    Set-Content -LiteralPath "$official\bin\larp.exe" -Value 'official compatibility layer'
    Set-Content -LiteralPath "$official\bin\runtime.dll" -Value 'runtime sentinel'
    Set-Content -LiteralPath "$source\crates\larp-hle\src\modules\gameinput\pc-enhanced.txt" -Value '[general]'
    $built = "$source\target\release\larp.exe"
    Set-Content -LiteralPath $built -Value 'experimental one'
    $officialBefore = Get-ChildItem -LiteralPath $official -Recurse -File | Get-FileHash | Select-Object Path, Hash
    $resolved = & $deploy -OfficialApp $official -PlayRoot $play -ValidateOnly
    Assert ($resolved.Title -eq "$game\configured_title.exe") 'uses configured executable name instead of assuming one'
    Must-Fail { & $deploy -OfficialApp $official -PlayRoot "$official\experiment" -ValidateOnly } 'rejects deployment inside official app'
    Must-Fail { & $deploy -OfficialApp $official -PlayRoot $source -ValidateOnly } 'rejects deployment inside source'
    $alias = Join-Path $fixture 'alias'
    New-Item -ItemType Junction -Path $alias -Target $official | Out-Null
    try {
        Must-Fail { & $deploy -OfficialApp $official -PlayRoot (Join-Path $alias 'nested-play') -ValidateOnly } 'rejects junction ancestors that alias the official installation'
    } finally { (Get-Item -LiteralPath $alias).Delete() }
    & $deploy -OfficialApp $official -PlayRoot $play -Initialize | Out-Null
    Assert ((Get-Content -LiteralPath "$play\controls.ini" -Raw).Contains('custom control sentinel')) 'preserves custom controls'
    Assert (Test-Path -LiteralPath "$play\data\save.txt") 'copies isolated saves'
    Assert (Test-Path -LiteralPath "$play\cache\shader.bin") 'copies isolated shader cache'
    Assert (!(Get-ChildItem -LiteralPath $play -Recurse -File -Filter '*.rpf')) 'no game archives copied'
    $launch = & "$play\start-pc-enhanced.ps1" -ValidateOnly
    Assert ($launch.Enhanced -and $launch.Title -eq "$game\configured_title.exe") 'enhanced launch resolves title'
    Assert ($env:LARP_PROMPTS -eq 'auto' -and $env:LARP_PROMPTS_LIVE -eq '1') 'enhanced launch overrides stored fixed keyboard prompts with live device following'
    $original = & "$play\start-pc-enhanced.ps1" -Original -ValidateOnly
    Assert (!$original.Enhanced -and !(Test-Path Env:LARP_PC_ENHANCED_INPUT)) 'switch-off launch uses original controls'
    Must-Fail { & $deploy -OfficialApp $official -PlayRoot $play -Initialize } 'cannot initialise over existing experiment'
    Set-Content -LiteralPath $built -Value 'experimental two'
    & $deploy -PlayRoot $play | Out-Null
    Assert ((Get-Content -LiteralPath "$play\bin\larp.exe" -Raw).Contains('experimental two')) 'deploys new executable'
    $global:PcInputFixtureBuildFails = $true
    Must-Fail { & $deploy -PlayRoot $play } 'failed build stops deployment'
    Assert ((Get-Content -LiteralPath "$play\bin\larp.exe" -Raw).Contains('experimental two')) 'failed build preserves deployed executable'
    $global:PcInputFixtureBuildFails = $false
    & $deploy -PlayRoot $play -Rollback | Out-Null
    Assert ((Get-Content -LiteralPath "$play\bin\larp.exe" -Raw).Contains('experimental one')) 'rollback restores previous experiment'
    $officialAfter = Get-ChildItem -LiteralPath $official -Recurse -File | Get-FileHash | Select-Object Path, Hash
    Assert (!(Compare-Object $officialBefore $officialAfter -Property Path, Hash)) 'official files remain unchanged'
    'PC Enhanced deployment fixtures: passed'
} finally {
    # Verify the absolute disposable target before recursive deletion; use PowerShell end-to-end.
    $tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    $resolvedFixture = [IO.Path]::GetFullPath($fixture)
    if (!$resolvedFixture.StartsWith($tempRoot, [StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetFileName($resolvedFixture) -notlike 'larp-pc-input-test-*') { throw 'Unsafe fixture cleanup target.' }
    if (Test-Path -LiteralPath $resolvedFixture) { Remove-Item -LiteralPath $resolvedFixture -Recurse -Force }
}
